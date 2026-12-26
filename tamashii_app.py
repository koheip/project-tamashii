"""
Project TAMASHII — Live Interactive Web UI (FastAPI + HTML5 Canvas + Self-Pretrained Mini-Llama3-125M)
Watch TAMASHII explore its virtual world, build bridges, eat food, sleep & consolidate its World Model,
and chat with TAMASHII in Japanese about its actual lived episodic memories!
"""
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import uvicorn
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from tamashii_world import TamashiiWorld, CuriosityWorldModel, EpisodeEvent, DIRS, FOOD, WOOD, RIVER, BRIDGE
from talk_to_tamashii import load_tamashii_brain, ask_tamashii

ROOT = Path(__file__).resolve().parent


class ChatReq(BaseModel):
    message: str


class TamashiiPolicyNet(nn.Module):
    """Neural policy learned during nightly Sleep Consolidation from extrinsic + curiosity rewards."""
    def __init__(self, s_dim: int = 8, n_actions: int = 4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(s_dim, 64),
            nn.GELU(),
            nn.Linear(64, 64),
            nn.GELU(),
            nn.Linear(64, n_actions),
        )

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        return self.net(s)


class LiveTamashiiState:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model, self.tok = load_tamashii_brain(str(self.device))
        self.wm = CuriosityWorldModel().to(self.device)
        self.policy = TamashiiPolicyNet().to(self.device)
        self.wm_opt = torch.optim.AdamW(self.wm.parameters(), lr=3e-3)
        self.pol_opt = torch.optim.AdamW(self.policy.parameters(), lr=3e-3)
        self.env = TamashiiWorld()
        self.rng = np.random.default_rng(42)
        self.day = 1
        self.step_num = 0
        self.visit_counts = np.zeros((self.env.size, self.env.size), dtype=np.int32)
        self.replay_buf = []
        self.day_episode = []
        self.memories: list[dict] = []
        self.last_surprise = 0.0
        self.last_sleep_mse = 0.0
        self.last_pol_loss = 0.0
        self.day_ext_return = 0.0
        self.last_day_ext_return = 0.0
        self.last_heldout_mse = 0.0
        self.heldout = self._build_heldout()

    def _build_heldout(self, n: int = 200):
        rng = np.random.default_rng(9999)
        env = TamashiiWorld()
        S, A, SN = [], [], []
        while len(S) < n:
            env.reset_world()
            for _ in range(40):
                s = env.state_vec()
                valid = [a for a in range(4) if 0 <= env.x + DIRS[a][0] < env.size and 0 <= env.y + DIRS[a][1] < env.size]
                a = int(rng.choice(valid))
                env.step(a)
                S.append(s); A.append(a); SN.append(env.state_vec())
                if len(S) >= n:
                    break
        return (
            torch.tensor(np.array(S), device=self.device, dtype=torch.float32),
            F.one_hot(torch.tensor(A, device=self.device, dtype=torch.long), num_classes=5).float(),
            torch.tensor(np.array(SN), device=self.device, dtype=torch.float32),
        )

    def _valid_mask(self) -> np.ndarray:
        mask = np.zeros(4, dtype=np.float32)
        for a in range(4):
            dx, dy = DIRS[a]
            nx, ny = self.env.x + dx, self.env.y + dy
            if not (0 <= nx < self.env.size and 0 <= ny < self.env.size):
                mask[a] = -1e9
        return mask

    def step_once(self):
        self.step_num += 1
        s = self.env.state_vec()
        self.visit_counts[self.env.y, self.env.x] += 1
        mask = self._valid_mask()
        s_t = torch.tensor(s, device=self.device, dtype=torch.float32).unsqueeze(0)
        m_t = torch.tensor(mask, device=self.device, dtype=torch.float32).unsqueeze(0)

        # Strict on-policy Categorical sampling with valid action mask (no novelty/noise mismatch)
        with torch.no_grad():
            dist = torch.distributions.Categorical(logits=self.policy(s_t) + m_t)
            action = int(dist.sample().item())
        ext_r, tag, jp = self.env.step(action)
        self.day_ext_return += ext_r
        s_next = self.env.state_vec()
        with torch.no_grad():
            a_oh = F.one_hot(torch.tensor([action], device=self.device), num_classes=5).float()
            pred = self.wm(s_t, a_oh).squeeze(0).cpu().numpy()
            surprise = float(np.mean((pred - s_next) ** 2))
        self.last_surprise = round(surprise, 4)
        total_r = ext_r + 2.0 * surprise
        self.replay_buf.append((s, action, s_next, total_r))
        self.day_episode.append((s, mask, action, total_r))
        if tag:
            ev = EpisodeEvent(self.day, self.step_num, self.env.x, self.env.y, round(self.env.energy, 1), self.last_surprise, tag, jp)
            self.memories.append(asdict(ev))
        if self.step_num >= 40:
            self._sleep_consolidate()

    def _sleep_consolidate(self):
        # 1. World Model Consolidation
        S_all = torch.tensor(np.array([x[0] for x in self.replay_buf[-400:]]), device=self.device)
        A_all = F.one_hot(torch.tensor([x[1] for x in self.replay_buf[-400:]], device=self.device), num_classes=5).float()
        SN_all = torch.tensor(np.array([x[2] for x in self.replay_buf[-400:]]), device=self.device)
        self.wm.train()
        wm_loss_val = 0.0
        for _ in range(25):
            loss = F.mse_loss(self.wm(S_all, A_all), SN_all)
            self.wm_opt.zero_grad(); loss.backward(); self.wm_opt.step()
            wm_loss_val = float(loss.item())
        self.wm.eval()
        self.last_sleep_mse = round(wm_loss_val, 5)
        with torch.no_grad():
            S_ho, A_ho, SN_ho = self.heldout
            self.last_heldout_mse = round(float(F.mse_loss(self.wm(S_ho, A_ho), SN_ho).item()), 5)

        # 2. Strict On-Policy REINFORCE (same valid_mask as behavior policy)
        if self.day_episode:
            S_ep = torch.tensor(np.array([x[0] for x in self.day_episode]), device=self.device)
            M_ep = torch.tensor(np.array([x[1] for x in self.day_episode]), device=self.device)
            A_ep = torch.tensor([x[2] for x in self.day_episode], device=self.device, dtype=torch.long)
            R_ep = np.array([x[3] for x in self.day_episode], dtype=np.float32)
            # Discounted returns
            G, ret = 0.0, np.zeros_like(R_ep)
            for i in reversed(range(len(R_ep))):
                G = R_ep[i] + 0.95 * G
                ret[i] = G
            ret = (ret - ret.mean()) / (ret.std() + 1e-6)
            ret_t = torch.tensor(ret, device=self.device)
            self.policy.train()
            dist = torch.distributions.Categorical(logits=self.policy(S_ep) + M_ep)
            pol_loss = -(dist.log_prob(A_ep) * ret_t).mean() - 0.01 * dist.entropy().mean()
            self.pol_opt.zero_grad(); pol_loss.backward(); self.pol_opt.step()
            self.policy.eval()
            self.last_pol_loss = round(float(pol_loss.item()), 4)
            self.day_episode.clear()

        self.last_day_ext_return = round(self.day_ext_return, 2)
        self.day_ext_return = 0.0
        self.day += 1
        self.step_num = 0
        self.env.reset_world()
        self.visit_counts.fill(0)

    def run_day_and_sleep(self, steps: int = 40):
        rem = max(1, 40 - self.step_num)
        for _ in range(rem):
            self.step_once()

    def snapshot(self):
        return {
            "day": self.day,
            "step": self.step_num,
            "x": int(self.env.x),
            "y": int(self.env.y),
            "energy": round(self.env.energy, 1),
            "has_wood": bool(self.env.has_wood),
            "surprise": self.last_surprise,
            "sleep_mse": self.last_sleep_mse,
            "heldout_mse": self.last_heldout_mse,
            "coverage_pct": round(100.0 * float(np.sum(self.visit_counts > 0)) / (self.env.size * self.env.size), 1),
            "ext_return": self.last_day_ext_return,
            "grid": self.env.grid.tolist(),
            "recent_memories": self.memories[-8:][::-1],
            "total_memories": len(self.memories),
        }


app = FastAPI(title="Project TAMASHII — Live Artificial Life UI")
state: LiveTamashiiState | None = None


@app.on_event("startup")
def _startup():
    global state
    state = LiveTamashiiState()
    state.run_day_and_sleep(40)  # Start with Day 1 lived memories!


@app.get("/api/state")
def get_state():
    return state.snapshot()


@app.post("/api/step")
def api_step():
    state.step_once()
    return state.snapshot()


@app.post("/api/day")
def api_day():
    state.run_day_and_sleep(40)
    return state.snapshot()


@app.post("/api/chat")
def api_chat(req: ChatReq):
    s_str = f"現在: Day {state.day}, 座標({state.env.x},{state.env.y}), 体力{int(state.env.energy)}/100, 木の板={'所持' if state.env.has_wood else 'なし'}"
    reply, recalled = ask_tamashii(state.model, state.tok, req.message, state.memories, device=str(state.device), state_str=s_str, current_day=state.day)
    return {"reply": reply, "recalled": recalled}


HTML_PAGE = """<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="utf-8" />
<title>Project TAMASHII — Live Artificial Life</title>
<style>
  body { font-family: 'Segoe UI', sans-serif; background: #0f172a; color: #e2e8f0; margin: 0; padding: 20px; }
  .wrap { max-width: 1100px; margin: auto; display: grid; grid-template-columns: 440px 1fr; gap: 20px; }
  .card { background: #1e293b; border-radius: 12px; padding: 16px; border: 1px solid #334155; }
  h1 { margin: 0 0 12px; font-size: 20px; color: #38bdf8; }
  canvas { background: #f4f1de; border-radius: 8px; display: block; margin: 0 auto 12px; }
  .btns { display: flex; gap: 8px; margin-bottom: 12px; }
  button { background: #2563eb; color: #fff; border: none; border-radius: 8px; padding: 8px 14px; cursor: pointer; font-weight: 600; }
  button:hover { background: #1d4ed8; }
  .stats { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; font-size: 13px; margin-bottom: 12px; }
  .stat { background: #0f172a; padding: 6px 10px; border-radius: 6px; }
  .mem { font-size: 12px; max-height: 180px; overflow-y: auto; background: #0f172a; padding: 8px; border-radius: 8px; }
  .mem div { margin-bottom: 5px; border-left: 3px solid #38bdf8; padding-left: 6px; }
  .chat-log { height: 340px; overflow-y: auto; background: #0f172a; padding: 12px; border-radius: 8px; margin-bottom: 10px; font-size: 14px; }
  .msg-u { color: #93c5fd; margin-bottom: 8px; }
  .msg-a { color: #86efac; margin-bottom: 12px; }
  .recalled { font-size: 11px; color: #94a3b8; margin-top: 3px; }
  .row { display: flex; gap: 8px; }
  input { flex: 1; background: #0f172a; color: #fff; border: 1px solid #475569; border-radius: 8px; padding: 10px; }
</style>
</head>
<body>
<div class="wrap">
  <div class="card">
    <h1>Project TAMASHII — 仮想世界</h1>
    <canvas id="world" width="384" height="384"></canvas>
    <div class="btns">
      <button onclick="doStep()">1ステップ</button>
      <button onclick="doDay()">1日＋睡眠学習</button>
      <button id="autoBtn" onclick="toggleAuto()" style="background:#059669;">自動ライブ開始</button>
    </div>
    <div class="stats" id="stats"></div>
    <div style="font-size:12px;color:#94a3b8;margin-bottom:4px;">最新のエピソード記憶</div>
    <div class="mem" id="mem"></div>
  </div>
  <div class="card">
    <h1>TAMASHII (自作125M LLM) と会話</h1>
    <div class="chat-log" id="chat"></div>
    <div class="row">
      <input id="inp" placeholder="例: 川はどうやって渡ったの？ / 食べ物は見つかった？" onkeydown="if(event.key==='Enter')send()" />
      <button onclick="send()">送信</button>
    </div>
  </div>
</div>
<script>
const COLORS = ['#f4f1de', '#3b82f6', '#a16207', '#16a34a', '#f59e0b'];
function render(s) {
  const ctx = document.getElementById('world').getContext('2d');
  const sz = 32;
  for (let y = 0; y < 12; y++) {
    for (let x = 0; x < 12; x++) {
      ctx.fillStyle = COLORS[s.grid[y][x]];
      ctx.fillRect(x*sz, y*sz, sz-1, sz-1);
    }
  }
  ctx.fillStyle = '#dc2626';
  ctx.beginPath();
  ctx.arc(s.x*sz + sz/2, s.y*sz + sz/2, 11, 0, Math.PI*2);
  ctx.fill();
  document.getElementById('stats').innerHTML = `
    <div class="stat">Day: <b>${s.day}</b> (Step ${s.step}) / 体力 <b>${s.energy}</b></div>
    <div class="stat">木の板: <b>${s.has_wood ? '所持' : 'なし'}</b> / 探索率 <b>${s.coverage_pct}%</b></div>
    <div class="stat">Surprise: <b>${s.surprise}</b> / Held-out MSE <b>${s.heldout_mse}</b></div>
    <div class="stat">前日Ext報酬: <b>${s.ext_return}</b></div>`;
  document.getElementById('mem').innerHTML = s.recent_memories.map(m =>
    `<div><b>Day ${m.day}</b>: ${m.jp_text}</div>`).join('');
}
async function refresh() { render(await (await fetch('/api/state')).json()); }
async function doStep() { render(await (await fetch('/api/step', {method:'POST'})).json()); }
async function doDay() { render(await (await fetch('/api/day', {method:'POST'})).json()); }
let autoTimer = null;
function toggleAuto() {
  const btn = document.getElementById('autoBtn');
  if (autoTimer) {
    clearInterval(autoTimer); autoTimer = null;
    btn.textContent = '自動ライブ開始'; btn.style.background = '#059669';
  } else {
    autoTimer = setInterval(doStep, 220);
    btn.textContent = 'ライブ停止'; btn.style.background = '#dc2626';
  }
}
async function send() {
  const inp = document.getElementById('inp');
  const msg = inp.value.trim(); if (!msg) return; inp.value = '';
  const log = document.getElementById('chat');
  log.innerHTML += `<div class="msg-u"><b>あなた:</b> ${msg}</div>`;
  const r = await (await fetch('/api/chat', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({message:msg})})).json();
  const rec = r.recalled.map(m => `Day ${m.day}: ${m.jp_text}`).join(' / ');
  log.innerHTML += `<div class="msg-a"><b>TAMASHII (125M):</b> ${r.reply}<div class="recalled">[想起] ${rec}</div></div>`;
  log.scrollTop = log.scrollHeight;
}
refresh();
</script>
</body>
</html>"""


@app.get("/", response_class=HTMLResponse)
def index():
    return HTML_PAGE


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8092, log_level="warning")
