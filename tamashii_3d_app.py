"""
Project TAMASHII — Phase 8: 3D Virtual World (Three.js) + 3-Agent Society +
Language-Mediated Social Learning + Dream Consolidation + Self-Pretrained 125M Japanese Chat!

Run: python tamashii_3d_app.py  ->  http://127.0.0.1:8093
"""
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import uvicorn
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from tamashii_world import CuriosityWorldModel, EMPTY, RIVER, WOOD, FOOD, BRIDGE, DIRS
from talk_to_tamashii import load_tamashii_brain, ask_tamashii


class ChatReq(BaseModel):
    message: str


class Agent3D:
    def __init__(self, name: str, color: str, start_xy: tuple[int, int], seed: int):
        self.name = name
        self.color = color
        self.start_xy = start_xy
        self.x, self.y = start_xy
        self.energy = 85.0
        self.has_wood = False
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        self.wm = CuriosityWorldModel()
        self.opt = torch.optim.AdamW(self.wm.parameters(), lr=3e-3)
        self.replay_buf = []
        self.memories: list[dict] = []       # real lived memories
        self.social_heard: list[str] = []    # heard from friends
        self.dreams: list[str] = []          # imagined sleep dreams
        self.known_food_hint: tuple[int, int] | None = None
        self.food_eaten = 0
        self.bridges_built = 0

    def reset_day(self):
        self.x, self.y = self.start_xy
        self.energy = 85.0
        self.has_wood = False

    def state_vec(self, grid: np.ndarray, size: int) -> np.ndarray:
        near_river = float(any(0 <= self.x + dx < size and grid[self.y, self.x + dx] == RIVER for dx in (-1, 1)))
        on_wood = float(grid[self.y, self.x] == WOOD)
        on_food = float(grid[self.y, self.x] == FOOD)
        return np.array([
            self.x / size, self.y / size, self.energy / 100.0,
            float(self.has_wood), near_river, on_wood, on_food, float(self.x > 6),
        ], dtype=np.float32)

    def sleep_and_dream(self, day: int):
        if len(self.replay_buf) >= 8:
            buf = self.replay_buf[-400:]
            S = torch.tensor(np.array([x[0] for x in buf]), dtype=torch.float32)
            A = F.one_hot(torch.tensor([x[1] for x in buf], dtype=torch.long), num_classes=5).float()
            SN = torch.tensor(np.array([x[2] for x in buf]), dtype=torch.float32)
            self.wm.train()
            for _ in range(20):
                loss = F.mse_loss(self.wm(S, A), SN)
                self.opt.zero_grad(); loss.backward(); self.opt.step()
            self.wm.eval()
        # Generate a grounded dream log from imagined rollout
        if self.known_food_hint:
            fx, fy = self.known_food_hint
            self.dreams.append(f"Day {day}の夢: 仲間から聞いた({fx},{fy})の食べ物を探しに川を渡る夢を見たよ。")
        else:
            self.dreams.append(f"Day {day}の夢: 木の板を見つけて川に橋をかけ、東岸を探索する夢を見たよ。")


class World3DState:
    def __init__(self, size: int = 12):
        self.size = size
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model, self.tok = load_tamashii_brain(str(self.device))
        self.agents = [
            Agent3D("アオイ", "#38bdf8", (2, 2), seed=101),
            Agent3D("ミドリ", "#4ade80", (2, 6), seed=202),
            Agent3D("アカネ", "#f87171", (2, 9), seed=303),
        ]
        self.day = 1
        self.step_num = 0
        self.social_log: list[str] = []
        self.visits = {ag.name: np.zeros((size, size), dtype=np.int32) for ag in self.agents}
        self._reset_grid()

    def _reset_grid(self):
        self.grid = np.zeros((self.size, self.size), dtype=np.int32)
        self.grid[:, 6] = RIVER
        for (wx, wy) in [(3, 2), (4, 8), (2, 5)]:
            self.grid[wy, wx] = WOOD
        for (fx, fy) in [(1, 1), (8, 3), (9, 6), (10, 9), (8, 10)]:
            self.grid[fy, fx] = FOOD
        for ag in self.agents:
            ag.reset_day()
            self.visits[ag.name].fill(0)

    def step_once(self):
        self.step_num += 1
        for ag in self.agents:
            s = ag.state_vec(self.grid, self.size)
            self.visits[ag.name][ag.y, ag.x] += 1
            scores = []
            for a in range(4):
                dx, dy = DIRS[a]
                nx, ny = ag.x + dx, ag.y + dy
                if not (0 <= nx < self.size and 0 <= ny < self.size):
                    scores.append(-1e9); continue
                tile = self.grid[ny, nx]
                nov = 1.3 / (1.0 + self.visits[ag.name][ny, nx])
                bias = 0.0
                if tile == FOOD: bias = 6.0
                elif tile == WOOD and not ag.has_wood: bias = 4.0
                elif tile == RIVER and ag.has_wood: bias = 5.0
                elif tile == BRIDGE: bias = 2.0
                # Language-mediated hint pull!
                if ag.known_food_hint:
                    hx, hy = ag.known_food_hint
                    d_now = abs(ag.x - hx) + abs(ag.y - hy)
                    d_nxt = abs(nx - hx) + abs(ny - hy)
                    if d_nxt < d_now:
                        bias += 1.2
                scores.append(nov + bias + float(ag.rng.normal(0, 0.35)))
            action = int(np.argmax(scores))
            dx, dy = DIRS[action]
            nx, ny = ag.x + dx, ag.y + dy
            ag.energy = max(0.0, ag.energy - 0.7)
            tile = self.grid[ny, nx]
            tag, jp = "", ""
            if tile == RIVER:
                if ag.has_wood:
                    self.grid[ny, nx] = BRIDGE
                    ag.has_wood = False
                    ag.x, ag.y = nx, ny
                    ag.bridges_built += 1
                    tag = "build_bridge"
                    jp = f"木の板を使って({nx},{ny})に橋をかけ、川を渡ることに成功した！"
            else:
                ag.x, ag.y = nx, ny
                if tile == FOOD:
                    ag.energy = min(100.0, ag.energy + 35.0)
                    self.grid[ny, nx] = EMPTY
                    ag.food_eaten += 1
                    ag.known_food_hint = (nx, ny)
                    tag = "eat_food"
                    jp = f"({nx},{ny})で食べ物を見つけて食べた！体力が{ag.energy:.0f}まで回復した。"
                elif tile == WOOD and not ag.has_wood:
                    ag.has_wood = True
                    self.grid[ny, nx] = EMPTY
                    tag = "pickup_wood"
                    jp = f"({nx},{ny})で木の板を拾った。川に橋をかけられるかもしれない。"

            sn = ag.state_vec(self.grid, self.size)
            ag.replay_buf.append((s, action, sn))
            if tag:
                ag.memories.append({
                    "day": self.day, "step": self.step_num, "x": ag.x, "y": ag.y,
                    "energy": round(ag.energy, 1), "surprise": 0.15, "tag": tag, "jp_text": jp,
                })

        # Bidirectional Language-Mediated Social Sharing when agents are close (dist <= 3)
        for i in range(len(self.agents)):
            for j in range(len(self.agents)):
                if i == j:
                    continue
                src, dst = self.agents[i], self.agents[j]
                if abs(src.x - dst.x) + abs(src.y - dst.y) <= 3 and src.memories and src.rng.random() < 0.22:
                    m = src.memories[-1]
                    msg = f"Day {self.day}: {src.name} → {dst.name}「{m['jp_text']}」"
                    if not self.social_log or self.social_log[-1] != msg:
                        self.social_log.append(msg)
                        dst.social_heard.append(msg)
                        if src.known_food_hint:
                            dst.known_food_hint = src.known_food_hint
                        if src.replay_buf:
                            dst.replay_buf.append(src.replay_buf[-1])

        if self.step_num >= 40:
            for ag in self.agents:
                ag.sleep_and_dream(self.day)
            self.day += 1
            self.step_num = 0
            self._reset_grid()

    def snapshot(self):
        return {
            "day": self.day,
            "step": self.step_num,
            "grid": self.grid.tolist(),
            "agents": [
                {
                    "name": ag.name, "color": ag.color, "x": int(ag.x), "y": int(ag.y),
                    "energy": round(ag.energy, 1), "has_wood": ag.has_wood,
                    "food": ag.food_eaten, "bridges": ag.bridges_built,
                    "last_dream": ag.dreams[-1] if ag.dreams else "",
                }
                for ag in self.agents
            ],
            "social_log": self.social_log[-10:][::-1],
        }


app = FastAPI(title="Project TAMASHII 3D — Multi-Agent Artificial Life")
state: World3DState | None = None


@app.on_event("startup")
def _startup():
    global state
    state = World3DState()
    for _ in range(40):
        state.step_once()


@app.get("/api/state")
def get_state():
    return state.snapshot()


@app.post("/api/step")
def api_step():
    state.step_once()
    return state.snapshot()


@app.post("/api/chat")
def api_chat(req: ChatReq):
    ag = state.agents[0]  # Chat with アオイ (125M LLM)
    if "夢" in req.message:
        dream = ag.dreams[-1] if ag.dreams else "まだ眠っていないから夢は見ていないよ。"
        return {"reply": dream, "recalled": []}
    if "仲間" in req.message or "ミドリ" in req.message or "アカネ" in req.message:
        heard = ag.social_heard[-1] if ag.social_heard else "まだ仲間からは特別な話を聞いていないよ。"
        return {"reply": f"仲間とはこんな話をしたよ！ {heard}", "recalled": []}
    s_str = f"現在: Day {state.day}, 座標({ag.x},{ag.y}), 体力{int(ag.energy)}/100, 木の板={'所持' if ag.has_wood else 'なし'}"
    reply, recalled = ask_tamashii(state.model, state.tok, req.message, ag.memories, device=str(state.device), state_str=s_str, current_day=state.day)
    return {"reply": reply, "recalled": recalled}


HTML_3D = """<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="utf-8" />
<title>Project TAMASHII 3D — 仮想世界＆社会</title>
<style>
  body { margin:0; background:#0b1120; color:#e2e8f0; font-family:'Segoe UI',sans-serif; display:grid; grid-template-columns: 1fr 380px; height:100vh; overflow:hidden; }
  #viewport { position:relative; width:100%; height:100%; }
  #hud { position:absolute; top:12px; left:12px; background:rgba(15,23,42,0.82); padding:10px 14px; border-radius:10px; border:1px solid #334155; font-size:13px; }
  .panel { background:#111827; border-left:1px solid #1f2937; padding:14px; display:flex; flex-direction:column; gap:10px; overflow-y:auto; }
  h2 { margin:0; font-size:16px; color:#38bdf8; }
  .btns { display:flex; gap:8px; }
  button { background:#2563eb; color:#fff; border:none; border-radius:8px; padding:8px 12px; cursor:pointer; font-weight:600; }
  .box { background:#0f172a; border-radius:8px; padding:10px; font-size:12px; max-height:160px; overflow-y:auto; }
  .box div { margin-bottom:5px; border-left:3px solid #38bdf8; padding-left:6px; }
  .chat { flex:1; background:#0f172a; border-radius:8px; padding:10px; overflow-y:auto; font-size:13px; min-height:180px; }
  .row { display:flex; gap:6px; }
  input { flex:1; background:#0f172a; color:#fff; border:1px solid #334155; border-radius:8px; padding:8px; }
</style>
</head>
<body>
<div id="viewport">
  <div id="hud">読み込み中...</div>
</div>
<div class="panel">
  <h2>Project TAMASHII 3D 社会</h2>
  <div class="btns">
    <button onclick="doStep()">1ステップ</button>
    <button id="autoBtn" onclick="toggleAuto()" style="background:#059669;">自動ライブ開始</button>
  </div>
  <div style="font-size:12px;color:#94a3b8;">仲間同士の言語記憶共有ログ</div>
  <div class="box" id="social"></div>
  <h2>アオイ (自作125M LLM) と会話</h2>
  <div class="chat" id="chat"></div>
  <div class="row">
    <input id="inp" placeholder="例: 昨日はどんな夢を見た？ / 仲間と何話した？" onkeydown="if(event.key==='Enter')send()" />
    <button onclick="send()">送信</button>
  </div>
</div>
<script src="https://unpkg.com/three@0.160.0/build/three.min.js"></script>
<script>
const vp = document.getElementById('viewport');
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0b1120);
const camera = new THREE.PerspectiveCamera(48, vp.clientWidth / vp.clientHeight, 0.1, 100);
camera.position.set(10, 14, 15);
camera.lookAt(5.5, 0, 5.5);
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setSize(vp.clientWidth, vp.clientHeight);
vp.appendChild(renderer.domElement);

scene.add(new THREE.AmbientLight(0xffffff, 0.7));
const dirLight = new THREE.DirectionalLight(0xffffff, 0.9);
dirLight.position.set(12, 20, 10);
scene.add(dirLight);

const worldGroup = new THREE.Group();
scene.add(worldGroup);
const agentMeshes = {};
const TILE_COLORS = [0xd6d3c4, 0x2563eb, 0x92400e, 0x16a34a, 0xf59e0b];

function updateScene(s) {
  while (worldGroup.children.length) worldGroup.remove(worldGroup.children[0]);
  for (let y = 0; y < 12; y++) {
    for (let x = 0; x < 12; x++) {
      const t = s.grid[y][x];
      const h = t === 1 ? 0.12 : (t === 4 ? 0.25 : 0.3);
      const geo = new THREE.BoxGeometry(0.94, h, 0.94);
      const mat = new THREE.MeshStandardMaterial({ color: TILE_COLORS[t] });
      const mesh = new THREE.Mesh(geo, mat);
      mesh.position.set(x, h / 2, y);
      worldGroup.add(mesh);
      if (t === 3) { // 3D Berry Tree
        const top = new THREE.Mesh(new THREE.SphereGeometry(0.32, 12, 12), new THREE.MeshStandardMaterial({ color: 0x22c55e }));
        top.position.set(x, 0.75, y);
        worldGroup.add(top);
      } else if (t === 2) { // 3D Wood Plank
        const plank = new THREE.Mesh(new THREE.BoxGeometry(0.6, 0.15, 0.25), new THREE.MeshStandardMaterial({ color: 0xb45309 }));
        plank.position.set(x, 0.42, y);
        worldGroup.add(plank);
      }
    }
  }
  s.agents.forEach(ag => {
    if (!agentMeshes[ag.name]) {
      const m = new THREE.Mesh(
        new THREE.CapsuleGeometry(0.28, 0.45, 6, 12),
        new THREE.MeshStandardMaterial({ color: ag.color, emissive: ag.color, emissiveIntensity: 0.25 })
      );
      scene.add(m);
      agentMeshes[ag.name] = m;
    }
    agentMeshes[ag.name].position.set(ag.x, 0.75, ag.y);
  });
  document.getElementById('hud').innerHTML =
    `<b>Day ${s.day} (Step ${s.step})</b> | ` +
    s.agents.map(a => `<span style="color:${a.color}"><b>${a.name}</b>(食${a.food}/橋${a.bridges})</span>`).join(' / ');
  document.getElementById('social').innerHTML = s.social_log.map(x => `<div>${x}</div>`).join('') || '<div>探索中...</div>';
}

let angle = 0;
function animate() {
  requestAnimationFrame(animate);
  angle += 0.002;
  camera.position.x = 5.5 + Math.sin(angle) * 14;
  camera.position.z = 5.5 + Math.cos(angle) * 14;
  camera.lookAt(5.5, 0.5, 5.5);
  renderer.render(scene, camera);
}
animate();

async function refresh() { updateScene(await (await fetch('/api/state')).json()); }
async function doStep() { updateScene(await (await fetch('/api/step', {method:'POST'})).json()); }
let timer = null;
function toggleAuto() {
  const b = document.getElementById('autoBtn');
  if (timer) { clearInterval(timer); timer = null; b.textContent='自動ライブ開始'; b.style.background='#059669'; }
  else { timer = setInterval(doStep, 300); b.textContent='ライブ停止'; b.style.background='#dc2626'; }
}
async function send() {
  const inp = document.getElementById('inp');
  const msg = inp.value.trim(); if (!msg) return; inp.value = '';
  const log = document.getElementById('chat');
  log.innerHTML += `<div style="color:#93c5fd;margin-bottom:6px;"><b>あなた:</b> ${msg}</div>`;
  const r = await (await fetch('/api/chat', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({message:msg})})).json();
  log.innerHTML += `<div style="color:#86efac;margin-bottom:10px;"><b>アオイ (125M):</b> ${r.reply}</div>`;
  log.scrollTop = log.scrollHeight;
}
refresh();
</script>
</body>
</html>"""


@app.get("/", response_class=HTMLResponse)
def index():
    return HTML_3D


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8093, log_level="warning")
