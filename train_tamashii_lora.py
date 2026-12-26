"""
Project TAMASHII — Phase 4b: Train First-Person Episodic-Memory LoRA on Mini-Llama3-125M (JP Chat v1.1)
Fixes the echoing bug ("いまなにしてるの？" -> "はい、いまなにしてるよ。") by teaching our 125M model
to synthesize natural, first-person Japanese responses grounded in TAMASHII's live state & episodic memories!
"""
import copy
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

MINI_LLM_DIR = Path(r"C:\Users\kohei\.gemini\antigravity\scratch\mini-llm")
sys.path.insert(0, str(MINI_LLM_DIR))

from pretrain_125m_ddp import MiniLlama3Scale, ScaleLlama3Config, BOS_ID, EOS_ID, USER_ID, ASSISTANT_ID

ROOT = Path(__file__).resolve().parent
CKPT_DIR = ROOT / "checkpoints"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
BASE_CKPT = Path(r"C:\Users\kohei\.gemini\antigravity\scratch\mini-llama3-jp-assistant\checkpoints\mini_llama3_125m_jp_chat_v1_1.pt")
TOK_PATH = MINI_LLM_DIR / "runs_125m_logs" / "tokenizer_ja_32k.json"


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 32.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.scale = alpha / r
        self.A = nn.Parameter(torch.randn(r, base.in_features) * 0.02)
        self.B = nn.Parameter(torch.zeros(base.out_features, r))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + F.linear(F.linear(x, self.A), self.B) * self.scale

    def merge(self) -> nn.Linear:
        w = self.base.weight.data.float() + (self.B.data.float() @ self.A.data.float()) * self.scale
        self.base.weight.data.copy_(w.to(self.base.weight.dtype))
        return self.base


def apply_lora(model: nn.Module, r: int = 16, alpha: float = 32.0):
    for blk in model.blocks:
        for parent in (blk.attn, blk.ffn):
            for name, child in list(parent.named_children()):
                if isinstance(child, nn.Linear):
                    setattr(parent, name, LoRALinear(child, r=r, alpha=alpha))


def merge_lora(model: nn.Module):
    for blk in model.blocks:
        for parent in (blk.attn, blk.ffn):
            for name, child in list(parent.named_children()):
                if isinstance(child, LoRALinear):
                    setattr(parent, name, child.merge())


def build_synthetic_episodic_dataset(n_samples: int = 1200, seed: int = 42) -> list[tuple[str, str]]:
    rng = random.Random(seed)
    data = []
    q_now = ["いまなにしてるの？", "今なにしてるの？", "今どこにいるの？", "現在の状況を教えて。", "今どんな感じ？"]
    q_yest = ["昨日は何してたの？", "昨日はどんなことがあった？", "最近の出来事を教えて。", "何をしてたの？"]
    q_river = ["川はどうやって渡ったの？", "川を渡れた？", "橋は作れた？", "川の向こうに行けた？"]
    q_food = ["食べ物は見つかった？", "お腹は空いてる？", "体力は大丈夫？", "何か食べた？"]
    q_wood = ["木の板は持ってる？", "木の板は何に使うの？", "道具は見つかった？"]

    for _ in range(n_samples):
        day = rng.randint(1, 10)
        x, y = rng.randint(0, 11), rng.randint(0, 11)
        en = rng.randint(35, 100)
        has_wood = rng.choice([True, False])
        bx, by = 6, rng.randint(0, 11)
        fx, fy = rng.randint(7, 11), rng.randint(0, 11)
        wx, wy = rng.randint(1, 5), rng.randint(0, 11)
        cat = rng.choice(["now", "yest", "river_ok", "river_no", "food", "wood"])

        state_str = f"現在: Day {day}, 座標({x},{y}), 体力{en}/100, 木の板={'所持' if has_wood else 'なし'}"
        if cat == "now":
            mems = [
                f"- Day {day}: ({wx},{wy})で木の板を拾った。",
                f"- Day {day}: ({fx},{fy})で食べ物を見つけて食べた！体力が{en}まで回復した。",
            ]
            q = rng.choice(q_now)
            ans = (
                f"いまはDay {day}で、座標({x},{y})のあたりを探索しているよ。体力は{en}で、"
                + ("木の板を持っているから川に橋をかけられそう！" if has_wood else "食べ物や木の板を探しているところだよ。")
            )
        elif cat == "yest":
            prev = max(1, day - 1)
            mems = [
                f"- Day {prev}: 川({bx},{by})の向こうに食べ物が見えるけど、今は渡れなかった。木の板が必要だ。",
                f"- Day {prev}: ({wx},{wy})で木の板を拾った。",
                f"- Day {prev}: 木の板を使って({bx},{by})に橋をかけ、川を渡ることに成功した！",
            ]
            q = rng.choice(q_yest)
            ans = f"昨日は({wx},{wy})で木の板を拾って、川({bx},{by})に橋をかけて渡ることに成功したよ！次はもっと遠くまで探索したいな。"
        elif cat == "river_ok":
            mems = [
                f"- Day {day}: ({wx},{wy})で木の板を拾った。川に橋をかけられるかもしれない。",
                f"- Day {day}: 木の板を使って({bx},{by})に橋をかけ、川を渡ることに成功した！",
            ]
            q = rng.choice(q_river)
            ans = f"({wx},{wy})で見つけた木の板を使って、({bx},{by})に橋をかけて川を渡ったよ！"
        elif cat == "river_no":
            mems = [
                f"- Day {day}: 川({bx},{by})の向こうに食べ物が見えるけど、今は渡れなかった。木の板が必要だ。",
            ]
            q = rng.choice(q_river)
            ans = f"川({bx},{by})の向こうに食べ物が見えたんだけど、まだ渡れなかったんだ。木の板を探して橋をかけたいよ。"
        elif cat == "food":
            mems = [
                f"- Day {day}: ({fx},{fy})で食べ物を見つけて食べた！体力が{en}まで回復した。",
            ]
            q = rng.choice(q_food)
            ans = f"うん、({fx},{fy})で食べ物を見つけて食べたよ！おかげで体力も{en}まで回復したんだ。"
        else:
            mems = [
                f"- Day {day}: ({wx},{wy})で木の板を拾った。川に橋をかけられるかもしれない。",
            ]
            q = rng.choice(q_wood)
            ans = (
                f"木の板は({wx},{wy})で拾って持っているよ！川に橋をかけて向こう岸へ渡るために使うんだ。"
                if has_wood
                else f"今は手元にないけど、({wx},{wy})あたりで木の板を見つけたことがあるよ。川に橋をかけるのに必要なんだ。"
            )

        user_prompt = f"【現在の状態】\n{state_str}\n【記憶】\n" + "\n".join(mems) + f"\n【質問】\n{q}"
        data.append((user_prompt, ans))
    return data


def main():
    t0 = time.time()
    device = torch.device("cuda")
    tok = Tokenizer.from_file(str(TOK_PATH))
    raw = torch.load(BASE_CKPT, map_location="cpu", weights_only=False)
    cfg = ScaleLlama3Config()
    model = MiniLlama3Scale(cfg)
    model.load_state_dict({k: v.float() for k, v in raw["model_state"].items()}, strict=True)
    apply_lora(model, r=16, alpha=32.0)
    model.to(device=device, dtype=torch.bfloat16)

    pairs = build_synthetic_episodic_dataset(1200, seed=42)
    encoded = []
    for u_txt, a_txt in pairs:
        u_ids = [BOS_ID, USER_ID] + tok.encode(u_txt).ids + [ASSISTANT_ID]
        a_ids = tok.encode(a_txt).ids + [EOS_ID]
        full = u_ids + a_ids
        labels = [-100] * len(u_ids) + a_ids
        encoded.append((full, labels))

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3e-4, weight_decay=0.01)
    model.train()
    batch_size = 16
    for ep in range(1, 4):
        random.shuffle(encoded)
        tot_loss, steps = 0.0, 0
        for i in range(0, len(encoded), batch_size):
            batch = encoded[i : i + batch_size]
            max_l = max(len(x[0]) for x in batch)
            inp = torch.full((len(batch), max_l), 0, dtype=torch.long, device=device)
            lbl = torch.full((len(batch), max_l), -100, dtype=torch.long, device=device)
            for bi, (f_ids, l_ids) in enumerate(batch):
                inp[bi, : len(f_ids)] = torch.tensor(f_ids, dtype=torch.long)
                lbl[bi, : len(l_ids)] = torch.tensor(l_ids, dtype=torch.long)
            logits, _ = model(inp[:, :-1])
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), lbl[:, 1:].reshape(-1), ignore_index=-100)
            opt.zero_grad(); loss.backward(); opt.step()
            tot_loss += float(loss.item()); steps += 1
        print(f"  Epoch {ep}/3 | loss={tot_loss / steps:.4f} ({time.time() - t0:.1f}s)", flush=True)

    merge_lora(model)
    out_ckpt = CKPT_DIR / "tamashii_125m_v1.pt"
    torch.save({"model_state": {k: v.cpu().to(torch.bfloat16) for k, v in model.state_dict().items()}}, out_ckpt)
    print(f"Saved merged TAMASHII brain -> {out_ckpt} ({time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
