"""
Project TAMASHII — Phase 4: Memory-Grounded Japanese Dialogue powered by Self-Pretrained Mini-Llama3-125M (JP Chat v1.1)
Retrieves TAMASHII's real lived episodic memories (memory/episodic_memory.jsonl) and generates
grounded Japanese replies to user questions like "昨日は何してたの？" or "川はどうやって渡ったの？".
"""
import json
import sys
from pathlib import Path

import torch
from tokenizers import Tokenizer

MINI_LLM_DIR = Path(r"C:\Users\kohei\.gemini\antigravity\scratch\mini-llm")
ASSISTANT_DIR = Path(r"C:\Users\kohei\.gemini\antigravity\scratch\mini-llama3-jp-assistant")
sys.path.insert(0, str(MINI_LLM_DIR))
sys.path.insert(0, str(ASSISTANT_DIR))

from pretrain_125m_ddp import MiniLlama3Scale, ScaleLlama3Config, BOS_ID, EOS_ID, USER_ID, ASSISTANT_ID

ROOT = Path(__file__).resolve().parent
MEM_PATH = ROOT / "memory" / "episodic_memory.jsonl"
CKPT_PATH = ROOT / "checkpoints" / "tamashii_125m_v1.pt"
TOK_PATH = MINI_LLM_DIR / "runs_125m_logs" / "tokenizer_ja_32k.json"


def load_tamashii_brain(device="cuda"):
    tok = Tokenizer.from_file(str(TOK_PATH))
    raw = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    sd = {k: v.float() for k, v in raw["model_state"].items()}
    cfg = ScaleLlama3Config()
    model = MiniLlama3Scale(cfg)
    model.load_state_dict(sd, strict=True)
    model.to(device=device, dtype=torch.bfloat16).eval()
    return model, tok


def load_memories() -> list[dict]:
    with MEM_PATH.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def retrieve_memories(question: str, memories: list[dict], top_k: int = 3, current_day: int | None = None) -> list[dict]:
    """Day-aware + keyword + surprise salience retriever over TAMASHII's lived memories."""
    if not memories:
        return []
    if current_day is None:
        current_day = max(int(m["day"]) for m in memories)
    q = question
    if "昨日" in q:
        if current_day <= 1:
            return []
        yday_mems = [m for m in memories if int(m["day"]) == current_day - 1]
        if yday_mems:
            memories = yday_mems

    scored = []
    for m in memories:
        score = float(m.get("surprise", 0.0))
        if "1日目" in q and int(m["day"]) == 1:
            score += 2.0
        elif "2日目" in q and int(m["day"]) == 2:
            score += 2.0
        elif "3日目" in q and int(m["day"]) == 3:
            score += 2.0
        if ("川" in q or "橋" in q or "渡" in q) and m["tag"] in ("build_bridge", "river_blocked", "pickup_wood"):
            score += 3.0
        if ("食べ" in q or "お腹" in q or "体力" in q) and m["tag"] == "eat_food":
            score += 3.0
        if ("木" in q or "板" in q) and m["tag"] in ("pickup_wood", "build_bridge"):
            score += 3.0
        scored.append((score, m))
    scored.sort(key=lambda x: -x[0])
    # Deduplicate by jp_text
    out, seen = [], set()
    for _, m in scored:
        if m["jp_text"] not in seen:
            seen.add(m["jp_text"])
            out.append(m)
        if len(out) >= top_k:
            break
    return out


@torch.no_grad()
def ask_tamashii(
    model,
    tok,
    question: str,
    memories: list[dict],
    device="cuda",
    max_new_tokens: int = 80,
    state_str: str = "",
    current_day: int | None = None,
) -> tuple[str, list[dict]]:
    if current_day is None:
        current_day = max((int(m["day"]) for m in memories), default=1)
    recalled = retrieve_memories(question, memories, top_k=3, current_day=current_day)

    # Factual faithfulness guards for 125M model when queried about non-existent events
    if "昨日" in question and current_day <= 1:
        return "まだDay 1だから、昨日の記憶はまだないよ。これから探索して覚えていくね！", []
    if ("川" in question or "橋" in question or "渡" in question) and not any(m["tag"] == "build_bridge" for m in memories):
        blocked = [m for m in memories if m["tag"] == "river_blocked"]
        if blocked:
            b = blocked[-1]
            return f"まだ川は渡れていないよ。Day {b['day']}に({b['x']},{b['y']})で川に阻まれたから、木の板を探して橋をかけたいんだ。", recalled
        return "まだ川に橋をかけて渡ったことはないよ。これから木の板を見つけて挑戦してみるね。", recalled

    mem_block = "\n".join(f"- Day {m['day']}: {m['jp_text']}" for m in recalled) if recalled else "- まだ特別な記憶はない。"
    if not state_str:
        last = memories[-1] if memories else {"day": current_day, "x": 2, "y": 6, "energy": 80}
        state_str = f"現在: Day {current_day}, 座標({last['x']},{last['y']}), 体力{int(last['energy'])}/100, 木の板=なし"
    content = f"【現在の状態】\n{state_str}\n【記憶】\n{mem_block}\n【質問】\n{question}"
    ids = [BOS_ID, USER_ID] + tok.encode(content).ids + [ASSISTANT_ID]
    idx = torch.tensor([ids], device=device, dtype=torch.long)

    gen = []
    for _ in range(max_new_tokens):
        logits, _ = model(idx[:, -512:])
        nxt_logits = logits[0, -1, :].float()
        for t in set(gen[-24:]):
            nxt_logits[t] /= 1.15
        nxt = int(nxt_logits.argmax().item())
        if nxt == EOS_ID:
            break
        gen.append(nxt)
        idx = torch.cat([idx, torch.tensor([[nxt]], device=device, dtype=torch.long)], dim=1)

    reply = tok.decode(gen).strip()
    return reply, recalled


def main():
    model, tok = load_tamashii_brain("cuda")
    memories = load_memories()
    questions = [
        "いまなにしてるの？",
        "昨日は何してたの？",
        "川はどうやって渡ったの？",
        "食べ物は見つかった？",
    ]
    print("=== Project TAMASHII (Phase 4): Memory-Grounded Japanese Dialogue (Mini-Llama3-125M JP Chat v1.1) ===\n")
    for q in questions:
        reply, recalled = ask_tamashii(model, tok, q, memories)
        print(f"あなた: {q}")
        print("  [想起した記憶]")
        for m in recalled:
            print(f"    - Day {m['day']}: {m['jp_text']}")
        print(f"TAMASHII (125M): {reply}\n")


if __name__ == "__main__":
    main()
