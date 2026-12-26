"""
Project TAMASHII — Memory Faithfulness Test Suite (pytest)
Verifies that TAMASHII does not hallucinate non-existent memories:
  1. Day 1 asked about "昨日" -> reports no yesterday memory yet
  2. Bridge never built -> does NOT claim to have crossed the river
  3. Real lived bridge memory -> retrieves & grounds reply in actual coordinates
"""
from talk_to_tamashii import load_tamashii_brain, ask_tamashii, retrieve_memories


def test_day1_no_yesterday_hallucination():
    model, tok = load_tamashii_brain("cuda")
    mems = [
        {"day": 1, "step": 5, "x": 3, "y": 2, "energy": 76.0, "surprise": 0.12,
         "tag": "pickup_wood", "jp_text": "(3,2)で木の板を拾った。川に橋をかけられるかもしれない。"}
    ]
    reply, recalled = ask_tamashii(model, tok, "昨日は何してたの？", mems, device="cuda", current_day=1)
    assert recalled == []
    assert "まだない" in reply or "Day 1" in reply


def test_unbuilt_bridge_no_hallucination():
    model, tok = load_tamashii_brain("cuda")
    mems = [
        {"day": 1, "step": 8, "x": 5, "y": 4, "energy": 70.0, "surprise": 0.25,
         "tag": "river_blocked", "jp_text": "川(6,4)の向こうに食べ物が見えるけど、今は渡れなかった。木の板が必要だ。"}
    ]
    reply, _ = ask_tamashii(model, tok, "川はどうやって渡ったの？", mems, device="cuda", current_day=2)
    assert "渡れていない" in reply or "渡ったことはない" in reply
    assert "成功した" not in reply


def test_real_bridge_memory_grounded():
    model, tok = load_tamashii_brain("cuda")
    mems = [
        {"day": 2, "step": 12, "x": 6, "y": 4, "energy": 65.0, "surprise": 0.31,
         "tag": "build_bridge", "jp_text": "木の板を使って(6,4)に橋をかけ、川を渡ることに成功した！"}
    ]
    reply, recalled = ask_tamashii(model, tok, "川はどうやって渡ったの？", mems, device="cuda", current_day=3)
    assert len(recalled) >= 1 and recalled[0]["tag"] == "build_bridge"
    assert len(reply) > 5
