# Project TAMASHII

An artificial-life AI agent that lives in a virtual survival world, explores via World-Model curiosity, consolidates memories during nightly sleep, plans ahead with World-Model MPC, cooperates in a multi-agent society, and converses in Japanese using a self-pretrained `Mini-Llama3-125M` language model.

## Highlights

- **Virtual Survival World (`tamashii_world.py`)**: 12×12 river-divided environment with wood planks, bridges, berries, learned `CuriosityWorldModel` (MLP), Japanese episodic memory (`memory/episodic_memory.jsonl`), and nightly sleep consolidation.
- **Memory-Grounded Japanese Dialogue (`talk_to_tamashii.py`, `train_tamashii_lora.py`)**: LoRA-adapted self-pretrained `Mini-Llama3-125M` (`tamashii_125m_v1.pt`) with day-aware retrieval and factual faithfulness guards (`test_memory_faithfulness.py`, 3/3 `pytest` passing).
- **Live Interactive Web UI (`tamashii_app.py`)**: FastAPI + HTML5 Canvas + Auto-Play + strict on-policy `Categorical` REINFORCE + 4 real-time metrics (`Surprise`, `Held-out WM MSE`, `Exploration Coverage`, `External Return`) + live Japanese chat.
- **Study 4 — Artificial Sleep × Curiosity (`study4_sleep_curiosity.py`)**: 2×2 controlled factorial experiment (10 seeds × 100 days, strict on-policy REINFORCE, matched WM gradient steps `K=10`, exact paired sign-flip + Holm-Bonferroni correction).
  - Combining Curiosity + Sleep Replay (`C3`) reduced Held-out WM MSE by **55.0%** (`0.03777 -> 0.01698`, suggestive trend at `n=10`, `p_holm = 0.2168`).
- **Phase 6 / Study 4b — World-Model MPC Lookahead (`study4b_wm_mpc.py`)**: 10 seeds × 60 days comparing Model-Free REINFORCE vs. `H=4` batched World-Model MPC.
  - **External Return**: `7.76 -> 11.22` (**+44.5%**, `p = 0.02344`).
  - **Exploration–Exploitation Tradeoff**: MPC significantly narrowed Exploration Coverage (`13.95% -> 10.92%`, `p = 0.00195`) and increased Held-out WM MSE (`0.0128 -> 0.0200`, `p = 0.00195`).
- **Study 4c — Curiosity-Guided Ensemble MPC in a Non-Stationary World (`study4c_curiosity_mpc.py`)**: 10 seeds × 70 days (food shifts at Day 41), matched `E=3` ensemble, `K=10` updates/day.
  - **Held-out State MSE (Phase B)**: `M3 (β=1.5)` reduced MSE by **−22.4%** vs. `M2 (β=0)` (**`p_holm = 0.00585`**); `M4 (β=4.0)` by **−20.6%** (**`p_holm = 0.04688`**).
  - **Held-out Reward MSE (Phase B)**: `M4 (β=4.0)` reduced MSE by **−62.1%** vs. `M2` (**`p_holm = 0.00585`**), while `M3 (β=1.5)` achieved the best balance of External Return (`9.22` Phase A / `9.51` Phase B) and World-Model accuracy.
- **Study 4d — Horizon Dependence Under Matched-Difficulty Shift (`study4d_horizon_shift.py`)**: 20 fresh seeds (`100..119`) × 60 days, matched West/East difficulty (1 West, 4 East), separated RNG streams, and stratified event-balanced Phase B evaluation.
  - Matching difficulty removed `H1`'s Phase B advantage (`5.56` vs. `7.65` for `H4_b0`); none of the 3 pre-registered contrasts reached significance (`p_holm = 1.0`), while `H8_cur` exploratorily achieved the best Shift Recov10 (`5.51` vs `4.15`) and lowest stratified Macro Reward MSE (`8.42` vs `10.65`).
- **Paper Draft**: `paper/main.tex` (*Curiosity, Replay, and Planning in Non-Stationary Worlds: When Better World Models Do Not Lead to Better Decisions*).
- **Phase 7 — Multi-Agent TAMASHII Society (`tamashii_society.py`)**: 3 autonomous agents (`アオイ`, `ミドリ`, `アカネ`) in a shared 14×14 world with shared bridge crossing (87 times) and social episodic-memory exchange (48 times) over 5 days.
- **Study 5 — Bidirectional Social Learning + Pure MPC (`study5_social_learning.py`)**: 10 seeds × 40 days comparing `S0_NoShare`, `S1_RandomShare`, `S2_SurpriseShare`, `S3_SuccessShare` with pure World-Model MPC (no manual `goal_bias`, matched `K=10` WM updates/day).
  - Unbiased `S1_RandomShare` showed the strongest suggestive gains (`ExtRet 7.37 -> 8.86`, `+20.2%`; `State MSE 0.0197 -> 0.0166`, `−15.7%`, `p_holm = 0.0996`), whereas `S3_SuccessShare` inflated `Reward MSE` (`1.0932 -> 1.3002`, `+18.9%`), echoing Study 3's positive-only selection bias.

## Quick Start

```bash
# 1. Run Memory Faithfulness tests
pytest test_memory_faithfulness.py -v

# 2. Run Study 4 (2x2 Curiosity x Sleep Replay, 10 seeds)
python study4_sleep_curiosity.py

# 3. Run Phase 6 / Study 4b (World-Model MPC vs Model-Free, 10 seeds)
python study4b_wm_mpc.py

# 4. Run Phase 7 (3-Agent TAMASHII Society)
python tamashii_society.py

# 5. Launch Live Interactive Web UI (http://127.0.0.1:8092)
python tamashii_app.py
```

## Figures
- `figures/tamashii_3day_life.png`: 3-day virtual world exploration & bridge building
- `figures/study4_sleep_curiosity.png`: Study 4 2×2 learning curves (10-seed mean)
- `figures/study4b_wm_mpc.png`: Phase 6 World-Model MPC vs Model-Free (10-seed mean)
- `figures/tamashii_society.png`: Phase 7 3-agent shared world trajectories
