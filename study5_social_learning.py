"""
Project TAMASHII — Study 5: Can Artificial Agents Learn from Each Other's Memories?
Controlled 10-seed x 40-day x 2-agent experiment using PURE World-Model MPC (no goal_bias!):
  - 2 agents (Agent A starts north (2,2), Agent B starts south (2,9)) in a 12x12 survival world.
  - Both agents act via World-Model MPC (H=4, K=10 rollouts, eps=0.10) — zero manual heuristics.
  - Strictly matched WM compute (K=10 gradient steps/day, batch=64) across ALL 4 conditions:
      * S0_NoShare       : Personal replay buffer only
      * S1_RandomShare   : Bidirectional sharing of 10 random transitions/day
      * S2_SurpriseShare : Bidirectional sharing of top-10 highest-surprise transitions/day
      * S3_SuccessShare  : Bidirectional sharing of top-10 highest-reward transitions/day
  - Exact paired sign-flip permutation tests (1,024) + Holm-Bonferroni correction vs S0_NoShare.
"""
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from tamashii_world import DIRS
from study4_sleep_curiosity import exact_paired_sign_flip_p, holm_bonferroni
from study4c_curiosity_mpc import NonStationaryWorld, valid_mask, build_heldout
from study4_sleep_curiosity import Study4WorldModel

ROOT = Path(__file__).resolve().parent
RES_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"
RES_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)


@torch.no_grad()
def mpc_action_single(wm: Study4WorldModel, s_np: np.ndarray, mask_np: np.ndarray, rng: np.random.Generator, horizon: int = 4, n_rollouts: int = 10) -> int:
    valid_actions = [a for a in range(4) if mask_np[a] == 0.0]
    if rng.random() < 0.10:
        return int(rng.choice(valid_actions))
    n_va = len(valid_actions)
    B = n_va * n_rollouts
    s_cur = torch.tensor(s_np, dtype=torch.float32).unsqueeze(0).repeat(B, 1)
    first_a = np.repeat(valid_actions, n_rollouts)
    total_r = torch.zeros(B, dtype=torch.float32)
    for h in range(horizon):
        a_idx = torch.tensor(first_a if h == 0 else rng.integers(0, 4, size=B), dtype=torch.long)
        a_oh = F.one_hot(a_idx, num_classes=4).float()
        s_nxt, r_hat = wm(s_cur, a_oh)
        total_r += (0.95 ** h) * r_hat
        s_cur = s_nxt.clamp(-0.2, 1.2)
    scores = total_r.view(n_va, n_rollouts).mean(dim=1).numpy()
    return int(valid_actions[int(np.argmax(scores))])


def run_social_condition(seed: int, share_mode: str, heldout, n_days: int = 40, steps_per_day: int = 40) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    starts = [(2, 2), (2, 9)]
    wms = [Study4WorldModel(s_dim=12, n_actions=4) for _ in range(2)]
    opts = [torch.optim.AdamW(w.parameters(), lr=3e-3) for w in wms]
    bufs = [[], []]  # (s, a, sn, r)

    S_ho, A_ho, SN_ho, R_ho = heldout
    hist_ext = []

    for day in range(1, n_days + 1):
        day_trans = [[], []]  # (s, a, sn, r, surprise)
        day_rets = [0.0, 0.0]

        for ag_i in range(2):
            env = NonStationaryWorld()
            env.reset_with_phase(shifted=False)
            env.x, env.y = starts[ag_i]
            for _ in range(steps_per_day):
                s = env.obs_vec()
                mask = valid_mask(env)
                if day <= 3:
                    valid = [a for a in range(4) if mask[a] == 0.0]
                    a = int(rng.choice(valid))
                else:
                    a = mpc_action_single(wms[ag_i], s, mask, rng, horizon=4, n_rollouts=10)
                ext_r, _, _ = env.step(a)
                sn = env.obs_vec()
                day_rets[ag_i] += ext_r
                with torch.no_grad():
                    a_oh = F.one_hot(torch.tensor([a]), num_classes=4).float()
                    p_sn, p_r = wms[ag_i](torch.tensor(s).unsqueeze(0), a_oh)
                    surp = float(F.mse_loss(p_sn.squeeze(0), torch.tensor(sn)).item()) + 0.5 * float((p_r.item() - ext_r) ** 2)
                day_trans[ag_i].append((s, a, sn, ext_r, surp))
                bufs[ag_i].append((s, a, sn, ext_r))
                if len(bufs[ag_i]) > 800:
                    bufs[ag_i].pop(0)

        # Bidirectional Symmetric Social Memory Exchange (A <-> B)
        if share_mode != "S0_NoShare":
            for src, dst in [(0, 1), (1, 0)]:
                cand = day_trans[src]
                if share_mode == "S1_RandomShare":
                    idxs = rng.choice(len(cand), size=min(10, len(cand)), replace=False)
                    shared = [cand[i] for i in idxs]
                elif share_mode == "S2_SurpriseShare":
                    shared = sorted(cand, key=lambda x: -x[4])[:10]
                elif share_mode == "S3_SuccessShare":
                    shared = sorted(cand, key=lambda x: -x[3])[:10]
                else:
                    shared = []
                for (s, a, sn, r, _) in shared:
                    bufs[dst].append((s, a, sn, r))
                    if len(bufs[dst]) > 800:
                        bufs[dst].pop(0)

        # Matched Nightly Sleep Consolidation (K=10 steps/day for each agent)
        for ag_i in range(2):
            wms[ag_i].train()
            buf = bufs[ag_i]
            for _ in range(10):
                idxs = rng.integers(0, len(buf), size=min(64, len(buf)))
                b_s = torch.tensor(np.array([buf[i][0] for i in idxs]), dtype=torch.float32)
                b_a = F.one_hot(torch.tensor([buf[i][1] for i in idxs], dtype=torch.long), num_classes=4).float()
                b_sn = torch.tensor(np.array([buf[i][2] for i in idxs]), dtype=torch.float32)
                b_r = torch.tensor(np.array([buf[i][3] for i in idxs]), dtype=torch.float32)
                p_sn, p_r = wms[ag_i](b_s, b_a)
                loss = F.mse_loss(p_sn, b_sn) + 0.5 * F.mse_loss(p_r, b_r)
                opts[ag_i].zero_grad(); loss.backward(); opts[ag_i].step()
            wms[ag_i].eval()

        hist_ext.append(0.5 * (day_rets[0] + day_rets[1]))

    # Final Held-out State & Reward MSE averaged across both agents
    st_mses, rw_mses = [], []
    with torch.no_grad():
        for ag_i in range(2):
            p_sn, p_r = wms[ag_i](S_ho, A_ho)
            st_mses.append(float(F.mse_loss(p_sn, SN_ho).item()))
            rw_mses.append(float(F.mse_loss(p_r, R_ho).item()))

    return {
        "final15_ext_return": float(np.mean(hist_ext[-15:])),
        "heldout_state_mse": float(np.mean(st_mses)),
        "heldout_rew_mse": float(np.mean(rw_mses)),
        "curve_ext": hist_ext,
    }


def main():
    t0 = time.perf_counter()
    heldout = build_heldout(shifted=False, n_samples=400, seed=5555)
    seeds = list(range(10))
    modes = ["S0_NoShare", "S1_RandomShare", "S2_SurpriseShare", "S3_SuccessShare"]

    per_seed = {m: [] for m in modes}
    for mode in modes:
        for sd in seeds:
            per_seed[mode].append(run_social_condition(sd, mode, heldout))
        er = np.mean([x["final15_ext_return"] for x in per_seed[mode]])
        sm = np.mean([x["heldout_state_mse"] for x in per_seed[mode]])
        rm = np.mean([x["heldout_rew_mse"] for x in per_seed[mode]])
        print(f"[{mode:16s}] Final15 ExtRet={er:6.2f} | StateMSE={sm:.4f} | RewMSE={rm:.4f}")

    def analyze(key: str):
        arr = {m: np.array([x[key] for x in per_seed[m]]) for m in modes}
        pairs = {f"{m}_vs_S0": arr[m] - arr["S0_NoShare"] for m in modes[1:]}
        p_raw = {k: round(exact_paired_sign_flip_p(v), 5) for k, v in pairs.items()}
        return {
            "means": {m: round(float(arr[m].mean()), 5) for m in modes},
            "deltas": {k: round(float(v.mean()), 5) for k, v in pairs.items()},
            "p_raw": p_raw,
            "p_holm": holm_bonferroni(p_raw),
        }

    stats = {k: analyze(k) for k in ("final15_ext_return", "heldout_state_mse", "heldout_rew_mse")}
    elapsed = round(time.perf_counter() - t0, 1)
    out = {
        "design": "Study 5: Bidirectional Social Memory Sharing (S0/S1/S2/S3) with Pure World-Model MPC, 10 seeds x 40 days",
        "elapsed_s": elapsed,
        "stats": stats,
    }
    out_path = RES_DIR / "study5_social_learning.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("\n=== Study 5: Social Learning Contrasts vs S0_NoShare (Holm-corrected, 10 seeds) ===")
    for k, st in stats.items():
        print(f"  {k:20s}: deltas={st['deltas']} | p_holm={st['p_holm']}")

    # Plot learning curves
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    colors = {"S0_NoShare": "#64748b", "S1_RandomShare": "#2563eb", "S2_SurpriseShare": "#16a34a", "S3_SuccessShare": "#dc2626"}
    days = np.arange(1, 41)
    for m in modes:
        mat = np.array([x["curve_ext"] for x in per_seed[m]])
        sm = np.convolve(mat.mean(axis=0), np.ones(4) / 4, mode="valid")
        ax.plot(days[3:], sm, label=m, color=colors[m], lw=2.0)
    ax.set_title("Project TAMASHII — Study 5: Bidirectional Social Memory Sharing + Pure MPC (10 seeds)")
    ax.set_xlabel("Day"); ax.set_ylabel("Mean External Return (2 Agents)")
    ax.grid(alpha=0.25); ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "study5_social_learning.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved JSON -> {out_path} ({elapsed}s)")
    print(f"Saved plot -> {FIG_DIR / 'study5_social_learning.png'}")


if __name__ == "__main__":
    main()
