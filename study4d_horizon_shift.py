"""
Project TAMASHII — Study 4d: When Does Planning Hurt Adaptation?
20 Fresh Seeds (100..119) x 60 Days (Matched-Difficulty Food Shift at Day 31):
  - Phase A (Days 1..30):  1 West food + 4 East foods
  - Phase B (Days 31..60): 1 West food + 4 East foods (MATCHED difficulty, new coordinates!)
  - Strictly separated RNG streams: rng_act (exploration), rng_mpc (rollouts), rng_rep (replay)
  - Stratified Event Held-out Evaluation (Phase B):
      * Balanced per-event transitions (move, river_blocked, pickup_wood, build_bridge, eat_food)
      * Reports per-event State/Reward MSE and Macro-averaged State/Reward MSE
  - 6 Conditions (all matched E=3 ensemble, K=8 WM steps/day, replay=800, eps=0.10):
      H1_b0, H2_b0, H4_b0, H8_b0, H4_cur (beta=1.5), H8_cur (beta=1.5)
  - 3 Pre-registered Primary Hypotheses (paired sign-flip 10,000 perms + Holm correction):
      P1: H1_b0 vs H8_b0 on Shift Recovery (Days 31..40 ExtRet)
      P2: H4_cur vs H4_b0 on Stratified Macro State MSE (Phase B)
      P3: H4_cur vs H4_b0 on Post-Shift Steady Return (Days 41..60 ExtRet)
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

from tamashii_world import EMPTY, RIVER, WOOD, FOOD, BRIDGE, DIRS
from study4_sleep_curiosity import holm_bonferroni
from study4c_curiosity_mpc import NonStationaryWorld, EnsembleWorldModel, valid_mask

ROOT = Path(__file__).resolve().parent
RES_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"
RES_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

PHASE_A_MATCHED = [(1, 1), (8, 3), (9, 6), (10, 9), (8, 10)]       # 1 West, 4 East
PHASE_B_MATCHED = [(1, 10), (10, 1), (11, 5), (8, 8), (10, 11)]    # 1 West, 4 East


class MatchedShiftWorld(NonStationaryWorld):
    def reset_matched(self, shifted: bool = False):
        self.grid = np.zeros((self.size, self.size), dtype=np.int32)
        self.grid[:, 6] = RIVER
        for (wx, wy) in [(3, 2), (4, 8), (2, 5)]:
            self.grid[wy, wx] = WOOD
        for (fx, fy) in (PHASE_B_MATCHED if shifted else PHASE_A_MATCHED):
            self.grid[fy, fx] = FOOD
        self.x, self.y = 2, 6
        self.energy = 80.0
        self.has_wood = False


def build_stratified_heldout(per_event: int = 80, seed: int = 2027) -> dict:
    """Collects stratified Phase B transitions across all 5 event types."""
    rng = np.random.default_rng(seed)
    buckets = {k: [] for k in ("move", "river_blocked", "pickup_wood", "build_bridge", "eat_food")}
    env = MatchedShiftWorld()
    while any(len(v) < per_event for v in buckets.values()):
        env.reset_matched(shifted=True)
        # Occasionally start on east bank or with wood to populate rare events
        if rng.random() < 0.45:
            env.has_wood = True
        if rng.random() < 0.45:
            env.x = int(rng.integers(7, 12))
            env.y = int(rng.integers(0, 12))
        for _ in range(40):
            s = env.obs_vec()
            mask = valid_mask(env)
            valid = [a for a in range(4) if mask[a] == 0.0]
            a = int(rng.choice(valid))
            r, tag, _ = env.step(a)
            sn = env.obs_vec()
            ev_key = tag if tag in buckets else "move"
            if len(buckets[ev_key]) < per_event:
                buckets[ev_key].append((s, a, sn, r))
    out = {}
    for k, items in buckets.items():
        out[k] = (
            torch.tensor(np.array([x[0] for x in items]), dtype=torch.float32),
            F.one_hot(torch.tensor([x[1] for x in items], dtype=torch.long), num_classes=4).float(),
            torch.tensor(np.array([x[2] for x in items]), dtype=torch.float32),
            torch.tensor(np.array([x[3] for x in items]), dtype=torch.float32),
        )
    return out


def mc_paired_sign_flip_p(diffs: np.ndarray, n_perm: int = 10000, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    obs = abs(float(np.mean(diffs)))
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(diffs)))
    means = np.abs(np.mean(signs * diffs[None, :], axis=1))
    return float((np.sum(means >= obs - 1e-12) + 1) / (n_perm + 1))


@torch.no_grad()
def mpc_action_sep(
    ens: EnsembleWorldModel,
    s_np: np.ndarray,
    mask_np: np.ndarray,
    rng_act: np.random.Generator,
    rng_mpc: np.random.Generator,
    horizon: int,
    beta: float,
    n_rollouts: int = 8,
) -> int:
    valid_actions = [a for a in range(4) if mask_np[a] == 0.0]
    if rng_act.random() < 0.10:
        return int(rng_act.choice(valid_actions))
    n_va = len(valid_actions)
    B = n_va * n_rollouts
    s_cur = torch.tensor(s_np, dtype=torch.float32).unsqueeze(0).repeat(B, 1)
    first_a = np.repeat(valid_actions, n_rollouts)
    total_score = torch.zeros(B, dtype=torch.float32)
    for h in range(horizon):
        a_idx = torch.tensor(first_a if h == 0 else rng_mpc.integers(0, 4, size=B), dtype=torch.long)
        a_oh = F.one_hot(a_idx, num_classes=4).float()
        sn_all, r_all = ens.forward_all(s_cur, a_oh)
        r_mean = r_all.mean(dim=0)
        u_epi = sn_all.std(dim=0).mean(dim=-1) + r_all.std(dim=0)
        total_score += (0.95 ** h) * (r_mean + beta * u_epi)
        s_cur = sn_all.mean(dim=0).clamp(-0.2, 1.2)
    scores = total_score.view(n_va, n_rollouts).mean(dim=1).numpy()
    return int(valid_actions[int(np.argmax(scores))])


def run_one(seed: int, horizon: int, beta: float, strat_ho: dict, n_days: int = 60, steps_per_day: int = 40) -> dict:
    torch.manual_seed(seed)
    rng_act = np.random.default_rng(seed * 10 + 1)
    rng_mpc = np.random.default_rng(seed * 10 + 2)
    rng_rep = np.random.default_rng(seed * 10 + 3)

    ens = EnsembleWorldModel(s_dim=12, n_actions=4, n_ens=3)
    opt = torch.optim.AdamW(ens.parameters(), lr=3e-3)
    replay_buf = []
    hist_ext, hist_cov = [], []

    for day in range(1, n_days + 1):
        env = MatchedShiftWorld()
        env.reset_matched(shifted=(day >= 31))
        visited = np.zeros((env.size, env.size), dtype=np.bool_)
        day_ext = 0.0
        for _ in range(steps_per_day):
            visited[env.y, env.x] = True
            s = env.obs_vec()
            mask = valid_mask(env)
            if day <= 3:
                valid = [a for a in range(4) if mask[a] == 0.0]
                a = int(rng_act.choice(valid))
            else:
                a = mpc_action_sep(ens, s, mask, rng_act, rng_mpc, horizon=horizon, beta=beta, n_rollouts=8)
            ext_r, _, _ = env.step(a)
            sn = env.obs_vec()
            day_ext += ext_r
            replay_buf.append((s, a, sn, ext_r))
            if len(replay_buf) > 800:
                replay_buf.pop(0)

        ens.train()
        n_buf = len(replay_buf)
        for _ in range(8):
            loss_total = 0.0
            for m in ens.models:
                idxs = rng_rep.integers(0, n_buf, size=min(64, n_buf))
                b_s = torch.tensor(np.array([replay_buf[i][0] for i in idxs]), dtype=torch.float32)
                b_a = F.one_hot(torch.tensor([replay_buf[i][1] for i in idxs], dtype=torch.long), num_classes=4).float()
                b_sn = torch.tensor(np.array([replay_buf[i][2] for i in idxs]), dtype=torch.float32)
                b_r = torch.tensor(np.array([replay_buf[i][3] for i in idxs]), dtype=torch.float32)
                out = m(torch.cat([b_s, b_a], dim=-1))
                loss_total = loss_total + F.mse_loss(out[..., :-1], b_sn) + 0.5 * F.mse_loss(out[..., -1], b_r)
            opt.zero_grad(); loss_total.backward(); opt.step()
        ens.eval()

        hist_ext.append(day_ext)
        hist_cov.append(float(visited.sum()) / (env.size * env.size))

    # Stratified Event Evaluation on Phase B
    ev_st, ev_rw = {}, {}
    with torch.no_grad():
        for k, (S_h, A_h, SN_h, R_h) in strat_ho.items():
            sn_all, r_all = ens.forward_all(S_h, A_h)
            ev_st[k] = float(F.mse_loss(sn_all.mean(dim=0), SN_h).item())
            ev_rw[k] = float(F.mse_loss(r_all.mean(dim=0), R_h).item())

    return {
        "phaseA_ext": float(np.mean(hist_ext[15:30])),
        "recov10_ext": float(np.mean(hist_ext[30:40])),
        "phaseB_ext": float(np.mean(hist_ext[40:60])),
        "overall_cov": float(np.mean(hist_cov)),
        "macro_state_mse": float(np.mean(list(ev_st.values()))),
        "macro_rew_mse": float(np.mean(list(ev_rw.values()))),
        "per_event_state_mse": ev_st,
        "per_event_rew_mse": ev_rw,
        "curve_ext": hist_ext,
    }


def main():
    t0 = time.perf_counter()
    strat_ho = build_stratified_heldout(per_event=80, seed=2027)
    seeds = list(range(100, 120))  # 20 fresh unseen seeds!
    conds = {
        "H1_b0": (1, 0.0),
        "H2_b0": (2, 0.0),
        "H4_b0": (4, 0.0),
        "H8_b0": (8, 0.0),
        "H4_cur": (4, 1.5),
        "H8_cur": (8, 1.5),
    }

    per_seed = {c: [] for c in conds}
    for name, (H, beta) in conds.items():
        for sd in seeds:
            per_seed[name].append(run_one(sd, H, beta, strat_ho))
        pa = np.mean([x["phaseA_ext"] for x in per_seed[name]])
        rc = np.mean([x["recov10_ext"] for x in per_seed[name]])
        pb = np.mean([x["phaseB_ext"] for x in per_seed[name]])
        cv = np.mean([x["overall_cov"] for x in per_seed[name]]) * 100
        ms = np.mean([x["macro_state_mse"] for x in per_seed[name]])
        mr = np.mean([x["macro_rew_mse"] for x in per_seed[name]])
        print(f"[{name:7s}] PhA={pa:5.2f} | Recov10={rc:5.2f} | PhB={pb:5.2f} | Cov={cv:5.2f}% | MacroStMSE={ms:.4f} | MacroRewMSE={mr:.2f}")

    # 3 Pre-registered Primary Hypotheses (Holm-corrected across 3 tests)
    def get_arr(c, k): return np.array([x[k] for x in per_seed[c]], dtype=np.float64)
    p1_diff = get_arr("H1_b0", "recov10_ext") - get_arr("H8_b0", "recov10_ext")
    p2_diff = get_arr("H4_cur", "macro_state_mse") - get_arr("H4_b0", "macro_state_mse")
    p3_diff = get_arr("H4_cur", "phaseB_ext") - get_arr("H4_b0", "phaseB_ext")

    p_raw = {
        "P1_H1_vs_H8_recov10": round(mc_paired_sign_flip_p(p1_diff, seed=1), 5),
        "P2_H4cur_vs_H4b0_macro_st_mse": round(mc_paired_sign_flip_p(p2_diff, seed=2), 5),
        "P3_H4cur_vs_H4b0_phaseB_ext": round(mc_paired_sign_flip_p(p3_diff, seed=3), 5),
    }
    p_holm = holm_bonferroni(p_raw)

    summary = {
        "design": "Study 4d: Horizon (H=1,2,4,8) x Curiosity (beta=0,1.5) in Matched-Difficulty Shift (Day 31), 20 fresh seeds (100..119), separated RNGs, stratified event eval",
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "means": {
            c: {
                k: round(float(get_arr(c, k).mean()), 5)
                for k in ("phaseA_ext", "recov10_ext", "phaseB_ext", "overall_cov", "macro_state_mse", "macro_rew_mse")
            }
            for c in conds
        },
        "primary_hypotheses": {
            "deltas": {
                "P1_H1_vs_H8_recov10": round(float(p1_diff.mean()), 5),
                "P2_H4cur_vs_H4b0_macro_st_mse": round(float(p2_diff.mean()), 5),
                "P3_H4cur_vs_H4b0_phaseB_ext": round(float(p3_diff.mean()), 5),
            },
            "p_raw": p_raw,
            "p_holm": p_holm,
        },
    }
    out_path = RES_DIR / "study4d_horizon_shift.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== Study 4d: 3 Pre-Registered Primary Hypotheses (20 fresh seeds, Holm-corrected) ===")
    for k in p_raw:
        print(f"  {k:32s}: delta={summary['primary_hypotheses']['deltas'][k]:+.5f} | p_raw={p_raw[k]:.5f} | p_holm={p_holm[k]:.5f}")

    # Plot 2-panel summary: Horizon Curve (Recov10 & Macro State MSE)
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
    hs = [1, 2, 4, 8]
    rec_b0 = [summary["means"][f"H{h}_b0"]["recov10_ext"] for h in hs]
    phb_b0 = [summary["means"][f"H{h}_b0"]["phaseB_ext"] for h in hs]
    axes[0].plot(hs, rec_b0, "o-", color="#2563eb", lw=2, label="Shift Recov10 (b=0)")
    axes[0].plot(hs, phb_b0, "s--", color="#16a34a", lw=2, label="Phase B Steady (b=0)")
    axes[0].scatter([4, 8], [summary["means"]["H4_cur"]["phaseB_ext"], summary["means"]["H8_cur"]["phaseB_ext"]],
                    color="#dc2626", s=80, zorder=5, label="Phase B Steady (Cur b=1.5)")
    axes[0].set_title("Post-Shift Return vs Planning Horizon (20 seeds)")
    axes[0].set_xlabel("Planning Horizon H"); axes[0].set_ylabel("External Return")
    axes[0].set_xticks(hs); axes[0].grid(alpha=0.25); axes[0].legend(fontsize=8)

    mst_b0 = [summary["means"][f"H{h}_b0"]["macro_state_mse"] for h in hs]
    axes[1].plot(hs, mst_b0, "o-", color="#2563eb", lw=2, label="No Curiosity (b=0)")
    axes[1].plot([4, 8], [summary["means"]["H4_cur"]["macro_state_mse"], summary["means"]["H8_cur"]["macro_state_mse"]],
                 "s-", color="#dc2626", lw=2, label="With Curiosity (b=1.5)")
    axes[1].set_title("Stratified Macro State MSE (Phase B, lower=better)")
    axes[1].set_xlabel("Planning Horizon H"); axes[1].set_ylabel("Macro State MSE")
    axes[1].set_xticks(hs); axes[1].grid(alpha=0.25); axes[1].legend(fontsize=8)

    fig.suptitle("Project TAMASHII — Study 4d: When Does Planning Hurt Adaptation? (20 Fresh Seeds)", fontsize=11.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "study4d_horizon_shift.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved JSON -> {out_path} ({summary['elapsed_s']}s)")


if __name__ == "__main__":
    main()
