"""
Project TAMASHII — Study 4c: Can Curiosity Prevent Exploration Collapse in World-Model Planning?
Controlled 10-seed x 70-day experiment in a Non-Stationary Survival World:
  - Days 1..40  (Phase A): Initial food layout
  - Days 41..70 (Phase B): Food locations SHIFT to new coordinates!
  - Local observation (12 dims): base 8 dims + 4-direction local food/wood scent (radius <= 2)
  - 3-member Ensemble World Model predicting (s_next, r_hat):
      * Epistemic uncertainty U(s, a) = mean across-member variance of predictions
      * MPC objective: J = sum_{t=0}^{H-1} gamma^t * (r_hat_t + beta * U(s_t, a_t))
  - Strictly matched across ALL 4 conditions (same E=3 ensemble, K=10 WM steps/day,
    replay=800, eps=0.10):
      * M1_H1          : 1-step lookahead (H=1, beta=0.0)
      * M2_MPC_H4      : 4-step MPC without curiosity (H=4, beta=0.0)
      * M3_MPC_WeakCur : 4-step MPC + weak epistemic curiosity (H=4, beta=1.5)
      * M4_MPC_MidCur  : 4-step MPC + medium epistemic curiosity (H=4, beta=4.0)
  - Exact paired sign-flip permutation tests (1,024) + Holm-Bonferroni correction.
"""
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from tamashii_world import TamashiiWorld, EMPTY, RIVER, WOOD, FOOD, BRIDGE, DIRS
from study4_sleep_curiosity import exact_paired_sign_flip_p, holm_bonferroni

ROOT = Path(__file__).resolve().parent
RES_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"
RES_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

PHASE_A_FOOD = [(1, 1), (8, 3), (9, 6), (10, 9), (8, 10)]
PHASE_B_FOOD = [(1, 10), (4, 1), (10, 1), (11, 7), (7, 11)]


class NonStationaryWorld(TamashiiWorld):
    def reset_with_phase(self, shifted: bool = False):
        self.grid = np.zeros((self.size, self.size), dtype=np.int32)
        self.grid[:, 6] = RIVER
        for (wx, wy) in [(3, 2), (4, 8), (2, 5)]:
            self.grid[wy, wx] = WOOD
        foods = PHASE_B_FOOD if shifted else PHASE_A_FOOD
        for (fx, fy) in foods:
            self.grid[fy, fx] = FOOD
        self.x, self.y = 2, 6
        self.energy = 80.0
        self.has_wood = False

    def obs_vec(self) -> np.ndarray:
        base = self.state_vec()  # 8 dims
        # 4-direction local food scent within Manhattan radius 2
        scent = np.zeros(4, dtype=np.float32)
        for a, (dx, dy) in enumerate(DIRS[:4]):
            for dist in (1, 2):
                nx, ny = self.x + dx * dist, self.y + dy * dist
                if 0 <= nx < self.size and 0 <= ny < self.size and self.grid[ny, nx] == FOOD:
                    scent[a] = 1.0 / dist
                    break
        return np.concatenate([base, scent], axis=0)


class EnsembleWorldModel(nn.Module):
    """E=3 independent MLP world models for epistemic uncertainty estimation."""
    def __init__(self, s_dim: int = 12, n_actions: int = 4, n_ens: int = 3):
        super().__init__()
        self.n_ens = n_ens
        self.models = nn.ModuleList([
            nn.Sequential(
                nn.Linear(s_dim + n_actions, 64),
                nn.GELU(),
                nn.Linear(64, 64),
                nn.GELU(),
                nn.Linear(64, s_dim + 1),
            )
            for _ in range(n_ens)
        ])

    def forward_all(self, s: torch.Tensor, a_oh: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([s, a_oh], dim=-1)
        outs = torch.stack([m(x) for m in self.models], dim=0)  # [E, B, s_dim+1]
        return outs[..., :-1], outs[..., -1]


def valid_mask(env: NonStationaryWorld) -> np.ndarray:
    m = np.zeros(4, dtype=np.float32)
    for a in range(4):
        nx, ny = env.x + DIRS[a][0], env.y + DIRS[a][1]
        if not (0 <= nx < env.size and 0 <= ny < env.size):
            m[a] = -1e9
    return m


def build_heldout(shifted: bool, n_samples: int = 400, seed: int = 7777):
    rng = np.random.default_rng(seed)
    env = NonStationaryWorld()
    S, A, SN, R = [], [], [], []
    while len(S) < n_samples:
        env.reset_with_phase(shifted=shifted)
        for _ in range(40):
            s = env.obs_vec()
            mask = valid_mask(env)
            valid = [a for a in range(4) if mask[a] == 0.0]
            a = int(rng.choice(valid))
            r, _, _ = env.step(a)
            S.append(s); A.append(a); SN.append(env.obs_vec()); R.append(r)
            if len(S) >= n_samples:
                break
    return (
        torch.tensor(np.array(S), dtype=torch.float32),
        F.one_hot(torch.tensor(A, dtype=torch.long), num_classes=4).float(),
        torch.tensor(np.array(SN), dtype=torch.float32),
        torch.tensor(np.array(R), dtype=torch.float32),
    )


@torch.no_grad()
def mpc_curiosity_action(
    ens: EnsembleWorldModel,
    s_np: np.ndarray,
    mask_np: np.ndarray,
    rng: np.random.Generator,
    horizon: int,
    beta: float,
    n_rollouts: int = 10,
    gamma: float = 0.95,
) -> int:
    valid_actions = [a for a in range(4) if mask_np[a] == 0.0]
    if rng.random() < 0.10:
        return int(rng.choice(valid_actions))
    n_va = len(valid_actions)
    B = n_va * n_rollouts
    s_cur = torch.tensor(s_np, dtype=torch.float32).unsqueeze(0).repeat(B, 1)
    first_a = np.repeat(valid_actions, n_rollouts)
    total_score = torch.zeros(B, dtype=torch.float32)

    for h in range(horizon):
        if h == 0:
            a_idx = torch.tensor(first_a, dtype=torch.long)
        else:
            a_idx = torch.tensor(rng.integers(0, 4, size=B), dtype=torch.long)
        a_oh = F.one_hot(a_idx, num_classes=4).float()
        sn_all, r_all = ens.forward_all(s_cur, a_oh)  # [E, B, 12], [E, B]
        r_mean = r_all.mean(dim=0)
        # Epistemic uncertainty: mean std across ensemble on next_state + reward
        u_epistemic = sn_all.std(dim=0).mean(dim=-1) + r_all.std(dim=0)
        total_score += (gamma ** h) * (r_mean + beta * u_epistemic)
        s_cur = sn_all.mean(dim=0).clamp(-0.2, 1.2)

    scores = total_score.view(n_va, n_rollouts).mean(dim=1).numpy()
    return int(valid_actions[int(np.argmax(scores))])


def run_condition(seed: int, horizon: int, beta: float, heldout_b, n_days: int = 70, steps_per_day: int = 40) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    ens = EnsembleWorldModel(s_dim=12, n_actions=4, n_ens=3)
    opt = torch.optim.AdamW(ens.parameters(), lr=3e-3)
    replay_buf = []

    hist_ext, hist_cov = [], []
    S_ho, A_ho, SN_ho, R_ho = heldout_b

    for day in range(1, n_days + 1):
        shifted = day >= 41
        env = NonStationaryWorld()
        env.reset_with_phase(shifted=shifted)
        visited = np.zeros((env.size, env.size), dtype=np.bool_)
        day_ext = 0.0

        for _ in range(steps_per_day):
            visited[env.y, env.x] = True
            s = env.obs_vec()
            mask = valid_mask(env)
            if day <= 3:
                valid = [a for a in range(4) if mask[a] == 0.0]
                a = int(rng.choice(valid))
            else:
                a = mpc_curiosity_action(ens, s, mask, rng, horizon=horizon, beta=beta, n_rollouts=10)
            ext_r, _, _ = env.step(a)
            sn = env.obs_vec()
            day_ext += ext_r
            replay_buf.append((s, a, sn, ext_r))
            if len(replay_buf) > 800:
                replay_buf.pop(0)

        # Matched Sleep Consolidation: K=10 mini-batch updates with per-member bootstrap
        ens.train()
        n_buf = len(replay_buf)
        for _ in range(10):
            loss_total = 0.0
            for m in ens.models:
                idxs = rng.integers(0, n_buf, size=min(64, n_buf))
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

    # Evaluate final Phase B Held-out state & reward MSE
    with torch.no_grad():
        sn_all, r_all = ens.forward_all(S_ho, A_ho)
        ho_state_mse = float(F.mse_loss(sn_all.mean(dim=0), SN_ho).item())
        ho_rew_mse = float(F.mse_loss(r_all.mean(dim=0), R_ho).item())

    return {
        "phaseA_ext": float(np.mean(hist_ext[20:40])),
        "phaseB_recov10_ext": float(np.mean(hist_ext[40:50])),
        "phaseB_steady_ext": float(np.mean(hist_ext[50:70])),
        "overall_cov": float(np.mean(hist_cov)),
        "phaseB_ho_state_mse": ho_state_mse,
        "phaseB_ho_rew_mse": ho_rew_mse,
        "curve_ext": hist_ext,
        "curve_cov": hist_cov,
    }


def main():
    t0 = time.perf_counter()
    heldout_b = build_heldout(shifted=True, n_samples=400, seed=7777)
    seeds = list(range(10))
    conds = {
        "M1_H1": (1, 0.0),
        "M2_MPC_H4": (4, 0.0),
        "M3_MPC_WeakCur": (4, 1.5),
        "M4_MPC_MidCur": (4, 4.0),
    }

    per_seed = {c: [] for c in conds}
    for name, (H, beta) in conds.items():
        for sd in seeds:
            per_seed[name].append(run_condition(sd, H, beta, heldout_b))
        pa = np.mean([x["phaseA_ext"] for x in per_seed[name]])
        pr = np.mean([x["phaseB_recov10_ext"] for x in per_seed[name]])
        ps = np.mean([x["phaseB_steady_ext"] for x in per_seed[name]])
        cv = np.mean([x["overall_cov"] for x in per_seed[name]]) * 100
        sm = np.mean([x["phaseB_ho_state_mse"] for x in per_seed[name]])
        rm = np.mean([x["phaseB_ho_rew_mse"] for x in per_seed[name]])
        print(f"[{name:15s}] PhA={pa:5.2f} | ShiftRecov10={pr:5.2f} | PhB={ps:5.2f} | Cov={cv:5.2f}% | StMSE={sm:.4f} | RewMSE={rm:.4f}")

    # Holm-corrected pairwise contrasts vs M2_MPC_H4
    def contrast_stats(key: str):
        arr = {c: np.array([x[key] for x in per_seed[c]]) for c in conds}
        pairs = {
            "M2_vs_M1": arr["M2_MPC_H4"] - arr["M1_H1"],
            "M3_vs_M2": arr["M3_MPC_WeakCur"] - arr["M2_MPC_H4"],
            "M4_vs_M2": arr["M4_MPC_MidCur"] - arr["M2_MPC_H4"],
        }
        p_raw = {k: round(exact_paired_sign_flip_p(v), 5) for k, v in pairs.items()}
        return {
            "means": {c: round(float(arr[c].mean()), 5) for c in conds},
            "deltas": {k: round(float(v.mean()), 5) for k, v in pairs.items()},
            "p_raw": p_raw,
            "p_holm": holm_bonferroni(p_raw),
        }

    metrics = ["phaseA_ext", "phaseB_recov10_ext", "phaseB_steady_ext", "overall_cov", "phaseB_ho_state_mse", "phaseB_ho_rew_mse"]
    stats = {m: contrast_stats(m) for m in metrics}
    elapsed = round(time.perf_counter() - t0, 1)

    out = {
        "design": "Study 4c: Ensemble Curiosity-MPC (E=3, H=1 vs H=4, beta=0/1.5/4.0) in Non-Stationary World (Shift at Day 41), 10 seeds x 70 days",
        "elapsed_s": elapsed,
        "stats": stats,
    }
    out_path = RES_DIR / "study4c_curiosity_mpc.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("\n=== Study 4c: Key Contrasts (Holm-corrected across 3 contrasts, 10 seeds) ===")
    for m in ("phaseB_recov10_ext", "phaseB_steady_ext", "overall_cov", "phaseB_ho_state_mse", "phaseB_ho_rew_mse"):
        print(f"  {m:20s}: deltas={stats[m]['deltas']} | p_holm={stats[m]['p_holm']}")

    # Plot 2-panel curves with vertical line at Day 41 (World Shift!)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    colors = {"M1_H1": "#64748b", "M2_MPC_H4": "#2563eb", "M3_MPC_WeakCur": "#16a34a", "M4_MPC_MidCur": "#dc2626"}
    days = np.arange(1, 71)
    for ax, key, title, scale in [
        (axes[0], "curve_ext", "External Return (World Shift at Day 41)", 1.0),
        (axes[1], "curve_cov", "Exploration Coverage (%) (World Shift at Day 41)", 100.0),
    ]:
        for name in conds:
            mat = np.array([x[key] for x in per_seed[name]]) * scale
            sm = np.convolve(mat.mean(axis=0), np.ones(5) / 5, mode="valid")
            ax.plot(days[4:], sm, label=name, color=colors[name], lw=1.9)
        ax.axvline(41, color="black", ls="--", lw=1.2, label="Food Shift (Day 41)")
        ax.set_title(title, fontsize=10.5); ax.set_xlabel("Day"); ax.grid(alpha=0.25); ax.legend(fontsize=8)
    fig.suptitle("Project TAMASHII — Study 4c: Curiosity-Guided Ensemble MPC in Non-Stationary World (10 seeds)", fontsize=11.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "study4c_curiosity_mpc.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved JSON -> {out_path} ({elapsed}s)")
    print(f"Saved plot -> {FIG_DIR / 'study4c_curiosity_mpc.png'}")


if __name__ == "__main__":
    main()
