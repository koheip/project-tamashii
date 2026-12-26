"""
Project TAMASHII — Phase 6 (Study 4b): Does World-Model Lookahead Planning (MPC)
Turn a More Accurate World Model into Higher External Return?

Compares across 10 seeds x 60 days x 40 steps:
  - M0_ModelFree_C3 : Curiosity + Sleep Replay with strict on-policy REINFORCE (no MPC)
  - M1_MPC_C3       : Same Curiosity + Sleep Replay WM, using H=4 horizon batched MPC
                      lookahead inside the learned World Model at decision time!
Exact paired sign-flip permutation test (1,024 permutations) on Final-20 External Return,
Food Eaten, and Held-out WM MSE.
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

from tamashii_world import TamashiiWorld, DIRS
from study4_sleep_curiosity import (
    Study4WorldModel,
    Study4Policy,
    valid_action_mask,
    build_heldout_testset,
    exact_paired_sign_flip_p,
)

ROOT = Path(__file__).resolve().parent
RES_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"


@torch.no_grad()
def mpc_select_action(
    wm: Study4WorldModel,
    s_np: np.ndarray,
    mask_np: np.ndarray,
    rng: np.random.Generator,
    horizon: int = 4,
    n_rollouts: int = 12,
    gamma: float = 0.95,
) -> int:
    """Batched random-shooting MPC inside the learned World Model."""
    valid_actions = [a for a in range(4) if mask_np[a] == 0.0]
    n_va = len(valid_actions)
    B = n_va * n_rollouts
    s_cur = torch.tensor(s_np, dtype=torch.float32).unsqueeze(0).repeat(B, 1)
    first_a = np.repeat(valid_actions, n_rollouts)
    total_r = torch.zeros(B, dtype=torch.float32)

    for h in range(horizon):
        if h == 0:
            a_idx = torch.tensor(first_a, dtype=torch.long)
        else:
            a_idx = torch.tensor(rng.integers(0, 4, size=B), dtype=torch.long)
        a_oh = F.one_hot(a_idx, num_classes=4).float()
        s_nxt, r_hat = wm(s_cur, a_oh)
        total_r += (gamma ** h) * r_hat
        s_cur = s_nxt.clamp(-0.2, 1.2)

    # Average predicted return per valid first action
    scores = total_r.view(n_va, n_rollouts).mean(dim=1).numpy()
    # Epsilon-greedy (10% exploration) + argmax MPC
    if rng.random() < 0.10:
        return int(rng.choice(valid_actions))
    return int(valid_actions[int(np.argmax(scores))])


def run_agent(seed: int, use_mpc: bool, heldout, n_days: int = 60, steps_per_day: int = 40) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    wm = Study4WorldModel()
    pol = Study4Policy()
    wm_opt = torch.optim.AdamW(wm.parameters(), lr=3e-3)
    pol_opt = torch.optim.AdamW(pol.parameters(), lr=3e-3)

    replay_buf = []
    S_ho, A_ho, SN_ho, _ = heldout
    hist_ext, hist_food, hist_cov, hist_ho = [], [], [], []

    for day in range(1, n_days + 1):
        env = TamashiiWorld()
        visited = np.zeros((env.size, env.size), dtype=np.bool_)
        ep_s, ep_m, ep_a, ep_r = [], [], [], []
        day_ext, day_food = 0.0, 0

        for _ in range(steps_per_day):
            visited[env.y, env.x] = True
            s = env.state_vec()
            mask = valid_action_mask(env)
            s_t = torch.tensor(s, dtype=torch.float32).unsqueeze(0)
            m_t = torch.tensor(mask, dtype=torch.float32).unsqueeze(0)

            if use_mpc and day >= 5:
                a = mpc_select_action(wm, s, mask, rng, horizon=4, n_rollouts=12)
            else:
                with torch.no_grad():
                    dist = torch.distributions.Categorical(logits=pol(s_t) + m_t)
                    a = int(dist.sample().item())

            ext_r, tag, _ = env.step(a)
            sn = env.state_vec()
            if tag == "eat_food":
                day_food += 1

            with torch.no_grad():
                a_oh = F.one_hot(torch.tensor([a]), num_classes=4).float()
                pred_sn, _ = wm(s_t, a_oh)
                surp = float(F.mse_loss(pred_sn.squeeze(0), torch.tensor(sn, dtype=torch.float32)).item())

            total_r = ext_r + 2.5 * surp
            day_ext += ext_r
            replay_buf.append((s, a, sn, ext_r))
            if len(replay_buf) > 800:
                replay_buf.pop(0)
            ep_s.append(s); ep_m.append(mask); ep_a.append(a); ep_r.append(total_r)

        # Sleep Consolidation: Multi-day WM replay (K=12 steps)
        wm.train()
        for _ in range(12):
            idxs = rng.integers(0, len(replay_buf), size=min(64, len(replay_buf)))
            b_s = torch.tensor(np.array([replay_buf[i][0] for i in idxs]), dtype=torch.float32)
            b_a = F.one_hot(torch.tensor([replay_buf[i][1] for i in idxs], dtype=torch.long), num_classes=4).float()
            b_sn = torch.tensor(np.array([replay_buf[i][2] for i in idxs]), dtype=torch.float32)
            b_r = torch.tensor(np.array([replay_buf[i][3] for i in idxs]), dtype=torch.float32)
            p_sn, p_r = wm(b_s, b_a)
            loss = F.mse_loss(p_sn, b_sn) + 0.5 * F.mse_loss(p_r, b_r)
            wm_opt.zero_grad(); loss.backward(); wm_opt.step()
        wm.eval()

        # Model-Free REINFORCE update (only used when not MPC or during warmup)
        if not use_mpc or day < 5:
            pol.train()
            S_ep = torch.tensor(np.array(ep_s), dtype=torch.float32)
            M_ep = torch.tensor(np.array(ep_m), dtype=torch.float32)
            A_ep = torch.tensor(ep_a, dtype=torch.long)
            R_ep = np.array(ep_r, dtype=np.float32)
            G, ret = 0.0, np.zeros_like(R_ep)
            for i in reversed(range(len(R_ep))):
                G = R_ep[i] + 0.95 * G
                ret[i] = G
            ret = (ret - ret.mean()) / (ret.std() + 1e-6)
            dist = torch.distributions.Categorical(logits=pol(S_ep) + M_ep)
            pol_loss = -(dist.log_prob(A_ep) * torch.tensor(ret, dtype=torch.float32)).mean() - 0.01 * dist.entropy().mean()
            pol_opt.zero_grad(); pol_loss.backward(); pol_opt.step()
            pol.eval()

        with torch.no_grad():
            p_ho, _ = wm(S_ho, A_ho)
            ho_mse = float(F.mse_loss(p_ho, SN_ho).item())

        hist_ext.append(day_ext)
        hist_food.append(day_food)
        hist_cov.append(float(visited.sum()) / (env.size * env.size))
        hist_ho.append(ho_mse)

    return {
        "final20_ext_return": float(np.mean(hist_ext[-20:])),
        "final20_food": float(np.mean(hist_food[-20:])),
        "final20_coverage": float(np.mean(hist_cov[-20:])),
        "final20_heldout_wm_mse": float(np.mean(hist_ho[-20:])),
        "curve_ext": hist_ext,
        "curve_food": hist_food,
    }


def main():
    t0 = time.perf_counter()
    heldout = build_heldout_testset(500, seed=9999)
    seeds = list(range(10))

    mf_res = [run_agent(sd, False, heldout) for sd in seeds]
    mpc_res = [run_agent(sd, True, heldout) for sd in seeds]

    def cmp(key):
        a = np.array([x[key] for x in mf_res])
        b = np.array([x[key] for x in mpc_res])
        return {
            "model_free_mean": round(float(a.mean()), 4),
            "mpc_mean": round(float(b.mean()), 4),
            "delta": round(float((b - a).mean()), 4),
            "p_sign_flip": round(exact_paired_sign_flip_p(b - a), 5),
        }

    summary = {
        "design": "Phase 6 (Study 4b): Model-Free C3 vs World-Model MPC Lookahead (H=4, K=12), 10 seeds x 60 days",
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "ext_return": cmp("final20_ext_return"),
        "food": cmp("final20_food"),
        "coverage": cmp("final20_coverage"),
        "heldout_wm_mse": cmp("final20_heldout_wm_mse"),
    }
    out_path = RES_DIR / "study4b_wm_mpc.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=== Phase 6 (Study 4b): Model-Free vs World-Model MPC (10 seeds) ===")
    for k in ("ext_return", "food", "coverage", "heldout_wm_mse"):
        s = summary[k]
        print(f"  {k:15s}: ModelFree={s['model_free_mean']:7.4f} -> MPC={s['mpc_mean']:7.4f} (delta={s['delta']:+.4f}, p={s['p_sign_flip']:.5f})")

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    days = np.arange(1, 61)
    for ax, key, title in [
        (axes[0], "curve_ext", "External Return (10-seed mean)"),
        (axes[1], "curve_food", "Food Eaten / Day (10-seed mean)"),
    ]:
        for label, res, col in [("M0 Model-Free (C3)", mf_res, "#64748b"), ("M1 World-Model MPC (H=4)", mpc_res, "#dc2626")]:
            m = np.array([x[key] for x in res]).mean(axis=0)
            sm = np.convolve(m, np.ones(5) / 5, mode="valid")
            ax.plot(days[4:], sm, label=label, color=col, lw=2.0)
        ax.set_title(title); ax.set_xlabel("Day"); ax.grid(alpha=0.25); ax.legend()
    fig.suptitle("Project TAMASHII — Phase 6: World-Model MPC Lookahead Planning (10 seeds)", fontsize=11.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "study4b_wm_mpc.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved JSON -> {out_path} ({summary['elapsed_s']}s)")


if __name__ == "__main__":
    main()
