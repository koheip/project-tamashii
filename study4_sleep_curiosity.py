"""
Project TAMASHII — Study 4: Does Artificial Sleep Help Curious Agents Learn?
2x2 Controlled Factorial Experiment (10 seeds x 100 days x 40 steps/day):
  - Factor A (Curiosity): Off vs. On (intrinsic reward = beta * WM prediction MSE; NO visit_counts / NO goal_bias)
  - Factor B (Sleep Replay): Off (today-only WM updates, matched K=10 steps)
                             vs. On (multi-day episodic replay buffer for WM, matched K=10 steps,
                                     + 1 on-policy imagined dream rollout in learned WM)
  - Strict on-policy REINFORCE: Categorical(logits=policy(s) + valid_action_mask).sample()
  - 4 simultaneous metrics:
      1. External Return (plus Food Eaten & Bridges Built)
      2. Exploration Coverage (unique tiles visited / 144)
      3. Online Avg Surprise (WM MSE on experienced transitions)
      4. Held-out WM MSE (on a fixed unseen 500-transition test set)
  - Exact paired sign-flip permutation tests (2^10 = 1,024) with Holm-Bonferroni correction.
"""
import itertools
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

from tamashii_world import TamashiiWorld, DIRS

ROOT = Path(__file__).resolve().parent
RES_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"
RES_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)


class Study4WorldModel(nn.Module):
    """Predicts (next_state [8], ext_reward [1]) from (state [8], one_hot(action) [4])."""
    def __init__(self, s_dim: int = 8, n_actions: int = 4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(s_dim + n_actions, 64),
            nn.GELU(),
            nn.Linear(64, 64),
            nn.GELU(),
            nn.Linear(64, s_dim + 1),
        )

    def forward(self, s: torch.Tensor, a_oh: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.net(torch.cat([s, a_oh], dim=-1))
        return out[..., :-1], out[..., -1]


class Study4Policy(nn.Module):
    """Strict on-policy categorical policy."""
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


def valid_action_mask(env: TamashiiWorld) -> np.ndarray:
    mask = np.zeros(4, dtype=np.float32)
    for a in range(4):
        dx, dy = DIRS[a]
        nx, ny = env.x + dx, env.y + dy
        if not (0 <= nx < env.size and 0 <= ny < env.size):
            mask[a] = -1e9
    return mask


def build_heldout_testset(n_samples: int = 500, seed: int = 9999) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fixed unseen transitions collected by a uniform random policy for Held-out WM MSE."""
    rng = np.random.default_rng(seed)
    env = TamashiiWorld()
    S, A, SN, R = [], [], [], []
    while len(S) < n_samples:
        env.reset_world()
        for _ in range(40):
            s = env.state_vec()
            mask = valid_action_mask(env)
            valid = [a for a in range(4) if mask[a] == 0.0]
            a = int(rng.choice(valid))
            r, _, _ = env.step(a)
            sn = env.state_vec()
            S.append(s); A.append(a); SN.append(sn); R.append(r)
            if len(S) >= n_samples:
                break
    return (
        torch.tensor(np.array(S), dtype=torch.float32),
        F.one_hot(torch.tensor(A, dtype=torch.long), num_classes=4).float(),
        torch.tensor(np.array(SN), dtype=torch.float32),
        torch.tensor(np.array(R), dtype=torch.float32),
    )


def exact_paired_sign_flip_p(diffs: np.ndarray) -> float:
    n = len(diffs)
    obs = abs(float(np.mean(diffs)))
    count = 0
    total = 1 << n
    for signs in itertools.product((-1.0, 1.0), repeat=n):
        val = abs(float(np.mean(diffs * np.array(signs))))
        if val >= obs - 1e-12:
            count += 1
    return count / total


def holm_bonferroni(p_vals: dict[str, float]) -> dict[str, float]:
    items = sorted(p_vals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj = {}
    running_max = 0.0
    for i, (k, p) in enumerate(items):
        val = min(1.0, p * (m - i))
        running_max = max(running_max, val)
        adj[k] = round(running_max, 5)
    return adj


def run_condition(
    seed: int,
    use_curiosity: bool,
    use_sleep: bool,
    heldout: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    n_days: int = 100,
    steps_per_day: int = 40,
    curiosity_beta: float = 2.5,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    wm = Study4WorldModel()
    pol = Study4Policy()
    wm_opt = torch.optim.AdamW(wm.parameters(), lr=3e-3)
    pol_opt = torch.optim.AdamW(pol.parameters(), lr=3e-3)

    replay_buf = []  # (s, a, s_next, ext_r)
    S_ho, A_ho, SN_ho, R_ho = heldout

    hist_ext_ret = []
    hist_cov = []
    hist_surp = []
    hist_ho_mse = []
    hist_food = []
    hist_bridges = []

    for day in range(1, n_days + 1):
        env = TamashiiWorld()
        visited = np.zeros((env.size, env.size), dtype=np.bool_)
        day_trans = []
        ep_s, ep_m, ep_a, ep_r = [], [], [], []
        day_ext = 0.0
        day_surp = 0.0
        day_food = 0
        day_bridges = 0

        for _ in range(steps_per_day):
            visited[env.y, env.x] = True
            s = env.state_vec()
            mask = valid_action_mask(env)
            s_t = torch.tensor(s, dtype=torch.float32).unsqueeze(0)
            m_t = torch.tensor(mask, dtype=torch.float32).unsqueeze(0)

            # Strict on-policy Categorical sampling
            with torch.no_grad():
                logits = pol(s_t) + m_t
                dist = torch.distributions.Categorical(logits=logits)
                a = int(dist.sample().item())

            ext_r, tag, _ = env.step(a)
            sn = env.state_vec()
            if tag == "eat_food":
                day_food += 1
            elif tag == "build_bridge":
                day_bridges += 1

            with torch.no_grad():
                a_oh = F.one_hot(torch.tensor([a]), num_classes=4).float()
                pred_sn, _ = wm(s_t, a_oh)
                surp = float(F.mse_loss(pred_sn.squeeze(0), torch.tensor(sn, dtype=torch.float32)).item())

            total_r = ext_r + (curiosity_beta * surp if use_curiosity else 0.0)
            day_ext += ext_r
            day_surp += surp

            day_trans.append((s, a, sn, ext_r))
            replay_buf.append((s, a, sn, ext_r))
            if len(replay_buf) > 800:
                replay_buf.pop(0)

            ep_s.append(s); ep_m.append(mask); ep_a.append(a); ep_r.append(total_r)

        # --- World Model Update (STRICTLY MATCHED K=10 gradient steps) ---
        wm.train()
        if use_sleep:
            # Multi-day episodic replay buffer
            buf = replay_buf
            for _ in range(10):
                idxs = rng.integers(0, len(buf), size=min(64, len(buf)))
                b_s = torch.tensor(np.array([buf[i][0] for i in idxs]), dtype=torch.float32)
                b_a = F.one_hot(torch.tensor([buf[i][1] for i in idxs], dtype=torch.long), num_classes=4).float()
                b_sn = torch.tensor(np.array([buf[i][2] for i in idxs]), dtype=torch.float32)
                b_r = torch.tensor(np.array([buf[i][3] for i in idxs]), dtype=torch.float32)
                p_sn, p_r = wm(b_s, b_a)
                loss = F.mse_loss(p_sn, b_sn) + 0.25 * F.mse_loss(p_r, b_r)
                wm_opt.zero_grad(); loss.backward(); wm_opt.step()
        else:
            # Today-only transitions (no multi-day replay), same K=10 steps
            b_s = torch.tensor(np.array([x[0] for x in day_trans]), dtype=torch.float32)
            b_a = F.one_hot(torch.tensor([x[1] for x in day_trans], dtype=torch.long), num_classes=4).float()
            b_sn = torch.tensor(np.array([x[2] for x in day_trans]), dtype=torch.float32)
            b_r = torch.tensor(np.array([x[3] for x in day_trans]), dtype=torch.float32)
            for _ in range(10):
                p_sn, p_r = wm(b_s, b_a)
                loss = F.mse_loss(p_sn, b_sn) + 0.25 * F.mse_loss(p_r, b_r)
                wm_opt.zero_grad(); loss.backward(); wm_opt.step()
        wm.eval()

        # --- Strict On-Policy REINFORCE Update on today's episode ---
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
        logp = dist.log_prob(A_ep)
        ent = dist.entropy().mean()
        pol_loss = -(logp * torch.tensor(ret, dtype=torch.float32)).mean() - 0.01 * ent
        pol_opt.zero_grad(); pol_loss.backward(); pol_opt.step()

        # --- Sleep Dream Rollout (Imagined On-Policy Consolidation inside Learned WM) ---
        if use_sleep and day >= 5:
            idx0 = int(rng.integers(0, len(replay_buf)))
            s_cur = torch.tensor(replay_buf[idx0][0], dtype=torch.float32).unsqueeze(0)
            dr_logps, dr_rs, dr_ents = [], [], []
            for _ in range(15):
                d_dist = torch.distributions.Categorical(logits=pol(s_cur))
                da = d_dist.sample()
                dr_logps.append(d_dist.log_prob(da))
                dr_ents.append(d_dist.entropy())
                with torch.no_grad():
                    da_oh = F.one_hot(da, num_classes=4).float()
                    s_nxt, r_hat = wm(s_cur, da_oh)
                dr_rs.append(float(r_hat.item()))
                s_cur = s_nxt.detach().clamp(-0.2, 1.2)
            G_d, ret_d = 0.0, np.zeros(len(dr_rs), dtype=np.float32)
            for i in reversed(range(len(dr_rs))):
                G_d = dr_rs[i] + 0.95 * G_d
                ret_d[i] = G_d
            ret_d = (ret_d - ret_d.mean()) / (ret_d.std() + 1e-6)
            dr_loss = -(torch.stack(dr_logps).squeeze(-1) * torch.tensor(ret_d)).mean() - 0.01 * torch.stack(dr_ents).mean()
            pol_opt.zero_grad(); dr_loss.backward(); pol_opt.step()
        pol.eval()

        # Held-out WM MSE
        with torch.no_grad():
            p_ho, _ = wm(S_ho, A_ho)
            ho_mse = float(F.mse_loss(p_ho, SN_ho).item())

        hist_ext_ret.append(day_ext)
        hist_cov.append(float(visited.sum()) / (env.size * env.size))
        hist_surp.append(day_surp / steps_per_day)
        hist_ho_mse.append(ho_mse)
        hist_food.append(day_food)
        hist_bridges.append(day_bridges)

    # Evaluate final 20 days average (Days 81..100)
    return {
        "final20_ext_return": float(np.mean(hist_ext_ret[-20:])),
        "final20_coverage": float(np.mean(hist_cov[-20:])),
        "final20_surprise": float(np.mean(hist_surp[-20:])),
        "final20_heldout_wm_mse": float(np.mean(hist_ho_mse[-20:])),
        "final20_food": float(np.mean(hist_food[-20:])),
        "final20_bridges": float(np.mean(hist_bridges[-20:])),
        "curve_ext_return": hist_ext_ret,
        "curve_coverage": hist_cov,
        "curve_heldout_wm_mse": hist_ho_mse,
    }


def main():
    t0 = time.perf_counter()
    heldout = build_heldout_testset(500, seed=9999)
    seeds = list(range(10))
    conds = {
        "C0_Baseline": (False, False),
        "C1_Curiosity": (True, False),
        "C2_SleepReplay": (False, True),
        "C3_Curiosity_Sleep": (True, True),
    }

    per_seed = {c: [] for c in conds}
    for name, (cur, slp) in conds.items():
        for sd in seeds:
            r = run_condition(sd, cur, slp, heldout, n_days=100, steps_per_day=40)
            per_seed[name].append(r)
        ext_m = np.mean([x["final20_ext_return"] for x in per_seed[name]])
        cov_m = np.mean([x["final20_coverage"] for x in per_seed[name]]) * 100
        ho_m = np.mean([x["final20_heldout_wm_mse"] for x in per_seed[name]])
        food_m = np.mean([x["final20_food"] for x in per_seed[name]])
        print(f"[{name:18s}] Final20 ExtRet={ext_m:6.2f} | Food={food_m:.2f} | Cov={cov_m:5.2f}% | HeldOut_WM_MSE={ho_m:.5f}")

    # Statistical tests (2x2 Factorial + Pairwise) on primary metrics
    def analyze_metric(key: str):
        arr = {c: np.array([x[key] for x in per_seed[c]], dtype=np.float64) for c in conds}
        # 2x2 factorial contrasts per seed
        main_cur = 0.5 * ((arr["C1_Curiosity"] - arr["C0_Baseline"]) + (arr["C3_Curiosity_Sleep"] - arr["C2_SleepReplay"]))
        main_slp = 0.5 * ((arr["C2_SleepReplay"] - arr["C0_Baseline"]) + (arr["C3_Curiosity_Sleep"] - arr["C1_Curiosity"]))
        inter = (arr["C3_Curiosity_Sleep"] - arr["C2_SleepReplay"]) - (arr["C1_Curiosity"] - arr["C0_Baseline"])
        raw_p_fac = {
            "main_curiosity": exact_paired_sign_flip_p(main_cur),
            "main_sleep": exact_paired_sign_flip_p(main_slp),
            "interaction": exact_paired_sign_flip_p(inter),
        }
        holm_fac = holm_bonferroni(raw_p_fac)
        return {
            "means": {c: round(float(arr[c].mean()), 6) for c in conds},
            "stds": {c: round(float(arr[c].std(ddof=1)), 6) for c in conds},
            "effects": {
                "main_curiosity": round(float(main_cur.mean()), 6),
                "main_sleep": round(float(main_slp.mean()), 6),
                "interaction": round(float(inter.mean()), 6),
            },
            "p_raw": {k: round(v, 5) for k, v in raw_p_fac.items()},
            "p_holm": holm_fac,
        }

    stats = {
        "final20_ext_return": analyze_metric("final20_ext_return"),
        "final20_coverage": analyze_metric("final20_coverage"),
        "final20_heldout_wm_mse": analyze_metric("final20_heldout_wm_mse"),
        "final20_food": analyze_metric("final20_food"),
    }

    elapsed = round(time.perf_counter() - t0, 1)
    out = {
        "design": "2x2 Factorial (Curiosity x SleepReplay), 10 seeds x 100 days x 40 steps, strict on-policy REINFORCE",
        "elapsed_s": elapsed,
        "stats": stats,
    }
    out_path = RES_DIR / "study4_sleep_curiosity.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("\n=== Study 4: 2x2 Factorial Stats (Holm-corrected, 10 seeds) ===")
    for mkey, st in stats.items():
        print(f"\nMetric: {mkey}")
        print(f"  Means: {st['means']}")
        print(f"  Effects: {st['effects']}")
        print(f"  p_holm : {st['p_holm']}")

    # Plot 3-panel learning curves (ExtReturn, Coverage, Held-out WM MSE)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
    colors = {
        "C0_Baseline": "#64748b",
        "C1_Curiosity": "#2563eb",
        "C2_SleepReplay": "#16a34a",
        "C3_Curiosity_Sleep": "#dc2626",
    }
    days = np.arange(1, 101)
    for ax, ckey, title, scale in [
        (axes[0], "curve_ext_return", "External Return (10-seed mean)", 1.0),
        (axes[1], "curve_coverage", "Exploration Coverage (%)", 100.0),
        (axes[2], "curve_heldout_wm_mse", "Held-out World Model MSE (lower=better)", 1.0),
    ]:
        for name in conds:
            mat = np.array([x[ckey] for x in per_seed[name]]) * scale
            mean = mat.mean(axis=0)
            # Smooth with 5-day moving average for readability
            sm = np.convolve(mean, np.ones(5) / 5, mode="valid")
            ax.plot(days[4:], sm, label=name, color=colors[name], lw=1.8)
        ax.set_title(title, fontsize=10.5)
        ax.set_xlabel("Day")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.suptitle("Project TAMASHII — Study 4: 2x2 Curiosity x Sleep Replay (10 seeds, Strict REINFORCE)", fontsize=11.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "study4_sleep_curiosity.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved JSON -> {out_path} ({elapsed}s)")
    print(f"Saved plot -> {FIG_DIR / 'study4_sleep_curiosity.png'}")


if __name__ == "__main__":
    main()
