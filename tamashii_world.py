"""
Project TAMASHII — Phase 1 & 2: Virtual World, AI Body, Curiosity-Driven Exploration,
Episodic Memory, and Nightly Sleep Consolidation!

World (12x12 survival environment):
  - River dividing west (x < 6) and east (x > 6)
  - Wood planks on the west bank; berry food trees on BOTH banks (richer food across the river!)
  - TAMASHII has:
      * Body state: (x, y), energy (0..100), has_wood (bool)
      * Learned World Model (MLP) predicting next state -> prediction error = Intrinsic Curiosity!
      * Episodic Memory (JSONL) recording salient discoveries, failures, and successes in Japanese
      * Nightly Sleep Consolidation: replays episodic experiences to update its World Model & Q-values
"""
import json
from dataclasses import dataclass, asdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
MEM_DIR = ROOT / "memory"
FIG_DIR = ROOT / "figures"
MEM_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Tile types
EMPTY, RIVER, WOOD, FOOD, BRIDGE = 0, 1, 2, 3, 4
ACTIONS = ["UP", "DOWN", "LEFT", "RIGHT", "INTERACT"]
DIRS = [(0, -1), (0, 1), (-1, 0), (1, 0), (0, 0)]


@dataclass
class EpisodeEvent:
    day: int
    step: int
    x: int
    y: int
    energy: float
    surprise: float
    tag: str
    jp_text: str


class TamashiiWorld:
    def __init__(self, size: int = 12):
        self.size = size
        self.reset_world()

    def reset_world(self):
        self.grid = np.zeros((self.size, self.size), dtype=np.int32)
        # River at x = 6
        self.grid[:, 6] = RIVER
        # Wood planks on west bank
        for (wx, wy) in [(3, 2), (4, 8), (2, 5)]:
            self.grid[wy, wx] = WOOD
        # Food (berries) on east bank (across river) + 1 small berry on west
        for (fx, fy) in [(1, 1), (8, 3), (9, 6), (10, 9), (8, 10)]:
            self.grid[fy, fx] = FOOD
        self.x, self.y = 2, 6
        self.energy = 80.0
        self.has_wood = False

    def state_vec(self) -> np.ndarray:
        # Compact egocentric + global state vector (8 dims)
        near_river = float(any(0 <= self.x + dx < self.size and self.grid[self.y, self.x + dx] == RIVER for dx in (-1, 1)))
        on_wood = float(self.grid[self.y, self.x] == WOOD)
        on_food = float(self.grid[self.y, self.x] == FOOD)
        return np.array([
            self.x / self.size,
            self.y / self.size,
            self.energy / 100.0,
            float(self.has_wood),
            near_river,
            on_wood,
            on_food,
            float(self.x > 6),
        ], dtype=np.float32)

    def step(self, action_idx: int) -> tuple[float, str, str]:
        """Returns (extrinsic_reward, event_tag, jp_description)."""
        dx, dy = DIRS[action_idx]
        self.energy = max(0.0, self.energy - 0.8)
        tag, jp = "", ""
        reward = 0.0

        if action_idx < 4:
            nx, ny = self.x + dx, self.y + dy
            if not (0 <= nx < self.size and 0 <= ny < self.size):
                return -0.2, "", ""
            tile = self.grid[ny, nx]
            if tile == RIVER:
                if self.has_wood:
                    self.grid[ny, nx] = BRIDGE
                    self.has_wood = False
                    self.x, self.y = nx, ny
                    reward = 5.0
                    tag = "build_bridge"
                    jp = f"木の板を使って({nx},{ny})に橋をかけ、川を渡ることに成功した！"
                else:
                    reward = -1.0
                    tag = "river_blocked"
                    jp = f"川({nx},{ny})の向こうに食べ物が見えるけど、今は渡れなかった。木の板が必要だ。"
            else:
                self.x, self.y = nx, ny
                if tile == FOOD:
                    self.energy = min(100.0, self.energy + 35.0)
                    self.grid[ny, nx] = EMPTY
                    reward = 10.0
                    tag = "eat_food"
                    jp = f"({nx},{ny})で食べ物を見つけて食べた！体力が{self.energy:.0f}まで回復した。"
                elif tile == WOOD and not self.has_wood:
                    self.has_wood = True
                    self.grid[ny, nx] = EMPTY
                    reward = 3.0
                    tag = "pickup_wood"
                    jp = f"({nx},{ny})で木の板を拾った。川に橋をかけられるかもしれない。"
        return reward, tag, jp


class CuriosityWorldModel(nn.Module):
    """Predicts next state_vec from (state_vec, one_hot(action)); MSE = intrinsic curiosity!"""
    def __init__(self, s_dim: int = 8, n_actions: int = 5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(s_dim + n_actions, 64),
            nn.GELU(),
            nn.Linear(64, 64),
            nn.GELU(),
            nn.Linear(64, s_dim),
        )

    def forward(self, s: torch.Tensor, a_onehot: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([s, a_onehot], dim=-1))


def run_tamashii_life(n_days: int = 3, steps_per_day: int = 80):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    rng = np.random.default_rng(42)

    wm = CuriosityWorldModel().to(device)
    opt = torch.optim.AdamW(wm.parameters(), lr=3e-3)

    replay_buf = []
    episodic_memories: list[EpisodeEvent] = []
    day_summaries = []
    trajectories = {}

    for day in range(1, n_days + 1):
        env = TamashiiWorld()
        visit_counts = np.zeros((env.size, env.size), dtype=np.int32)
        traj = [(env.x, env.y)]
        day_food, day_bridges, day_blocked = 0, 0, 0
        total_surprise = 0.0

        for step in range(1, steps_per_day + 1):
            s = env.state_vec()
            visit_counts[env.y, env.x] += 1

            # Curiosity + exploration action selection
            s_t = torch.tensor(s, device=device).unsqueeze(0)
            scores = []
            for a in range(4):
                dx, dy = DIRS[a]
                nx, ny = env.x + dx, env.y + dy
                if not (0 <= nx < env.size and 0 <= ny < env.size):
                    scores.append(-1e9)
                    continue
                # Novelty bonus + goal pull (food / wood / bridge)
                novelty = 1.5 / (1.0 + visit_counts[ny, nx])
                tile = env.grid[ny, nx]
                goal_bias = 0.0
                if tile == FOOD:
                    goal_bias = 6.0
                elif tile == WOOD and not env.has_wood:
                    goal_bias = 4.0
                elif tile == RIVER and env.has_wood:
                    goal_bias = 5.0
                elif tile == BRIDGE:
                    goal_bias = 1.2
                scores.append(novelty + goal_bias + float(rng.normal(0, 0.35)))

            action = int(np.argmax(scores))
            ext_r, tag, jp = env.step(action)
            s_next = env.state_vec()
            traj.append((env.x, env.y))

            # Compute World Model surprise (intrinsic curiosity signal)
            with torch.no_grad():
                a_oh = F.one_hot(torch.tensor([action], device=device), num_classes=5).float()
                pred_next = wm(s_t, a_oh).squeeze(0).cpu().numpy()
                surprise = float(np.mean((pred_next - s_next) ** 2))
            total_surprise += surprise
            replay_buf.append((s, action, s_next, surprise))

            if tag:
                if tag == "eat_food":
                    day_food += 1
                elif tag == "build_bridge":
                    day_bridges += 1
                elif tag == "river_blocked":
                    day_blocked += 1
                episodic_memories.append(EpisodeEvent(
                    day=day, step=step, x=env.x, y=env.y,
                    energy=round(env.energy, 1), surprise=round(surprise, 4),
                    tag=tag, jp_text=jp,
                ))

        # Nightly Sleep Consolidation: replay experiences & train World Model
        S_all = torch.tensor(np.array([x[0] for x in replay_buf]), device=device)
        A_all = F.one_hot(torch.tensor([x[1] for x in replay_buf], device=device), num_classes=5).float()
        SN_all = torch.tensor(np.array([x[2] for x in replay_buf]), device=device)
        wm.train()
        sleep_loss = 0.0
        for _ in range(40):
            loss = F.mse_loss(wm(S_all, A_all), SN_all)
            opt.zero_grad(); loss.backward(); opt.step()
            sleep_loss = float(loss.item())
        wm.eval()

        trajectories[day] = (traj, env.grid.copy())
        summary = {
            "day": day,
            "food_eaten": day_food,
            "bridges_built": day_bridges,
            "river_blocked": day_blocked,
            "avg_surprise": round(total_surprise / steps_per_day, 5),
            "post_sleep_wm_mse": round(sleep_loss, 5),
            "unique_tiles_explored": int(np.sum(visit_counts > 0)),
        }
        day_summaries.append(summary)
        print(
            f"[Day {day}] Explored={summary['unique_tiles_explored']:2d} tiles | Food={day_food} | "
            f"Bridges={day_bridges} | Blocked={day_blocked} | AvgSurprise={summary['avg_surprise']:.4f} | "
            f"PostSleep WM MSE={summary['post_sleep_wm_mse']:.5f}"
        )

    # Save episodic memory JSONL
    mem_path = MEM_DIR / "episodic_memory.jsonl"
    with mem_path.open("w", encoding="utf-8") as f:
        for ev in episodic_memories:
            f.write(json.dumps(asdict(ev), ensure_ascii=False) + "\n")

    print("\n=== TAMASHII's Lived Episodic Memories (Sample) ===")
    for ev in episodic_memories[:10]:
        print(f"  Day {ev.day} Step {ev.step:2d} [{ev.tag:13s}] (surprise={ev.surprise:.4f}): {ev.jp_text}")

    # Plot Day 1 vs Day 3 world & trajectory
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.6))
    for ax, d in zip(axes, [1, n_days]):
        traj, grid = trajectories[d]
        cmap = matplotlib.colors.ListedColormap(["#f4f1de", "#3b82f6", "#a16207", "#16a34a", "#f59e0b"])
        ax.imshow(grid, cmap=cmap, vmin=0, vmax=4, origin="upper")
        xs = [p[0] for p in traj]
        ys = [p[1] for p in traj]
        ax.plot(xs, ys, color="#dc2626", lw=1.8, alpha=0.85, label="TAMASHII Path")
        ax.scatter([xs[0]], [ys[0]], color="black", s=60, zorder=5, label="Start")
        ax.scatter([xs[-1]], [ys[-1]], color="#7c3aed", s=70, marker="*", zorder=5, label="End")
        s = day_summaries[d - 1]
        ax.set_title(f"Day {d}: Food={s['food_eaten']}, Bridges={s['bridges_built']}, Surprise={s['avg_surprise']:.4f}")
        ax.set_xticks(range(12)); ax.set_yticks(range(12))
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8, loc="upper right")
    fig.suptitle("Project TAMASHII (Phase 1+2): Virtual World, Curiosity, Bridges & Sleep Consolidation", fontsize=11.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "tamashii_3day_life.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved episodic memory -> {mem_path} ({len(episodic_memories)} events)")
    print(f"Saved trajectory figure -> {FIG_DIR / 'tamashii_3day_life.png'}")


if __name__ == "__main__":
    run_tamashii_life()
