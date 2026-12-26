"""
Project TAMASHII — Phase 7: Multi-Agent TAMASHII Society!
3 autonomous AI agents (アオイ, ミドリ, アカネ) live together in a shared 14x14 survival world:
  - Shared physical environment: a bridge built by one agent can be crossed by ALL agents!
  - Social Memory Exchange: when two agents meet (Manhattan distance <= 2), they share their
    highest-surprise Japanese episodic memory AND transfer the transition into each other's
    sleep replay buffer (social learning!).
  - Nightly Sleep Consolidation: each agent consolidates both personal & socially-learned experiences.
"""
import json
from dataclasses import dataclass, asdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from tamashii_world import CuriosityWorldModel, EMPTY, RIVER, WOOD, FOOD, BRIDGE, DIRS

ROOT = Path(__file__).resolve().parent
MEM_DIR = ROOT / "memory"
FIG_DIR = ROOT / "figures"
MEM_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class SocialEvent:
    day: int
    step: int
    agent: str
    tag: str
    jp_text: str


class SharedWorld:
    def __init__(self, size: int = 14):
        self.size = size
        self.reset_world()

    def reset_world(self):
        self.grid = np.zeros((self.size, self.size), dtype=np.int32)
        self.grid[:, 7] = RIVER
        for (wx, wy) in [(3, 2), (4, 6), (2, 10), (5, 11)]:
            self.grid[wy, wx] = WOOD
        for (fx, fy) in [(1, 2), (9, 3), (11, 5), (10, 9), (12, 11), (9, 12)]:
            self.grid[fy, fx] = FOOD


class SocietyAgent:
    def __init__(self, name: str, color: str, start_xy: tuple[int, int], seed: int):
        self.name = name
        self.color = color
        self.start_xy = start_xy
        self.x, self.y = start_xy
        self.energy = 80.0
        self.has_wood = False
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        self.wm = CuriosityWorldModel()
        self.opt = torch.optim.AdamW(self.wm.parameters(), lr=3e-3)
        self.replay_buf = []
        self.memories: list[tuple[float, str, tuple]] = []  # (surprise, jp_text, transition)
        self.food_eaten = 0
        self.bridges_built = 0
        self.bridges_crossed_shared = 0

    def reset_day(self):
        self.x, self.y = self.start_xy
        self.energy = 80.0
        self.has_wood = False

    def state_vec(self, world: SharedWorld) -> np.ndarray:
        near_river = float(any(0 <= self.x + dx < world.size and world.grid[self.y, self.x + dx] == RIVER for dx in (-1, 1)))
        on_wood = float(world.grid[self.y, self.x] == WOOD)
        on_food = float(world.grid[self.y, self.x] == FOOD)
        return np.array([
            self.x / world.size, self.y / world.size, self.energy / 100.0,
            float(self.has_wood), near_river, on_wood, on_food, float(self.x > 7),
        ], dtype=np.float32)

    def sleep(self):
        if len(self.replay_buf) < 8:
            return 0.0
        buf = self.replay_buf[-400:]
        S = torch.tensor(np.array([x[0] for x in buf]), dtype=torch.float32)
        A = F.one_hot(torch.tensor([x[1] for x in buf], dtype=torch.long), num_classes=5).float()
        SN = torch.tensor(np.array([x[2] for x in buf]), dtype=torch.float32)
        self.wm.train()
        loss_val = 0.0
        for _ in range(25):
            loss = F.mse_loss(self.wm(S, A), SN)
            self.opt.zero_grad(); loss.backward(); self.opt.step()
            loss_val = float(loss.item())
        self.wm.eval()
        return loss_val


def run_society(n_days: int = 5, steps_per_day: int = 60):
    agents = [
        SocietyAgent("アオイ", "#2563eb", (2, 3), seed=101),
        SocietyAgent("ミドリ", "#16a34a", (2, 7), seed=202),
        SocietyAgent("アカネ", "#dc2626", (2, 11), seed=303),
    ]
    all_events: list[SocialEvent] = []
    social_exchanges = 0
    last_day_trajs = {}
    last_grid = None

    for day in range(1, n_days + 1):
        world = SharedWorld()
        bridge_builders = {}  # (x, y) -> agent_name
        visits = {ag.name: np.zeros((world.size, world.size), dtype=np.int32) for ag in agents}
        trajs = {ag.name: [ag.start_xy] for ag in agents}
        for ag in agents:
            ag.reset_day()

        for step in range(1, steps_per_day + 1):
            for ag in agents:
                s = ag.state_vec(world)
                visits[ag.name][ag.y, ag.x] += 1
                scores = []
                for a in range(4):
                    dx, dy = DIRS[a]
                    nx, ny = ag.x + dx, ag.y + dy
                    if not (0 <= nx < world.size and 0 <= ny < world.size):
                        scores.append(-1e9); continue
                    tile = world.grid[ny, nx]
                    nov = 1.4 / (1.0 + visits[ag.name][ny, nx])
                    bias = 0.0
                    if tile == FOOD: bias = 6.0
                    elif tile == WOOD and not ag.has_wood: bias = 4.0
                    elif tile == RIVER and ag.has_wood: bias = 5.0
                    elif tile == BRIDGE: bias = 2.0
                    scores.append(nov + bias + float(ag.rng.normal(0, 0.35)))
                action = int(np.argmax(scores))
                dx, dy = DIRS[action]
                nx, ny = ag.x + dx, ag.y + dy
                ag.energy = max(0.0, ag.energy - 0.7)
                tile = world.grid[ny, nx]
                tag, jp = "", ""
                if tile == RIVER:
                    if ag.has_wood:
                        world.grid[ny, nx] = BRIDGE
                        bridge_builders[(nx, ny)] = ag.name
                        ag.has_wood = False
                        ag.x, ag.y = nx, ny
                        ag.bridges_built += 1
                        tag = "build_bridge"
                        jp = f"{ag.name}が木の板で({nx},{ny})に橋をかけた！"
                else:
                    ag.x, ag.y = nx, ny
                    if tile == BRIDGE and bridge_builders.get((nx, ny)) not in (None, ag.name):
                        ag.bridges_crossed_shared += 1
                        tag = "cross_shared_bridge"
                        jp = f"{ag.name}が{bridge_builders[(nx, ny)]}のかけた橋({nx},{ny})を渡った！"
                    elif tile == FOOD:
                        ag.energy = min(100.0, ag.energy + 35.0)
                        world.grid[ny, nx] = EMPTY
                        ag.food_eaten += 1
                        tag = "eat_food"
                        jp = f"{ag.name}が({nx},{ny})で食べ物を見つけて食べた！"
                    elif tile == WOOD and not ag.has_wood:
                        ag.has_wood = True
                        world.grid[ny, nx] = EMPTY
                        tag = "pickup_wood"
                        jp = f"{ag.name}が({nx},{ny})で木の板を拾った。"

                sn = ag.state_vec(world)
                trajs[ag.name].append((ag.x, ag.y))
                with torch.no_grad():
                    a_oh = F.one_hot(torch.tensor([action]), num_classes=5).float()
                    pred = ag.wm(torch.tensor(s).unsqueeze(0), a_oh).squeeze(0).numpy()
                    surp = float(np.mean((pred - sn) ** 2))
                ag.replay_buf.append((s, action, sn))
                if tag:
                    ag.memories.append((surp, jp, (s, action, sn)))
                    all_events.append(SocialEvent(day, step, ag.name, tag, jp))

            # Social Memory Exchange between nearby agents (Manhattan distance <= 2)
            for i in range(len(agents)):
                for j in range(i + 1, len(agents)):
                    a1, a2 = agents[i], agents[j]
                    if abs(a1.x - a2.x) + abs(a1.y - a2.y) <= 2:
                        if a1.memories and a1.rng.random() < 0.25:
                            top_m = max(a1.memories[-10:], key=lambda x: x[0])
                            a2.replay_buf.append(top_m[2])
                            social_exchanges += 1
                            all_events.append(SocialEvent(
                                day, step, f"{a1.name}→{a2.name}", "social_share",
                                f"{a1.name}が{a2.name}に記憶を共有: 「{top_m[1]}」",
                            ))

        # Nightly Sleep Consolidation for all 3 agents
        mses = [ag.sleep() for ag in agents]
        print(f"[Day {day}] Sleep WM MSEs: " + ", ".join(f"{ag.name}={m:.5f}" for ag, m in zip(agents, mses)))
        last_day_trajs = trajs
        last_grid = world.grid.copy()

    # Save society memory log
    log_path = MEM_DIR / "society_memory.jsonl"
    with log_path.open("w", encoding="utf-8") as f:
        for ev in all_events:
            f.write(json.dumps(asdict(ev), ensure_ascii=False) + "\n")

    print("\n=== Phase 7: Multi-Agent TAMASHII Society Summary (5 Days) ===")
    for ag in agents:
        print(f"  {ag.name}: Food={ag.food_eaten}, BridgesBuilt={ag.bridges_built}, CrossedOthersBridge={ag.bridges_crossed_shared}")
    print(f"  Total Social Memory Exchanges: {social_exchanges}")
    print("\n=== Sample Social & Cooperative Events ===")
    for ev in [e for e in all_events if e.tag in ("build_bridge", "cross_shared_bridge", "social_share")][:8]:
        print(f"  Day {ev.day} Step {ev.step:2d} [{ev.tag:19s}]: {ev.jp_text}")

    # Plot Day 5 shared world & all 3 agents' paths
    fig, ax = plt.subplots(figsize=(6.5, 6.0))
    cmap = matplotlib.colors.ListedColormap(["#f4f1de", "#3b82f6", "#a16207", "#16a34a", "#f59e0b"])
    ax.imshow(last_grid, cmap=cmap, vmin=0, vmax=4, origin="upper")
    for ag in agents:
        xs = [p[0] for p in last_day_trajs[ag.name]]
        ys = [p[1] for p in last_day_trajs[ag.name]]
        ax.plot(xs, ys, color=ag.color, lw=2.0, alpha=0.85, label=f"{ag.name} (Food={ag.food_eaten})")
        ax.scatter([xs[-1]], [ys[-1]], color=ag.color, s=75, marker="*", zorder=5)
    ax.set_title(f"Project TAMASHII — Phase 7: 3-Agent Society (Day {n_days}, Social Shares={social_exchanges})")
    ax.set_xticks(range(14)); ax.set_yticks(range(14)); ax.grid(alpha=0.2)
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "tamashii_society.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved society log -> {log_path} ({len(all_events)} events)")
    print(f"Saved figure -> {FIG_DIR / 'tamashii_society.png'}")


if __name__ == "__main__":
    run_society()
