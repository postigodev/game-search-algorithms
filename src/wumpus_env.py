from pettingzoo.utils.env import AECEnv
from gymnasium import spaces
import numpy as np

# Acciones (índices fijos)
FORWARD, TURN_LEFT, TURN_RIGHT, GRAB, SHOOT, CLIMB = range(6)

class WumpusWorldEnv(AECEnv):
    metadata = {
        "name": "wumpus_world_v0",
        "render_modes": ["ansi", "human"],
        "is_parallelizable": False,
    }

    def __init__(self, grid_size=4, pit_prob=0.2, render_mode="ansi", max_steps=200):
        super().__init__()
        self.grid_size = grid_size
        self.pit_prob = pit_prob
        self.render_mode = render_mode
        self.max_steps = max_steps

        self.possible_agents = ["agent_0"]
        self.agent_name_mapping = {"agent_0": 0}

        # 5-bit percept: [stench, breeze, glitter, bump, scream]
        self.observation_spaces = {
            "agent_0": spaces.MultiBinary(5)
        }
        self.action_spaces = {
            "agent_0": spaces.Discrete(6)
        }

        # placeholders (se inicializan en reset)
        self.agents = []
        self._step_count = 0

    def reset(self, seed=None, options=None):
        self.np_random = np.random.default_rng(seed)
        self.agents = ["agent_0"]
        self.agent_selection = "agent_0"

        self.rewards = {"agent_0": 0.0}
        self.terminations = {"agent_0": False}
        self.truncations = {"agent_0": False}
        self.infos = {"agent_0": {}}

        self._step_count = 0
        N = self.grid_size
        start = (0, 0)
        # --- Estado del agente ---
        self.agent_pos = start
        self.agent_dir = 0  # 0=up,1=right,2=down,3=left
        self.alive = True
        self.has_arrow = True
        self.has_gold = False
        self.bump = False
        self.scream = False

        cells = [(r, c) for r in range(N) for c in range(N) if (r, c) != start]

        # pits con prob pit_prob (excepto start)
        self.pits = set()
        for cell in cells:
            if self.np_random.random() < self.pit_prob:
                self.pits.add(cell)

        # candidatos sin pit (para evitar colisiones absurdas)
        cells_no_pit = [cell for cell in cells if cell not in self.pits]
        if len(cells_no_pit) == 0:
            # caso rarísimo: todo pit. forzamos al menos una celda libre
            cells_no_pit = cells.copy()
            self.pits.clear()
        # wumpus en una celda libre
        wi = int(self.np_random.integers(0, len(cells_no_pit)))
        self.wumpus_pos = cells_no_pit[wi]
        self.wumpus_alive = True
        gold_candidates = [cell for cell in cells_no_pit if cell != self.wumpus_pos]
        gi = int(self.np_random.integers(0, len(gold_candidates)))
        self.gold_pos = gold_candidates[gi]


    def _neighbors4(self, pos):
        r, c = pos
        N = self.grid_size
        out = []
        if r > 0: out.append((r - 1, c))
        if r < N - 1: out.append((r + 1, c))
        if c > 0: out.append((r, c - 1))
        if c < N - 1: out.append((r, c + 1))
        return out
    def observe(self, agent):
        # TODO: percepts en Capa 2
        pos = self.agent_pos
        nbs = self._neighbors4(pos)
        
        stench = int(self.wumpus_alive and (self.wumpus_pos in nbs))
        breeze = int(any(nb in self.pits for nb in nbs))
        glitter = int(self.gold_pos is not None and pos == self.gold_pos)
        bump = int(self.bump)
        scream = int(self.scream)
        return np.array([stench, breeze, glitter, bump, scream], dtype=int)

    def step(self, action):
        # TODO: transición en Capa 3
        # por ahora: termina inmediatamente para que no cuelgue
        agent = self.agent_selection
        if agent not in self.agents:
            return
        # reset flags que duran 1 turno
        self.bump = False
        self.scream = False
        self._step_count += 1
        # reward base: -1 por acción
        r = -1.0
        # --- aplicar acción ---
        if action == TURN_LEFT:
            self.agent_dir = (self.agent_dir - 1) % 4

        elif action == TURN_RIGHT:
            self.agent_dir = (self.agent_dir + 1) % 4

        elif action == FORWARD:
            r0, c0 = self.agent_pos
            drdc = {0: (-1, 0), 1: (0, 1), 2: (1, 0), 3: (0, -1)}
            dr, dc = drdc[self.agent_dir]
            nr, nc = r0 + dr, c0 + dc

            if not (0 <= nr < self.grid_size and 0 <= nc < self.grid_size):
                self.bump = True  # chocó pared
            else:
                self.agent_pos = (nr, nc)

        elif action == GRAB:
            if self.gold_pos is not None and self.agent_pos == self.gold_pos:
                self.has_gold = True
                self.gold_pos = None

        elif action == SHOOT:
            r -= 10.0  # costo por disparar (slides)
            if self.has_arrow:
                self.has_arrow = False
                # mata al wumpus si está en línea recta en la dirección actual
                ar, ac = self.agent_pos
                wr, wc = self.wumpus_pos
                if self.wumpus_alive:
                    if self.agent_dir == 0 and wc == ac and wr < ar:
                        self.wumpus_alive = False
                        self.scream = True
                    elif self.agent_dir == 1 and wr == ar and wc > ac:
                        self.wumpus_alive = False
                        self.scream = True
                    elif self.agent_dir == 2 and wc == ac and wr > ar:
                        self.wumpus_alive = False
                        self.scream = True
                    elif self.agent_dir == 3 and wr == ar and wc < ac:
                        self.wumpus_alive = False
                        self.scream = True

        elif action == CLIMB:
            # termina solo si está en start
            if self.agent_pos == (0, 0):
                if self.has_gold:
                    r = 1000.0
                # terminal (con o sin oro)
                self.rewards[agent] = r
                self.terminations[agent] = True
                self.truncations[agent] = False
                self.infos[agent] = {}
                self.agents = []
                return

        # --- chequeo muerte ---
        if self.agent_pos in self.pits:
            r = -1000.0
            self.alive = False
            self.terminations[agent] = True

        elif self.wumpus_alive and self.agent_pos == self.wumpus_pos:
            r = -1000.0
            self.alive = False
            self.terminations[agent] = True

        # --- truncation por max_steps ---
        if self._step_count >= self.max_steps and not self.terminations[agent]:
            self.truncations[agent] = True
            self.terminations[agent] = False

        # --- escribir reward y cerrar si terminó ---
        self.rewards[agent] = r
        if self.terminations[agent] or self.truncations[agent]:
            self.agents = []
    def render(self):
        N = self.grid_size

        # construir grid de chars
        grid = [["." for _ in range(N)] for _ in range(N)]

        # mundo
        for (r, c) in self.pits:
            grid[r][c] = "P"

        if self.gold_pos is not None:
            gr, gc = self.gold_pos
            grid[gr][gc] = "G"

        if self.wumpus_alive:
            wr, wc = self.wumpus_pos
            grid[wr][wc] = "W"
        else:
            # opcional: marcar wumpus muerto
            # wr, wc = self.wumpus_pos
            # grid[wr][wc] = "w"
            pass

        # agente encima (prioridad visual)
        ar, ac = self.agent_pos
        grid[ar][ac] = "A"

        # convertir a string
        lines = [" ".join(row) for row in grid]

        dir_map = {0: "U", 1: "R", 2: "D", 3: "L"}
        status = (
            f"dir={dir_map.get(self.agent_dir, '?')} "
            f"arrow={int(self.has_arrow)} gold={int(self.has_gold)} "
            f"bump={int(self.bump)} scream={int(self.scream)} "
            f"step={self._step_count}"
        )
        lines.append(status)

        out = "\n".join(lines)

        if self.render_mode == "human":
            print(out)
            return None
        return out

    def close(self):
        pass

def play_one_wumpus(seed=0, max_steps=50, render=False, verbose=False):
    env = WumpusWorldEnv(render_mode="ansi")
    env.reset(seed=seed)
    total_return = 0.0
    steps = 0

    # para screenshots: imprime estado por step
    if render:
        print(env.render())

    while env.agents and steps < max_steps:
        obs = env.observe("agent_0")
        a = env.action_spaces["agent_0"].sample()
        env.step(a)

        r = env.rewards.get("agent_0", 0.0)
        total_return += r
        steps += 1

        if verbose:
            print(f"t={steps} action={a} obs={obs} reward={r}")
        if render:
            print(env.render())
            print("-" * 30)

    # outcome
    if env.terminations.get("agent_0", False):
        if r == 1000.0:
            outcome = "success"
        elif r == -1000.0:
            outcome = "death"
        else:
            outcome = "climb_no_gold"
    elif env.truncations.get("agent_0", False):
        outcome = "timeout"
    else:
        outcome = "stopped"

    env.close()
    return {"return": total_return, "steps": steps, "outcome": outcome}

def run_wumpus_experiment(n_episodes=100, base_seed=0, max_steps=200):
    returns = []
    steps_list = []
    counts = {"success": 0, "death": 0, "climb_no_gold": 0, "timeout": 0, "stopped": 0}

    for i in range(n_episodes):
        res = play_one_wumpus(seed=base_seed + i, max_steps=max_steps, render=False, verbose=False)
        returns.append(res["return"])
        steps_list.append(res["steps"])
        counts[res["outcome"]] += 1

    return {
        "episodes": n_episodes,
        "avg_return": float(np.mean(returns)),
        "std_return": float(np.std(returns)),
        "avg_steps": float(np.mean(steps_list)),
        "success_rate": counts["success"] / n_episodes,
        "death_rate": counts["death"] / n_episodes,
        "timeout_rate": counts["timeout"] / n_episodes,
        "climb_no_gold_rate": counts["climb_no_gold"] / n_episodes,
        "counts": counts,
    }