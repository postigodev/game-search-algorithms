# Minimax, MCTS, and Custom PettingZoo Environment (Wumpus World)

This project implements and evaluates three increasingly complex reasoning systems:

1. **Minimax Tree Search** for PettingZoo Tic-Tac-Toe (`tictactoe_v3`)
2. **Monte Carlo Tree Search (MCTS)** for PettingZoo Connect Four (`connect_four_v3`)
3. A fully custom **PettingZoo AEC environment** implementing **Wumpus World** (4×4 grid, 5-bit percepts)

---

## Repository Structure

```
game-search-algorithms/
├── assets/
│   ├── c4_mcts_demo/        # screenshots/frames of MCTS Connect Four demo
│   └── ttt_demo/            # screenshots/frames of Minimax Tic-Tac-Toe demo
├── main.ipynb                # main notebook: demos + experiments + results
├── requirements.txt
├── README.md
└── src/
    ├── minimax_ttt.py       # Minimax + evaluation
    ├── mcts_connect4.py     # MCTS implementation
    ├── wumpus_env.py        # Custom PettingZoo environment (AEC)
    └── run_demos.py         # (development) run demos from terminal
```

---

## Environment Setup

### Option A — Conda (Recommended)

```bash
conda create -n game_search python=3.10 -y
conda activate game_search
pip install -r requirements.txt
```

### Option B — pip + venv

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

pip install -r requirements.txt
```

---

## How to Run

### Run the Notebook

Open `main.ipynb` using Jupyter (VS Code recommended) and run all cells in order.

The notebook includes:

* PettingZoo environment inspection (observation + action_mask)
* Minimax vs Random in Tic-Tac-Toe (win rate evaluation)
* MCTS vs Random in Connect Four (performance vs iteration budget)
* Custom Wumpus World environment:

  * Step-by-step gameplay demo
  * Quantitative evaluation with a random agent

---

## Algorithms

### 1. Minimax (Tic-Tac-Toe)

The PettingZoo `(3, 3, 2)` observation tensor is converted into a `(3, 3)` matrix:

* `+1` = current player
* `-1` = opponent
* `0` = empty

Minimax:

* Fully recursive tree search
* Terminal state evaluation (win / loss / draw)
* State caching to avoid recomputation

**Result:** Minimax never loses against a random opponent.

---

### 2. MCTS (Connect Four)

The board is converted into a `(6, 7)` matrix using the same `+1 / -1 / 0` encoding.

MCTS follows the four standard phases:

1. Selection (UCB1)
2. Expansion
3. Rollout (random playout)
4. Backpropagation

Performance is evaluated as win rate versus a random opponent for different iteration budgets.

**Result:** Win rate improves as the number of simulations increases, illustrating statistical convergence.

---

### 3. Custom Environment — Wumpus World

Implemented using PettingZoo’s AEC interface.

#### Environment Design

* 4×4 grid
* Start position: `(0,0)`
* Each non-start cell has a 0.2 probability of containing a pit
* Wumpus placed randomly
* Gold placed randomly
* Invalid overlaps avoided

#### Observation Space

5-bit percept vector:

```
[stench, breeze, glitter, bump, scream]
```

* `stench` → adjacent to Wumpus
* `breeze` → adjacent to pit
* `glitter` → gold in current cell
* `bump` → wall collision
* `scream` → Wumpus killed

#### Rewards

* `-1` per step
* `-10` for shooting
* `-1000` for death
* `+1000` for exiting with gold

The notebook includes:

* Step-by-step gameplay trace
* Aggregate statistics across 200 episodes
* Return distribution
* Success / death / timeout rates

**Result:** A random agent performs poorly due to partial observability and lack of reasoning.

---

## Assets

* `assets/ttt_demo/` — Minimax Tic-Tac-Toe frames
* `assets/c4_mcts_demo/` — MCTS Connect Four frames

These demonstrate system behavior for grading and reproducibility.

---

## Theoretical Takeaways

* Deterministic full-tree search guarantees optimality in small state spaces (Minimax).
* Monte Carlo simulation converges toward optimal policies with increasing samples (MCTS).
* Random agents fail in structured, partially observable environments (Wumpus World).
