# Game Search Algorithms: Minimax, MCTS, and Wumpus World

This repository is a compact AI/game-search project built around three decision-making systems:

- **Minimax** for optimal play in Tic-Tac-Toe.
- **Monte Carlo Tree Search (MCTS)** for Connect Four.
- **A custom PettingZoo AEC environment** for Wumpus World with partial observability.

The goal is to show how classical search methods behave across increasingly difficult environments: from small deterministic games, to simulation-based planning, to an uncertain grid world with sparse rewards and hidden hazards.

## Highlights

- Implements game-state conversion utilities for PettingZoo observation tensors.
- Uses cached recursive Minimax for exhaustive search in Tic-Tac-Toe.
- Implements MCTS with UCB1 selection, expansion, random rollouts, and backpropagation.
- Builds a custom single-agent PettingZoo AEC environment for Wumpus World.
- Includes reproducible experiments, notebook walkthroughs, and rendered gameplay frames.

## Demo Snapshots

| Tic-Tac-Toe Minimax | Connect Four MCTS |
| --- | --- |
| ![Tic-Tac-Toe minimax frame](assets/ttt_demo/step_05_agent_player_2.png) | ![Connect Four MCTS frame](assets/c4_mcts_demo/frame_09_step_9_agent_player_1.png) |

## Project Structure

```text
.
├── assets/
│   ├── c4_mcts_demo/       # Rendered Connect Four MCTS frames
│   ├── ttt_demo/           # Rendered Tic-Tac-Toe Minimax frames
│   └── Report.pdf          # Extended technical write-up
├── main.ipynb              # Notebook walkthrough and experiments
├── requirements.txt
├── README.md
└── src/
    ├── minimax_ttt.py      # Tic-Tac-Toe Minimax policy and demo capture
    ├── mcts_connect4.py    # Connect Four MCTS implementation and evaluation
    ├── run_demos.py        # Command-line runner for demos and experiments
    └── wumpus_env.py       # Custom PettingZoo AEC Wumpus World environment
```

## Setup

### Conda

```bash
conda create -n game-search python=3.10 -y
conda activate game-search
pip install -r requirements.txt
```

### venv

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
```

## Running the Project

Run the full notebook:

```bash
jupyter notebook main.ipynb
```

Run demos from the terminal:

```bash
python src/run_demos.py ttt
python src/run_demos.py c4 --iters 200 --games 30
python src/run_demos.py wumpus --episodes 100
```

Generate fresh visual frames:

```bash
python src/run_demos.py frames
```

## Algorithms

### Minimax: Tic-Tac-Toe

The Tic-Tac-Toe policy converts PettingZoo's `(3, 3, 2)` observation tensor into a board matrix:

- `+1`: current player
- `-1`: opponent
- `0`: empty cell

The policy evaluates the full game tree recursively, caches board states with `lru_cache`, and chooses the action with the best guaranteed outcome. In evaluation against a random opponent, the Minimax agent does not lose.

### MCTS: Connect Four

Connect Four has a much larger branching factor than Tic-Tac-Toe, so this project uses Monte Carlo Tree Search instead of exhaustive search.

Each MCTS iteration follows four steps:

1. **Selection** with UCB1.
2. **Expansion** of an unvisited legal action.
3. **Rollout** through random playouts.
4. **Backpropagation** of the simulated outcome.

The experiment runner compares MCTS against a random opponent across different iteration budgets, making the tradeoff between compute and policy quality visible.

### Custom PettingZoo Environment: Wumpus World

The Wumpus World environment models a 4x4 grid with partial observability and sparse rewards. The agent starts at `(0, 0)`, navigates through pits and a Wumpus, searches for gold, and must return to the start cell to climb out successfully.

Observation vector:

```text
[stench, breeze, glitter, bump, scream]
```

Reward design:

- `-1` per action
- `-10` for shooting
- `-1000` for death
- `+1000` for exiting with gold

This environment demonstrates why random policies perform poorly when the agent must reason from indirect percepts rather than full state visibility.

## Technical Takeaways

- Exhaustive search is reliable when the state space is small enough to fully enumerate.
- Simulation-based planning provides a practical alternative when full tree search is too expensive.
- Environment design matters: reward shaping, observability, and termination rules strongly affect agent behavior.
- PettingZoo's AEC interface provides a clean way to model turn-based games and custom agent environments with consistent APIs.
