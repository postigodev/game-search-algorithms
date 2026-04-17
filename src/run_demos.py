import argparse
import json


def print_json(data):
    print(json.dumps(data, indent=2, sort_keys=True))


def run_ttt(seed):
    from minimax_ttt import play_one_ttt

    minimax_agent, rewards = play_one_ttt(seed=seed)
    print_json(
        {
            "environment": "tic_tac_toe",
            "policy": "minimax",
            "seed": seed,
            "agent": minimax_agent,
            "rewards": rewards,
        }
    )


def run_c4(seed, games, iters):
    from mcts_connect4 import run_c4_experiment

    result = run_c4_experiment(n_games=games, base_seed=seed, n_iters=iters)
    print_json({"environment": "connect_four", "policy": "mcts", **result})


def run_wumpus(seed, episodes, max_steps):
    from wumpus_env import run_wumpus_experiment

    result = run_wumpus_experiment(
        n_episodes=episodes,
        base_seed=seed,
        max_steps=max_steps,
    )
    print_json({"environment": "wumpus_world", "policy": "random", **result})


def generate_frames(seed, iters):
    from mcts_connect4 import save_c4_mcts_frames
    from minimax_ttt import save_demo_frames

    ttt_folder = save_demo_frames(seed=seed)
    c4_folder = save_c4_mcts_frames(seed=seed, n_iters=iters, max_frames=10, every_k_steps=1)
    print_json({"tic_tac_toe_frames": ttt_folder, "connect_four_frames": c4_folder})


def build_parser():
    parser = argparse.ArgumentParser(
        description="Run demos and experiments for the game-search project."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    ttt = subparsers.add_parser("ttt", help="Run one Tic-Tac-Toe Minimax game.")
    ttt.add_argument("--seed", type=int, default=42)

    c4 = subparsers.add_parser("c4", help="Evaluate Connect Four MCTS vs random play.")
    c4.add_argument("--seed", type=int, default=0)
    c4.add_argument("--games", type=int, default=30)
    c4.add_argument("--iters", type=int, default=200)

    wumpus = subparsers.add_parser("wumpus", help="Evaluate random play in Wumpus World.")
    wumpus.add_argument("--seed", type=int, default=0)
    wumpus.add_argument("--episodes", type=int, default=100)
    wumpus.add_argument("--max-steps", type=int, default=200)

    frames = subparsers.add_parser("frames", help="Render fresh gameplay frames.")
    frames.add_argument("--seed", type=int, default=42)
    frames.add_argument("--iters", type=int, default=200)

    return parser


def main():
    args = build_parser().parse_args()

    if args.command == "ttt":
        run_ttt(seed=args.seed)
    elif args.command == "c4":
        run_c4(seed=args.seed, games=args.games, iters=args.iters)
    elif args.command == "wumpus":
        run_wumpus(seed=args.seed, episodes=args.episodes, max_steps=args.max_steps)
    elif args.command == "frames":
        generate_frames(seed=args.seed, iters=args.iters)


if __name__ == "__main__":
    main()
