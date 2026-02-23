import os
import numpy as np
import imageio.v2 as imageio
from pettingzoo.classic import tictactoe_v3
from functools import lru_cache


# The agents in the loop are take turns, design the minimax search tree algorithm to contruct the minimax tree
def obs_to_board(obs_3x3x2):
    obs = np.array(obs_3x3x2)
    board = np.zeros((3, 3), dtype=int)
    board[obs[:, :, 0] == 1] = 1      # jugador actual
    board[obs[:, :, 1] == 1] = -1     # oponente
    return board

def board_key(board):
    return tuple(board.flatten().tolist())

def check_winner(board):
    lines = []
    lines.extend(list(board))                  # filas
    lines.extend(list(board.T))                # columnas
    lines.append(np.diag(board))               # diagonal
    lines.append(np.diag(np.fliplr(board)))    # anti-diagonal

    for line in lines:
        s = int(np.sum(line))
        if s == 3:
            return 1
        if s == -3:
            return -1
    return 0

def is_full(board):
    return not (board == 0).any()

def is_terminal(board):
    return check_winner(board) != 0 or is_full(board)

def legal_actions_from_board(board):
    flat = board.flatten()
    return [i for i, v in enumerate(flat) if v == 0]

def apply_action(board, action, player):
    r, c = divmod(action, 3)
    newb = board.copy()
    newb[r, c] = player
    return newb
@lru_cache(None)
def minimax_value(bkey, player):
    board = np.array(bkey, dtype=int).reshape(3, 3)

    w = check_winner(board)
    if w != 0:
        return w
    if is_full(board):
        return 0

    actions = legal_actions_from_board(board)

    if player == 1:  # max
        best = -999
        for a in actions:
            child = apply_action(board, a, 1)
            best = max(best, minimax_value(board_key(child), -1))
        return best
    else:  # min
        best = 999
        for a in actions:
            child = apply_action(board, a, -1)
            best = min(best, minimax_value(board_key(child), 1))
        return best

def minimax_policy(board):
    actions = legal_actions_from_board(board)
    best_a = None
    best_v = -999
    for a in actions:
        child = apply_action(board, a, 1)
        v = minimax_value(board_key(child), -1)
        if v > best_v:
            best_v = v
            best_a = a
    return best_a

def play_one_ttt(seed=0, minimax_agent=None):
    env = tictactoe_v3.env(render_mode=None)
    env.reset(seed=seed)
    minimax_value.cache_clear()

    # Si no especificas, que minimax sea el primer agente que aparezca
    if minimax_agent is None:
        minimax_agent = env.agents[0]

    final_rewards = {a: 0 for a in env.agents}

    for agent in env.agent_iter():
        obs, reward, termination, truncation, info = env.last()
        final_rewards[agent] = reward

        if termination or truncation:
            action = None
        else:
            legal = np.where(obs["action_mask"] == 1)[0]

            if agent == minimax_agent:
                board = obs_to_board(obs["observation"])
                action = minimax_policy(board)

                # safety: por si algo raro, cae a legal random
                if action not in legal:
                    action = int(np.random.choice(legal))
            else:
                action = int(np.random.choice(legal))

        env.step(action)

    env.close()
    return minimax_agent, final_rewards

def save_demo_frames(folder="assets/ttt_demo", seed=42, minimax_agent=None,
                     max_steps=200, max_frames=6, every_k_steps=2):
    import os
    import imageio.v2 as imageio

    os.makedirs(folder, exist_ok=True)

    env = tictactoe_v3.env(render_mode="rgb_array")
    env.reset(seed=seed)
    minimax_value.cache_clear()

    frames = []
    step = 0

    try:
        for agent in env.agent_iter():
            obs, reward, termination, truncation, info = env.last()

            if step % every_k_steps == 0 and len(frames) < max_frames:
                fr = env.render()
                if fr is not None:
                    frames.append((step, agent, fr))

            if termination or truncation:
                action = None
            else:
                legal = np.where(obs["action_mask"] == 1)[0]
                if minimax_agent is None:
                    minimax_agent = env.agents[0]

                if agent == minimax_agent:
                    board = obs_to_board(obs["observation"])
                    action = minimax_policy(board)
                    if action not in legal:
                        action = int(np.random.choice(legal))
                else:
                    action = int(np.random.choice(legal))

            env.step(action)
            step += 1
            if step >= max_steps:
                break
    finally:
        env.close()

    for i, (st, ag, fr) in enumerate(frames):
        path = os.path.join(folder, f"frame_{i:02d}_step_{st}_agent_{ag}.png")
        imageio.imwrite(path, fr)

    return folder
