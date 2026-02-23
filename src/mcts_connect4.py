from pettingzoo.classic import connect_four_v3
import math
import numpy as np
def test_env():
    env = connect_four_v3.env(render_mode="human")
    env.reset(seed=42)

    for agent in env.agent_iter():
        observation, reward, termination, truncation, info = env.last()

        if termination or truncation:
            action = None
        else:
            mask = observation["action_mask"]
            # this is where you would insert your policy
            action = env.action_space(agent).sample(mask)

        env.step(action)
    env.close()

def obs_to_board(_obs):
    obs = np.array(_obs)
    board = np.zeros((6, 7), dtype=int)
    board[obs[:, :, 0] == 1] = 1      # jugador actual
    board[obs[:, :, 1] == 1] = -1     # oponente
    return board
def apply_action(board, action_col, player):
    newb = board.copy()
    for r in range (5,-1,-1):
        if newb[r,action_col] == 0:
            newb[r, action_col] = player
            break
    return newb
def check_winner(board):
    R, C = board.shape
    directions = [(0, 1), (1, 0), (1, 1), (-1, 1)]
    for r in range(R):
        for c in range(C):
            player = board[r,c]
            if player == 0:
                continue
            for dr, dc in directions:
                end_r = r+3*dr
                end_c = c+3*dc
                if 0 <= end_r < R and 0 <= end_c < C:
                    if (
                        player == board[r+1*dr,c + 1*dc] and 
                        player == board[r+2*dr, c+2*dc] and 
                        player == board[r+3*dr, c + 3*dc]
                    ): 
                        return player
    return 0    

def legal_actions_from_board(board):
    _, C = board.shape
    legal = []
    for c in range(C):
        if board[0, c] == 0:
            legal.append(c)
    return legal
def is_terminal(board):
    return check_winner(board) != 0 or len(legal_actions_from_board(board)) == 0

class Node:
    def __init__(
        self, board, player_to_move, parent=None, action=None
    ):
        self.board = board
        self.player_to_move = player_to_move
        self.parent = parent
        self.action = action
        self.children = {}
        self.value = 0.0
        self.visits = 0
        self.untried_actions = legal_actions_from_board(board)
    def is_fully_expanded(self):
        return len(self.untried_actions) == 0
    def is_terminal(self):
        return is_terminal(self.board)
    def best_child(self, c=1.41):
        # UCB1: prioriza hijos no visitados
        parent_visits = self.visits + 1  # evita log(0)
        def score(child):
            if child.visits == 0:
                return float("inf")
            exploit = child.value / child.visits
            explore = c * math.sqrt(math.log(parent_visits) / child.visits)
            return exploit + explore
        return max(self.children.values(), key=score)
class MCTS:
    def __init__(self, n_iters, c=1.41):
        self.n_iters = n_iters
        self.c = c
    def search(self, root):
        for _ in range(self.n_iters):
            node = self._select(root)
            result = self._rollout(node, root_player=1)
            self._backprop(node, result)
        if len(root.children) == 0:
            return np.random.choice(legal_actions_from_board(root.board))
        best_action = max(root.children.items(), key=lambda kv: kv[1].visits)[0]
        return best_action
    def _select(self, node):
        while not node.is_terminal():
            if not node.is_fully_expanded():
                return self._expand(node)
            else:
                node = node.best_child(self.c)
        return node
    def _expand(self, node):
        action = node.untried_actions.pop()
        new_board = apply_action(node.board, action, node.player_to_move)
        child_node = Node(
            board=new_board,
            player_to_move=-node.player_to_move,
            parent=node,
            action=action
        )
        node.children[action] = child_node
        return child_node
    def _rollout(self, node, root_player=1):
        board = node.board.copy()
        player = node.player_to_move
        while not is_terminal(board):
            legal_actions = legal_actions_from_board(board)
            action = np.random.choice(legal_actions)
            board = apply_action(board, action, player)
            player = -player
        winner = check_winner(board)
        if winner == root_player:
            return 1
        elif winner == -root_player:
            return -1
        else:
            return 0
    def _backprop(self, node, result):
        while node is not None:
            node.visits += 1
            node.value += result
            node = node.parent

def mcts_policy(obs_3d, mcts):
    # obs_3d debe ser observation["observation"] (6x7x2)
    board = obs_to_board(obs_3d)
    root = Node(board, player_to_move=1)
    return mcts.search(root)

def play_one_c4(seed=0, n_iters=200, mcts_agent=None, render=False):
    env = connect_four_v3.env(render_mode="human" if render else None)
    env.reset(seed=seed)

    rewards = {agent: 0 for agent in env.agents}
    mcts = MCTS(n_iters=n_iters)

    if mcts_agent is None:
        mcts_agent = env.agents[0]

    for agent in env.agent_iter():
        observation, reward, termination, truncation, info = env.last()
        rewards[agent] = reward

        if termination or truncation:
            action = None
        else:
            legal = np.where(observation["action_mask"] == 1)[0]

            if agent == mcts_agent:
                action = mcts_policy(observation["observation"], mcts)
                if action not in legal:
                    action = int(np.random.choice(legal))
            else:
                action = int(np.random.choice(legal))

        env.step(action)

    env.close()
    return mcts_agent, rewards

def run_c4_experiment(n_games=30, base_seed=0, n_iters=200):
    wins = losses = draws = 0
    for i in range(n_games):
        m_agent, rewards = play_one_c4(seed=base_seed + i, n_iters=n_iters, render=False)
        r = rewards[m_agent]
        if r > 0:
            wins += 1
        elif r < 0:
            losses += 1
        else:
            draws += 1

    return {
        "games": n_games,
        "iters": n_iters,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "win_rate": wins / n_games,
    }


def save_c4_mcts_frames(
    folder="assets/c4_mcts_demo",
    seed=42,
    n_iters=200,
    mcts_agent=None,
    max_steps=200,
    max_frames=8,
    every_k_steps=2
):
    import os
    import imageio.v2 as imageio

    os.makedirs(folder, exist_ok=True)

    env = connect_four_v3.env(render_mode="rgb_array")
    env.reset(seed=seed)

    if mcts_agent is None:
        mcts_agent = env.agents[0]

    mcts = MCTS(n_iters=n_iters)

    frames = []
    step = 0

    try:
        for agent in env.agent_iter():
            obs, reward, termination, truncation, info = env.last()

            # Guardar frame cada k pasos
            if step % every_k_steps == 0 and len(frames) < max_frames:
                frame = env.render()
                if frame is not None:
                    frames.append((step, agent, frame))

            if termination or truncation:
                action = None
            else:
                legal = np.where(obs["action_mask"] == 1)[0]

                if agent == mcts_agent:
                    action = mcts_policy(obs["observation"], mcts)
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

    # Guardar imágenes
    for i, (st, ag, fr) in enumerate(frames):
        path = os.path.join(folder, f"frame_{i:02d}_step_{st}_agent_{ag}.png")
        imageio.imwrite(path, fr)

    return folder