# qlearning_agent.py
import random
from typing import List
import numpy as np


class QLearningAgent:
    def __init__(
        self,
        state_size: int,
        action_size: int,
        alpha: float = 0.1,       # learning rate
        gamma: float = 0.9,       # discount factor
        epsilon: float = 1.0,     # exploration rate
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.995,
        seed: int = 42
    ):
        random.seed(seed)
        np.random.seed(seed)

        self.state_size = state_size
        self.action_size = action_size

        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

        # Q-table: rows = states, cols = actions
        self.q_table = np.zeros((state_size, action_size), dtype=np.float64)

    def choose_action(self, state_index: int) -> int:
        """
        Epsilon-greedy action selection.
        """
        if random.random() < self.epsilon:
            return random.randint(0, self.action_size - 1)
        return int(np.argmax(self.q_table[state_index]))

    def choose_greedy_action(self, state_index: int) -> int:
        """
        Pure exploitation (for demo after training).
        """
        return int(np.argmax(self.q_table[state_index]))

    def update(
        self,
        state_index: int,
        action: int,
        reward: float,
        next_state_index: int,
        done: bool
    ):
        """
        Q-learning update:
        Q(s, a) = Q(s, a) + alpha * [reward + gamma * max(Q(s', .)) - Q(s, a)]
        """
        current_q = self.q_table[state_index, action]

        if done:
            target = reward
        else:
            target = reward + self.gamma * np.max(self.q_table[next_state_index])

        self.q_table[state_index, action] = current_q + self.alpha * (target - current_q)

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def save_q_table(self, path: str = "q_table.npy"):
        np.save(path, self.q_table)

    def load_q_table(self, path: str = "q_table.npy"):
        self.q_table = np.load(path)