# gridworld.py
from typing import Tuple, List, Set


class GridWorld:
    """
    Grid World environment for Q-learning.
    Legend:
      S = Start
      G = Goal
      X = Obstacle (blocked)
      T = Trap
      . = Empty cell
    """

    # Action mapping
    # 0 = Up, 1 = Down, 2 = Left, 3 = Right
    ACTIONS = {
        0: (-1, 0),
        1: (1, 0),
        2: (0, -1),
        3: (0, 1),
    }

    def __init__(self, rows: int = 6, cols: int = 6):
        self.rows = rows
        self.cols = cols

        # Fixed map (easy to explain in report)
        self.start_state = (0, 0)
        self.goal_state = (5, 5)

        self.obstacles: Set[Tuple[int, int]] = {
            (1, 1), (1, 2), (2, 1), (3, 3), (4, 3)
        }

        self.traps: Set[Tuple[int, int]] = {
            (0, 4), (3, 1), (4, 5)
        }

        self.agent_state = self.start_state

        # Rewards (easy to justify in report)
        self.reward_goal = 100
        self.reward_trap = -20
        self.reward_invalid = -5
        self.reward_step = -1

    def reset(self) -> Tuple[int, int]:
        """Reset agent to start state and return initial state."""
        self.agent_state = self.start_state
        return self.agent_state

    def get_state_space_size(self) -> int:
        return self.rows * self.cols

    def get_action_space_size(self) -> int:
        return 4  # up/down/left/right

    def state_to_index(self, state: Tuple[int, int]) -> int:
        r, c = state
        return r * self.cols + c

    def index_to_state(self, index: int) -> Tuple[int, int]:
        return index // self.cols, index % self.cols

    def is_valid_cell(self, state: Tuple[int, int]) -> bool:
        r, c = state
        if r < 0 or r >= self.rows or c < 0 or c >= self.cols:
            return False
        if state in self.obstacles:
            return False
        return True

    def is_terminal(self, state: Tuple[int, int]) -> bool:
        return state == self.goal_state or state in self.traps

    def step(self, action: int):
        """
        Apply action and return:
        next_state, reward, done
        """
        if action not in self.ACTIONS:
            raise ValueError(f"Invalid action: {action}")

        current_r, current_c = self.agent_state
        dr, dc = self.ACTIONS[action]
        next_state = (current_r + dr, current_c + dc)

        # Invalid move (wall or obstacle): stay in place + penalty
        if not self.is_valid_cell(next_state):
            return self.agent_state, self.reward_invalid, False

        # Valid move
        self.agent_state = next_state

        # Check terminal states
        if self.agent_state == self.goal_state:
            return self.agent_state, self.reward_goal, True

        if self.agent_state in self.traps:
            return self.agent_state, self.reward_trap, True

        # Normal move
        return self.agent_state, self.reward_step, False

    def render_ascii(self, agent_state: Tuple[int, int] = None) -> str:
        """
        Simple terminal rendering (useful for debugging before Pygame).
        """
        if agent_state is None:
            agent_state = self.agent_state

        grid_lines: List[str] = []
        for r in range(self.rows):
            row_cells = []
            for c in range(self.cols):
                pos = (r, c)
                if pos == agent_state:
                    row_cells.append("A")
                elif pos == self.start_state:
                    row_cells.append("S")
                elif pos == self.goal_state:
                    row_cells.append("G")
                elif pos in self.obstacles:
                    row_cells.append("X")
                elif pos in self.traps:
                    row_cells.append("T")
                else:
                    row_cells.append(".")
            grid_lines.append(" ".join(row_cells))
        return "\n".join(grid_lines)