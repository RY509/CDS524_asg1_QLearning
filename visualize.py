# visualize.py
import sys
import time
import pygame

from gridworld import GridWorld
from qlearning_agent import QLearningAgent


CELL_SIZE = 80
MARGIN_TOP = 80

# Coloring
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
GRAY = (180, 180, 180)
DARK_GRAY = (80, 80, 80)
GREEN = (80, 200, 120)
RED = (220, 80, 80)
BLUE = (80, 140, 220)
YELLOW = (240, 220, 90)


def draw_grid(screen, env: GridWorld, font, episode_text: str, status_text: str, total_reward: int):
    screen.fill(WHITE)

    # Info panel text
    title_surf = font.render("CDS524 Assignment 1 - Grid World Q-Learning", True, BLACK)
    ep_surf = font.render(episode_text, True, BLACK)
    status_surf = font.render(status_text, True, BLACK)
    reward_surf = font.render(f"Reward: {total_reward}", True, BLACK)

    screen.blit(title_surf, (10, 10))
    screen.blit(ep_surf, (10, 35))
    screen.blit(status_surf, (250, 35))
    screen.blit(reward_surf, (500, 35))

    # Draw cells
    for r in range(env.rows):
        for c in range(env.cols):
            x = c * CELL_SIZE
            y = MARGIN_TOP + r * CELL_SIZE
            rect = pygame.Rect(x, y, CELL_SIZE, CELL_SIZE)

            pos = (r, c)

            # Fill colors by cell type
            color = WHITE
            if pos in env.obstacles:
                color = DARK_GRAY
            elif pos in env.traps:
                color = RED
            elif pos == env.goal_state:
                color = GREEN
            elif pos == env.start_state:
                color = YELLOW

            pygame.draw.rect(screen, color, rect)
            pygame.draw.rect(screen, BLACK, rect, 1)

            # Labels
            label = None
            if pos == env.start_state:
                label = "S"
            elif pos == env.goal_state:
                label = "G"
            elif pos in env.obstacles:
                label = "X"
            elif pos in env.traps:
                label = "T"

            if label:
                text_surf = font.render(label, True, BLACK)
                text_rect = text_surf.get_rect(center=rect.center)
                screen.blit(text_surf, text_rect)

    # Draw agent
    ar, ac = env.agent_state
    agent_x = ac * CELL_SIZE + CELL_SIZE // 2
    agent_y = MARGIN_TOP + ar * CELL_SIZE + CELL_SIZE // 2
    pygame.draw.circle(screen, BLUE, (agent_x, agent_y), CELL_SIZE // 4)

    pygame.display.flip()


def run_demo():
    pygame.init()
    font = pygame.font.SysFont("arial", 16)

    env = GridWorld(rows=6, cols=6)
    agent = QLearningAgent(
        state_size=env.get_state_space_size(),
        action_size=env.get_action_space_size()
    )

    # Load trained Q-table
    try:
        agent.load_q_table("q_table.npy")
    except FileNotFoundError:
        print("q_table.npy not found. Please run train.py first.")
        pygame.quit()
        sys.exit()

    width = env.cols * CELL_SIZE
    height = MARGIN_TOP + env.rows * CELL_SIZE
    screen = pygame.display.set_mode((width, height))
    pygame.display.set_caption("Grid World Q-Learning Demo")

    clock = pygame.time.Clock()

    demo_epsilons = [1.0, 0.2, 0.05]  # early -> mid -> late
    episodes_to_show = len(demo_epsilons)
    max_steps = 50

    for ep in range(1, episodes_to_show + 1):
        # Set epsilon for this demo episode
        agent.epsilon = demo_epsilons[ep - 1]

        state = env.reset()
        total_reward = 0
        status = "Running"
        done = False

        for step in range(max_steps):
            # Handle quit events
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    sys.exit()

            state_idx = env.state_to_index(state)

            action = agent.choose_action(state_idx)

            next_state, reward, done = env.step(action)

            total_reward += reward
            state = next_state

            if done:
                if state == env.goal_state:
                    status = "Reached Goal √"
                elif state in env.traps:
                    status = "Hit Trap X"
                else:
                    status = "Done"
            else:
                status = "Running"

            # Update on-screen text to include epsilon and step
            episode_text = f"Demo Episode: {ep}/{episodes_to_show} (ε={agent.epsilon:.2f})"
            draw_grid(
                screen,
                env,
                font,
                episode_text=episode_text,
                status_text=status,
                total_reward=total_reward
            )

            time.sleep(0.20)  # slow down for visibility
            clock.tick(60)

            if done:
                break

        time.sleep(1.0)  # pause between demo episodes

    # Keep window open until user closes it
    waiting = True
    while waiting:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                waiting = False

        draw_grid(
            screen,
            env,
            font,
            episode_text="Demo Finished (close window to exit)",
            status_text="",
            total_reward=0
        )
        clock.tick(30)

    pygame.quit()


if __name__ == "__main__":
    run_demo()