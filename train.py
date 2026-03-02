# train.py
from gridworld import GridWorld
from qlearning_agent import QLearningAgent


def train_agent(
    episodes: int = 2000,
    max_steps_per_episode: int = 100,
    print_every: int = 100
):
    env = GridWorld(rows=6, cols=6)

    agent = QLearningAgent(
        state_size=env.get_state_space_size(),
        action_size=env.get_action_space_size(),
        alpha=0.1,
        gamma=0.9,
        epsilon=1.0,
        epsilon_min=0.05,
        epsilon_decay=0.995
    )

    rewards_per_episode = []
    success_count = 0

    for episode in range(1, episodes + 1):
        state = env.reset()
        state_idx = env.state_to_index(state)

        total_reward = 0
        done = False

        for _ in range(max_steps_per_episode):
            action = agent.choose_action(state_idx)
            next_state, reward, done = env.step(action)
            next_state_idx = env.state_to_index(next_state)

            agent.update(state_idx, action, reward, next_state_idx, done)

            state_idx = next_state_idx
            total_reward += reward

            if done:
                if next_state == env.goal_state:
                    success_count += 1
                break

        agent.decay_epsilon()
        rewards_per_episode.append(total_reward)

        if episode % print_every == 0:
            recent = rewards_per_episode[-print_every:]
            avg_reward = sum(recent) / len(recent)
            success_rate = success_count / episode * 100
            print(
                f"Episode {episode}/{episodes} | "
                f"AvgReward(last {print_every})={avg_reward:.2f} | "
                f"Epsilon={agent.epsilon:.3f} | "
                f"SuccessRate={success_rate:.1f}%"
            )

    # Save Q-table for visualization
    agent.save_q_table("q_table.npy")
    print("\nTraining complete. Q-table saved to q_table.npy")

    return env, agent, rewards_per_episode


if __name__ == "__main__":
    train_agent()