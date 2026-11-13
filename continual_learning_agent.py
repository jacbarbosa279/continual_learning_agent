
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from collections import deque

# ============================================================
# 1. CONFIGURATION
# ============================================================

SEED = 42
GRID_SIZE = 5
ACTIONS = 4

EPISODES_PER_TASK = 300
MAX_STEPS = 60
BATCH_SIZE = 64

GAMMA = 0.95
LEARNING_RATE = 0.001
EPSILON_START = 1.0
EPSILON_END = 0.05
EPSILON_DECAY = 0.995

EWC_LAMBDA = 10.0

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# ============================================================
# 2. TASK DEFINITIONS
# ============================================================

TASKS = [
    {
        "name": "Task 1",
        "goal": (4, 4),
        "obstacles": [(1, 1), (2, 1)]
    },
    {
        "name": "Task 2",
        "goal": (0, 4),
        "obstacles": [(1, 1), (1, 2), (3, 3)]
    },
    {
        "name": "Task 3",
        "goal": (4, 0),
        "obstacles": [(2, 0), (2, 1), (2, 3)]
    }
]

# ============================================================
# 3. GRIDWORLD ENVIRONMENT
# ============================================================

class GridWorld:

    def __init__(self, task_id):
        self.task_id = task_id
        self.task = TASKS[task_id]

        self.goal = self.task["goal"]
        self.obstacles = self.task["obstacles"]

        self.start = (0, 0)
        self.position = self.start

    def reset(self):
        self.position = self.start
        return self.get_state()

    def get_state(self):

        # Agent position: one-hot vector (25)
        agent = np.zeros(GRID_SIZE * GRID_SIZE)

        x, y = self.position
        agent[x * GRID_SIZE + y] = 1

        # Goal position: one-hot vector (25)
        goal = np.zeros(GRID_SIZE * GRID_SIZE)

        gx, gy = self.goal
        goal[gx * GRID_SIZE + gy] = 1

        # Obstacle map: binary vector (25)
        obstacles = np.zeros(GRID_SIZE * GRID_SIZE)

        for ox, oy in self.obstacles:
            obstacles[ox * GRID_SIZE + oy] = 1

        # Task identity: one-hot vector (3)
        task = np.zeros(len(TASKS))
        task[self.task_id] = 1

        return np.concatenate([
            agent, goal, obstacles, task
        ]).astype(np.float32)

    def step(self, action):

        x, y = self.position

        moves = {
            0: (-1, 0),  # Up
            1: (1, 0),   # Down
            2: (0, -1),  # Left
            3: (0, 1)    # Right
        }

        dx, dy = moves[action]

        nx = max(0, min(GRID_SIZE - 1, x + dx))
        ny = max(0, min(GRID_SIZE - 1, y + dy))

        # Prevent movement into obstacles
        if (nx, ny) not in self.obstacles:
            self.position = (nx, ny)

        done = self.position == self.goal

        reward = 10.0 if done else -0.1

        return self.get_state(), reward, done


STATE_SIZE = GRID_SIZE * GRID_SIZE * 3 + len(TASKS)

# ============================================================
# 4. DEEP Q-NETWORK
# ============================================================

class DQN(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(STATE_SIZE, 128),
            nn.ReLU(),

            nn.Linear(128, 128),
            nn.ReLU(),

            nn.Linear(128, ACTIONS)
        )

    def forward(self, state):
        return self.network(state)


# ============================================================
# 5. EXPERIENCE REPLAY
# ============================================================

class ReplayBuffer:

    def __init__(self, capacity=10000):
        self.memory = deque(maxlen=capacity)

    def add(self, transition):
        self.memory.append(transition)

    def sample(self, batch_size):

        batch = random.sample(
            self.memory,
            min(batch_size, len(self.memory))
        )

        states, actions, rewards, next_states, dones = zip(*batch)

        return (
            torch.tensor(np.array(states), dtype=torch.float32),
            torch.tensor(actions, dtype=torch.long),
            torch.tensor(rewards, dtype=torch.float32),
            torch.tensor(np.array(next_states), dtype=torch.float32),
            torch.tensor(dones, dtype=torch.float32)
        )

    def __len__(self):
        return len(self.memory)


# ============================================================
# 6. CONTINUAL LEARNING AGENT
# ============================================================

class ContinualAgent:

    def __init__(self, use_ewc=False):

        self.policy = DQN().to(DEVICE)
        self.target = DQN().to(DEVICE)

        self.target.load_state_dict(
            self.policy.state_dict()
        )

        self.optimizer = optim.Adam(
            self.policy.parameters(),
            lr=LEARNING_RATE
        )

        self.buffer = ReplayBuffer()

        self.use_ewc = use_ewc

        self.epsilon = EPSILON_START

        # Fisher information and previous parameters
        self.ewc_memory = []

        self.loss_function = nn.SmoothL1Loss()

    def act(self, state, training=True):

        if training and random.random() < self.epsilon:
            return random.randrange(ACTIONS)

        state_tensor = torch.tensor(
            state, dtype=torch.float32
        ).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            q_values = self.policy(state_tensor)

        return q_values.argmax().item()

    def remember(self, transition):
        self.buffer.add(transition)

    def ewc_penalty(self):

        if not self.use_ewc or not self.ewc_memory:
            return torch.tensor(0.0, device=DEVICE)

        penalty = torch.tensor(0.0, device=DEVICE)

        for old_params, fisher in self.ewc_memory:

            for name, parameter in self.policy.named_parameters():

                penalty += (
                    fisher[name] *
                    (parameter - old_params[name]).pow(2)
                ).sum()

        return penalty

    def learn(self):

        if len(self.buffer) < BATCH_SIZE:
            return

        states, actions, rewards, next_states, dones = (
            self.buffer.sample(BATCH_SIZE)
        )

        states = states.to(DEVICE)
        actions = actions.to(DEVICE)
        rewards = rewards.to(DEVICE)
        next_states = next_states.to(DEVICE)
        dones = dones.to(DEVICE)

        current_q = self.policy(states).gather(
            1, actions.unsqueeze(1)
        ).squeeze(1)

        with torch.no_grad():

            next_actions = self.policy(next_states).argmax(
                dim=1, keepdim=True
            )

            next_q = self.target(next_states).gather(
                1, next_actions
            ).squeeze(1)

            target_q = rewards + GAMMA * next_q * (1 - dones)

        td_loss = self.loss_function(current_q, target_q)

        loss = td_loss + EWC_LAMBDA * self.ewc_penalty()

        self.optimizer.zero_grad()
        loss.backward()

        nn.utils.clip_grad_norm_(
            self.policy.parameters(), max_norm=10.0
        )

        self.optimizer.step()

    # --------------------------------------------------------
    # Estimate diagonal Fisher information after each task
    # --------------------------------------------------------

    def consolidate_task(self):

        if not self.use_ewc or len(self.buffer) < BATCH_SIZE:
            return

        self.policy.eval()

        fisher = {
            name: torch.zeros_like(parameter)
            for name, parameter in self.policy.named_parameters()
        }

        samples = min(500, len(self.buffer))

        for _ in range(samples):

            batch = self.buffer.sample(1)

            states, actions, rewards, next_states, dones = batch

            states = states.to(DEVICE)
            actions = actions.to(DEVICE)
            rewards = rewards.to(DEVICE)
            next_states = next_states.to(DEVICE)
            dones = dones.to(DEVICE)

            self.policy.zero_grad()

            q_value = self.policy(states).gather(
                1, actions.unsqueeze(1)
            ).squeeze(1)

            with torch.no_grad():

                next_q = self.target(next_states).max(
                    dim=1
                )[0]

                target_q = rewards + GAMMA * next_q * (1 - dones)

            loss = self.loss_function(q_value, target_q)
            loss.backward()

            for name, parameter in self.policy.named_parameters():

                if parameter.grad is not None:
                    fisher[name] += parameter.grad.detach().pow(2)

        for name in fisher:
            fisher[name] /= samples

        old_params = {
            name: parameter.detach().clone()
            for name, parameter in self.policy.named_parameters()
        }

        self.ewc_memory.append((old_params, fisher))

        self.policy.train()

    def update_target(self):
        self.target.load_state_dict(
            self.policy.state_dict()
        )


# ============================================================
# 7. TRAINING
# ============================================================

def train_task(agent, task_id):

    env = GridWorld(task_id)

    episode_rewards = []

    for episode in range(EPISODES_PER_TASK):

        state = env.reset()
        total_reward = 0

        for step in range(MAX_STEPS):

            action = agent.act(state)

            next_state, reward, done = env.step(action)

            agent.remember((
                state,
                action,
                reward,
                next_state,
                done
            ))

            agent.learn()

            state = next_state
            total_reward += reward

            if done:
                break

        episode_rewards.append(total_reward)

        agent.epsilon = max(
            EPSILON_END,
            agent.epsilon * EPSILON_DECAY
        )

        if episode % 20 == 0:
            agent.update_target()

    agent.update_target()
    agent.consolidate_task()

    return episode_rewards


# ============================================================
# 8. EVALUATION
# ============================================================

def evaluate(agent, task_id, episodes=30):

    env = GridWorld(task_id)

    results = []

    for _ in range(episodes):

        state = env.reset()
        total_reward = 0

        for _ in range(MAX_STEPS):

            action = agent.act(state, training=False)

            state, reward, done = env.step(action)

            total_reward += reward

            if done:
                break

        results.append(total_reward)

    return np.mean(results)


# ============================================================
# 9. EXPERIMENT
# ============================================================

def run_experiment(use_ewc):

    agent = ContinualAgent(use_ewc=use_ewc)

    performance = np.zeros(
        (len(TASKS), len(TASKS))
    )

    training_history = {}

    for current_task in range(len(TASKS)):

        print(
            f"\nTraining {TASKS[current_task]['name']} "
            f"| EWC={use_ewc}"
        )

        rewards = train_task(agent, current_task)

        training_history[current_task] = rewards

        # Evaluate all tasks learned so far
        for evaluated_task in range(current_task + 1):

            score = evaluate(agent, evaluated_task)

            performance[current_task, evaluated_task] = score

            print(
                f"Task {evaluated_task + 1}: "
                f"average reward = {score:.2f}"
            )

    return performance, training_history


# ============================================================
# 10. RESULTS AND FORGETTING
# ============================================================

def calculate_forgetting(performance):

    forgetting = []

    for task_id in range(len(TASKS) - 1):

        best_score = np.max(
            performance[task_id:, task_id]
        )

        final_score = performance[-1, task_id]

        forgetting.append(best_score - final_score)

    return forgetting


def plot_results(naive, ewc):

    task_names = [task["name"] for task in TASKS]

    x = np.arange(len(TASKS))

    naive_forgetting = calculate_forgetting(naive)
    ewc_forgetting = calculate_forgetting(ewc)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Final performance on each task
    axes[0].plot(
        task_names,
        naive[-1],
        marker="o",
        label="DQN"
    )

    axes[0].plot(
        task_names,
        ewc[-1],
        marker="o",
        label="DQN + EWC"
    )

    axes[0].set_title("Final performance by task")
    axes[0].set_ylabel("Average reward")
    axes[0].legend()
    axes[0].grid(True)

    # Forgetting
    width = 0.35

    axes[1].bar(
        x[:2] - width / 2,
        naive_forgetting,
        width,
        label="DQN"
    )

    axes[1].bar(
        x[:2] + width / 2,
        ewc_forgetting,
        width,
        label="DQN + EWC"
    )

    axes[1].set_xticks(x[:2])
    axes[1].set_xticklabels(["Task 1", "Task 2"])
    axes[1].set_title("Catastrophic forgetting")
    axes[1].set_ylabel("Performance loss")
    axes[1].legend()
    axes[1].grid(True, axis="y")

    plt.tight_layout()
    plt.savefig("continual_learning_results.png", dpi=150)
    plt.show()


# ============================================================
# 11. MAIN
# ============================================================

if __name__ == "__main__":

    print("Starting Continual Learning Experiment")
    print("Device:", DEVICE)

    print("\nExperiment 1: Standard DQN")

    naive_results, _ = run_experiment(use_ewc=False)

    print("\nExperiment 2: DQN with EWC")

    ewc_results, _ = run_experiment(use_ewc=True)

    print("\nFinal performance matrix")
    print("DQN:\n", naive_results)
    print("DQN + EWC:\n", ewc_results)

    print("\nForgetting - DQN:")
    print(calculate_forgetting(naive_results))

    print("\nForgetting - DQN + EWC:")
    print(calculate_forgetting(ewc_results))

    plot_results(naive_results, ewc_results)

    print("\nExperiment completed.")
