# agents/q_learning_mm.py
import numpy as np
from typing import Dict, Tuple, List
import matplotlib.pyplot as plt
from collections import defaultdict

class QLearningMarketMaker:
    """Q-Learning agent for market making"""
    
    def __init__(self,
                 env,
                 learning_rate: float = 0.1,
                 discount_factor: float = 0.99,
                 initial_epsilon: float = 1.0,
                 epsilon_decay: float = 0.9995,
                 min_epsilon: float = 0.01,
                 risk_aversion: float = 0.1):
        
        self.env = env
        self.lr = learning_rate
        self.gamma = discount_factor
        self.epsilon = initial_epsilon
        self.epsilon_decay = epsilon_decay
        self.min_epsilon = min_epsilon
        self.r = risk_aversion
        
        # Q-table: state_idx -> action_idx -> Q-value
        n_states = env.n_inventory_states * (env.time_steps + 1) + 1  # +1 for terminal
        n_actions = env.n_actions
        self.q_table = np.zeros((n_states, n_actions))
        
        # For tracking learning dynamics
        self.training_history = {
            'episode_rewards': [],
            'episode_inventories': [],
            'epsilon_values': [],
            'q_table_changes': [],
            'policy_entropy': []
        }
        
        # For detailed analysis
        self.state_visit_counts = np.zeros(n_states)
        self.state_action_counts = np.zeros((n_states, n_actions))
    
    def choose_action(self, state_idx: int, training: bool = True) -> int:
        """ε-greedy action selection"""
        if training and np.random.random() < self.epsilon:
            # Explore
            return np.random.randint(self.env.n_actions)
        else:
            # Exploit: choose best action
            q_values = self.q_table[state_idx]
            max_q = np.max(q_values)
            # In case of multiple actions with same Q-value
            best_actions = np.where(q_values == max_q)[0]
            return np.random.choice(best_actions)
    
    def update(self, state: int, action: int, reward: float, next_state: int, done: bool):
        """Q-learning update"""
        if done:
            # Terminal state: use CARA utility
            terminal_reward = self.env._calculate_terminal_reward(r=self.r)
            target = terminal_reward
        else:
            # Bellman equation
            next_max = np.max(self.q_table[next_state])
            target = reward + self.gamma * next_max
        
        # Q-learning update
        current_q = self.q_table[state, action]
        self.q_table[state, action] = current_q + self.lr * (target - current_q)
        
        # Track for analysis
        self.state_visit_counts[state] += 1
        self.state_action_counts[state, action] += 1
    
    def train_episode(self) -> Dict[str, float]:
        """Train for one episode"""
        state = self.env.reset()
        total_reward = 0.0
        done = False
        
        states_visited = []
        actions_taken = []
        rewards_received = []
        
        while not done:
            action = self.choose_action(state)
            next_state, reward, done, info = self.env.step(action)
            
            self.update(state, action, reward, next_state, done)
            
            states_visited.append(state)
            actions_taken.append(action)
            rewards_received.append(reward)
            
            state = next_state
            total_reward += reward
        
        # Liquidate at end
        liquidation_pnl = self.env.liquidate_inventory()
        
        # Update epsilon
        self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)
        
        # Record learning dynamics
        episode_stats = self._record_episode_stats(
            total_reward, states_visited, actions_taken, rewards_received
        )
        
        return episode_stats
    
    def _record_episode_stats(self, total_reward, states, actions, rewards):
        """Record detailed statistics for learning dynamics analysis"""
        # Calculate policy entropy for visited states
        entropy_sum = 0
        for state in set(states):
            if state < len(self.q_table):
                probs = self._get_action_probabilities(state)
                entropy = -np.sum(probs * np.log(probs + 1e-10))
                entropy_sum += entropy
        
        # Track Q-table change (Frobenius norm)
        q_change = np.linalg.norm(self.q_table)
        
        self.training_history['episode_rewards'].append(total_reward)
        self.training_history['episode_inventories'].append(self.env.inventory_history[-1])
        self.training_history['epsilon_values'].append(self.epsilon)
        self.training_history['q_table_changes'].append(q_change)
        self.training_history['policy_entropy'].append(entropy_sum / max(len(set(states)), 1))
        
        return {
            'total_reward': total_reward,
            'final_inventory': self.env.inventory_history[-1],
            'states_visited': len(set(states)),
            'avg_entropy': entropy_sum / max(len(set(states)), 1)
        }
    
    def _get_action_probabilities(self, state: int) -> np.ndarray:
        """Convert Q-values to action probabilities using softmax"""
        q_values = self.q_table[state]
        # Use Boltzmann exploration probabilities
        temperature = max(self.epsilon, 0.1)  # Temperature based on epsilon
        exp_q = np.exp(q_values / temperature)
        return exp_q / np.sum(exp_q)
    
    def get_policy(self) -> np.ndarray:
        """Get deterministic policy from Q-table"""
        policy = np.argmax(self.q_table, axis=1)
        return policy
    
    def plot_learning_curve(self, window: int = 100):
        """Plot training progress"""
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        
        # Smoothed rewards
        rewards = self.training_history['episode_rewards']
        smoothed = np.convolve(rewards, np.ones(window)/window, mode='valid')
        
        axes[0, 0].plot(smoothed)
        axes[0, 0].set_title('Smoothed Episode Rewards')
        axes[0, 0].set_xlabel('Episode')
        axes[0, 0].set_ylabel('Reward')
        
        # Epsilon decay
        axes[0, 1].plot(self.training_history['epsilon_values'])
        axes[0, 1].set_title('Epsilon Decay')
        axes[0, 1].set_xlabel('Episode')
        axes[0, 1].set_ylabel('Epsilon')
        
        # Q-table changes
        axes[0, 2].plot(self.training_history['q_table_changes'])
        axes[0, 2].set_title('Q-table Norm (Change Magnitude)')
        axes[0, 2].set_xlabel('Episode')
        axes[0, 2].set_ylabel('Frobenius Norm')
        
        # Policy entropy
        axes[1, 0].plot(self.training_history['policy_entropy'])
        axes[1, 0].set_title('Policy Entropy')
        axes[1, 0].set_xlabel('Episode')
        axes[1, 0].set_ylabel('Average Entropy')
        
        # Final inventory distribution
        axes[1, 1].hist(self.training_history['episode_inventories'], bins=50)
        axes[1, 1].set_title('Final Inventory Distribution')
        axes[1, 1].set_xlabel('Inventory')
        axes[1, 1].set_ylabel('Frequency')
        
        # State visitation heatmap
        visitation_matrix = np.zeros((self.env.n_inventory_states, self.env.time_steps + 1))
        for i in range(self.env.n_inventory_states):
            for j in range(self.env.time_steps + 1):
                state_idx = i * (self.env.time_steps + 1) + j
                visitation_matrix[i, j] = self.state_visit_counts[state_idx]
        
        im = axes[1, 2].imshow(np.log1p(visitation_matrix), aspect='auto', cmap='viridis')
        axes[1, 2].set_title('State Visitation (log scale)')
        axes[1, 2].set_xlabel('Time Steps Remaining')
        axes[1, 2].set_ylabel('Inventory State')
        plt.colorbar(im, ax=axes[1, 2])
        
        plt.tight_layout()
        return fig