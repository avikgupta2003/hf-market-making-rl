# analysis/learning_dynamics.py
import numpy as np
from typing import Dict, Any
import matplotlib.pyplot as plt
from scipy import stats

def analyze_learning_dynamics(agent, env) -> Dict[str, Any]:
    """Comprehensive analysis of learning dynamics"""
    
    analysis = {}
    
    # 1. Policy convergence analysis
    analysis['policy_convergence'] = analyze_policy_convergence(agent)
    
    # 2. Value function analysis
    analysis['value_function'] = analyze_value_function(agent, env)
    
    # 3. Credit assignment analysis
    analysis['credit_assignment'] = analyze_credit_assignment(agent)
    
    # 4. State visitation analysis
    analysis['state_visitation'] = analyze_state_visitation(agent, env)
    
    # 5. Action preference analysis
    analysis['action_preferences'] = analyze_action_preferences(agent, env)
    
    return analysis

def analyze_policy_convergence(agent) -> Dict[str, Any]:
    """Analyze how policy converges over training"""
    
    # Track policy changes using KL divergence between consecutive episodes
    # (Simplified - in practice you'd store Q-tables at checkpoints)
    
    # Use training history metrics
    convergence_metrics = {
        'reward_convergence': agent.training_history['episode_rewards'],
        'entropy_convergence': agent.training_history['policy_entropy'],
        'q_table_norm': agent.training_history['q_table_changes']
    }
    
    # Calculate convergence point (when reward stabilizes)
    rewards = np.array(agent.training_history['episode_rewards'])
    window = 100
    if len(rewards) > window:
        rolling_mean = np.convolve(rewards, np.ones(window)/window, mode='valid')
        # Find episode where change becomes small
        changes = np.abs(np.diff(rolling_mean))
        convergence_episode = np.argmax(changes < np.std(rewards) * 0.1)
        convergence_metrics['estimated_convergence_episode'] = convergence_episode
    
    return convergence_metrics

def analyze_value_function(agent, env) -> Dict[str, Any]:
    """Analyze learned value function"""
    
    # Extract Q-table and visualize for key states
    q_table = agent.q_table
    
    # Create heatmaps for different time steps
    heatmaps = {}
    
    for t in range(env.time_steps + 1):
        # Extract slice for this time step
        slice_data = np.zeros((env.n_inventory_states, env.n_actions))
        
        for inv in range(env.n_inventory_states):
            state_idx = inv * (env.time_steps + 1) + t
            if state_idx < len(q_table):
                slice_data[inv, :] = q_table[state_idx, :]
        
        heatmaps[f'time_{t}'] = slice_data
    
    # Analyze value function shape
    # Are values monotonic? Convex? etc.
    
    return {
        'q_table': q_table,
        'heatmaps': heatmaps,
        'max_q_values': np.max(q_table, axis=1),
        'state_value_std': np.std(q_table, axis=1)
    }

def analyze_credit_assignment(agent) -> Dict[str, Any]:
    """Analyze how credit is assigned through episodes"""
    
    # This would require tracking temporal difference errors
    # For now, return placeholder analysis
    
    return {
        'td_error_distribution': 'Requires tracking during training',
        'terminal_reward_influence': 'Requires ablation study'
    }

def analyze_state_visitation(agent, env) -> Dict[str, Any]:
    """Analyze which states are visited during learning"""
    
    visit_counts = agent.state_visit_counts
    n_states = len(visit_counts)
    
    # Reshape into inventory × time matrix
    visits_matrix = np.zeros((env.n_inventory_states, env.time_steps + 1))
    
    for inv in range(env.n_inventory_states):
        for t in range(env.time_steps + 1):
            state_idx = inv * (env.time_steps + 1) + t
            if state_idx < n_states:
                visits_matrix[inv, t] = visit_counts[state_idx]
    
    # Calculate statistics
    total_visits = np.sum(visit_counts)
    visit_proportions = visit_counts / total_visits if total_visits > 0 else visit_counts
    
    return {
        'visits_matrix': visits_matrix,
        'total_visits': total_visits,
        'most_visited_states': np.argsort(-visit_counts)[:10],
        'visit_entropy': stats.entropy(visit_proportions[visit_proportions > 0]),
        'coverage': np.sum(visit_counts > 0) / n_states
    }

def analyze_action_preferences(agent, env) -> Dict[str, Any]:
    """Analyze action preferences in different states"""
    
    # Get policy from Q-table
    policy = agent.get_policy()
    
    # Convert to (bid_offset, ask_offset) format
    action_preferences = {}
    
    for inv in range(env.n_inventory_states):
        for t in range(env.time_steps + 1):
            state_idx = inv * (env.time_steps + 1) + t
            if state_idx < len(policy):
                action_idx = policy[state_idx]
                action = env.action_space.idx_to_action[action_idx]
                action_preferences[(inv, t)] = action
    
    # Analyze patterns
    # Do actions vary systematically with inventory/time?
    
    return {
        'policy_map': action_preferences,
        'action_frequencies': np.bincount(policy, minlength=env.n_actions),
        'state_action_matrix': agent.state_action_counts
    }