# main.py
import numpy as np
import yaml
from typing import Dict, Any
import pickle
import matplotlib.pyplot as plt

from environment.lob_simulator import PoissonLOB
from environment.market_maker_env import MarketMakerEnv
from agents.q_learning_mm import QLearningMarketMaker
from agents.baseline_agents import ZeroTickAgent, RandomAgent, AvellanedaStoikovAgent
from analysis.learning_dynamics import analyze_learning_dynamics
from analysis.visualization import plot_comparison_results

def load_config(config_path: str) -> Dict[str, Any]:
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config

def run_experiment(config: Dict[str, Any], experiment_name: str):
    """Run complete experiment with given configuration"""
    
    print(f"Running experiment: {experiment_name}")
    
    # Initialize environment
    lob = PoissonLOB(
        tick_size=config['environment']['tick_size'],
        initial_price=config['environment']['initial_price']
    )
    
    env = MarketMakerEnv(
        lob=lob,
        tick_size=config['environment']['tick_size'],
        trading_period=config['environment']['trading_period'],
        time_steps=config['environment']['time_steps'],
        order_size=config['environment']['order_size']
    )
    
    # Initialize agents
    agents = {}
    
    # Q-learning agent
    agents['QLearning'] = QLearningMarketMaker(
        env=env,
        learning_rate=config['q_learning']['learning_rate'],
        discount_factor=config['q_learning']['discount_factor'],
        initial_epsilon=config['q_learning']['initial_epsilon'],
        epsilon_decay=config['q_learning']['epsilon_decay'],
        min_epsilon=config['q_learning']['min_epsilon'],
        risk_aversion=config['q_learning']['risk_aversion']
    )
    
    # Baseline agents
    agents['ZeroTick'] = ZeroTickAgent(env)
    agents['Random'] = RandomAgent(env)
    agents['AvellanedaStoikov'] = AvellanedaStoikovAgent(
        env,
        gamma=config['avellaneda_stoikov']['gamma'],
        sigma=config['avellaneda_stoikov']['sigma'],
        kappa=config['avellaneda_stoikov']['kappa']
    )
    
    # Training phase (for Q-learning)
    print("Training Q-learning agent...")
    training_results = {}
    
    n_episodes = config['training']['n_episodes']
    for episode in range(n_episodes):
        if episode % 1000 == 0:
            print(f"Episode {episode}/{n_episodes}")
        
        stats = agents['QLearning'].train_episode()
        training_results[episode] = stats
    
    # Evaluation phase (all agents)
    print("Evaluating all agents...")
    evaluation_results = {}
    
    n_eval_episodes = config['evaluation']['n_episodes']
    
    for agent_name, agent in agents.items():
        print(f"  Evaluating {agent_name}...")
        agent_results = []
        
        for ep in range(n_eval_episodes):
            state = env.reset()
            done = False
            total_reward = 0.0
            
            while not done:
                if agent_name == 'QLearning':
                    action = agent.choose_action(state, training=False)
                else:
                    action = agent.choose_action(state)
                
                next_state, reward, done, info = env.step(action)
                total_reward += reward
                state = next_state
            
            # Liquidate
            liquidation_pnl = env.liquidate_inventory()
            total_reward += liquidation_pnl
            
            agent_results.append({
                'total_reward': total_reward,
                'final_inventory': env.inventory_history[-1],
                'cash': env.cash,
                'inventory_history': env.inventory_history.copy(),
                'cash_history': env.cash_history.copy()
            })
        
        evaluation_results[agent_name] = agent_results
    
    # Analyze learning dynamics
    print("Analyzing learning dynamics...")
    dynamics_analysis = analyze_learning_dynamics(agents['QLearning'], env)
    
    return {
        'agents': agents,
        'training_results': training_results,
        'evaluation_results': evaluation_results,
        'dynamics_analysis': dynamics_analysis,
        'config': config
    }

def sensitivity_analysis(config: Dict[str, Any], param_name: str, values: list):
    """Run sensitivity analysis for a parameter"""
    results = {}
    
    for value in values:
        config_copy = config.copy()
        
        # Update parameter based on nested structure
        if param_name in config['q_learning']:
            config_copy['q_learning'][param_name] = value
            exp_name = f"{param_name}_{value}"
        elif param_name in config['environment']:
            config_copy['environment'][param_name] = value
            exp_name = f"{param_name}_{value}"
        else:
            raise ValueError(f"Parameter {param_name} not found in config")
        
        results[exp_name] = run_experiment(config_copy, exp_name)
    
    return results

if __name__ == "__main__":
    # Load configuration
    config = load_config('config/params.yaml')
    
    # Run main experiment
    results = run_experiment(config, "main_experiment")
    
    # Save results
    with open('results/main_experiment.pkl', 'wb') as f:
        pickle.dump(results, f)
    
    # Plot results
    plot_comparison_results(results)
    
    # Run sensitivity analysis (example)
    print("\nRunning sensitivity analysis for risk_aversion...")
    risk_values = [0.01, 0.05, 0.1, 0.2, 0.5]
    sensitivity_results = sensitivity_analysis(config, 'risk_aversion', risk_values)
    
    with open('results/sensitivity_risk.pkl', 'wb') as f:
        pickle.dump(sensitivity_results, f)