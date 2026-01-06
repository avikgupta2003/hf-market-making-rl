# agents/baseline_agents.py
import numpy as np
from typing import Dict, Any

class ZeroTickAgent:
    """Zero-tick offset market maker (baseline)"""
    def __init__(self, env):
        self.env = env
        # Always choose action (0, 0) - quote at best bid/ask
        self.action_idx = env.action_space.get_action_index((0, 0))
    
    def choose_action(self, state_idx: int) -> int:
        return self.action_idx

class RandomAgent:
    """Random action selection (baseline)"""
    def __init__(self, env):
        self.env = env
    
    def choose_action(self, state_idx: int) -> int:
        return np.random.randint(self.env.n_actions)

class AvellanedaStoikovAgent:
    """Implementation of Avellaneda-Stoikov model"""
    def __init__(self, env, gamma: float = 0.1, sigma: float = 0.1, kappa: float = 0.1):
        self.env = env
        self.gamma = gamma  # Risk aversion
        self.sigma = sigma  # Volatility
        self.kappa = kappa  # Order book resilience
        
    def choose_action(self, state_idx: int) -> int:
        """Calculate optimal quotes based on AS model"""
        inventory, time_left = self.env.get_state_info(state_idx)
        
        # Convert inventory state to approximate inventory
        inventory_map = {-3: -500, -2: -300, -1: -100, 0: 0, 1: 100, 2: 300, 3: 500}
        q = inventory_map.get(inventory - 3, 0)  # Center at zero
        
        # Time remaining (normalized)
        T = self.env.trading_period
        t = (self.env.time_steps - time_left) * self.env.step_duration
        
        # AS optimal spreads (simplified version)
        # Full formula: δ^a + δ^b = γσ²(T-t) + (2/γ)ln(1 + γ/κ)
        reservation_spread = self.gamma * self.sigma**2 * (T - t)
        
        # Optimal quotes relative to mid-price
        mid = self.env.lob.mid_price
        optimal_bid = mid - reservation_spread/2
        optimal_ask = mid + reservation_spread/2
        
        # Convert to tick offsets
        tick_size = self.env.tick_size
        best_bid = self.env.lob.best_bid
        best_ask = self.env.lob.best_ask
        
        bid_offset = max(0, int((best_bid - optimal_bid) / tick_size))
        ask_offset = max(0, int((optimal_ask - best_ask) / tick_size))
        
        # Clip to valid action space
        bid_offset = min(bid_offset, 2)
        ask_offset = min(ask_offset, 2)
        
        action = (bid_offset, ask_offset)
        return self.env.action_space.get_action_index(action)