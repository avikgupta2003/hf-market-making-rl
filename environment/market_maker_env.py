# environment/market_maker_env.py
import numpy as np
from typing import Tuple, Dict, Any, Optional
from enum import Enum
from .lob_simulator import PoissonLOB, Trade

class ActionSpace:
    """Discrete action space for market making"""
    def __init__(self, max_offset: int = 2):
        # (bid_offset, ask_offset) where offset is in ticks
        self.offsets = list(range(max_offset + 1))
        self.actions = [(b, a) for b in self.offsets for a in self.offsets]
        self.action_to_idx = {a: i for i, a in enumerate(self.actions)}
        self.idx_to_action = {i: a for i, a in enumerate(self.actions)}
    
    def sample(self) -> Tuple[int, int]:
        idx = np.random.randint(len(self.actions))
        return self.idx_to_action[idx]
    
    def get_action_index(self, action: Tuple[int, int]) -> int:
        return self.action_to_idx[action]

class MarketMakerEnv:
    """RL Environment for High-Frequency Market Making"""
    
    def __init__(self, 
                 lob: PoissonLOB,
                 tick_size: float = 0.01,
                 trading_period: float = 120.0,  # 120 seconds
                 time_steps: int = 12,
                 order_size: int = 100):
        
        self.lob = lob
        self.tick_size = tick_size
        self.trading_period = trading_period
        self.time_steps = time_steps
        self.step_duration = trading_period / time_steps
        self.order_size = order_size
        
        self.action_space = ActionSpace(max_offset=2)
        self.n_actions = len(self.action_space.actions)
        
        # Inventory bins as in paper
        self.inventory_bins = [-np.inf, -400, -200, 0, 200, 400, np.inf]
        self.n_inventory_states = 7  # -large, -medium, -small, zero, +small, +medium, +large
        
        self.n_time_states = time_steps + 1  # +1 for terminal state
        
        # State tracking
        self.current_step = 0
        self.inventory = 0
        self.cash = 0.0
        self.current_orders = []  # Track active orders
        
        # For analysis
        self.inventory_history = []
        self.cash_history = []
        self.mid_price_history = []
        self.action_history = []
        self.reward_history = []
        
    def reset(self, warmup_seconds: float = 300.0) -> int:
        """Reset environment with warmup period"""
        # Warm up LOB
        for _ in range(int(warmup_seconds / 0.1)):
            self.lob.step(0.1)
        
        # Reset state
        self.current_step = 0
        self.inventory = 0
        self.cash = 0.0
        self.current_orders = []
        
        self.inventory_history = [self.inventory]
        self.cash_history = [self.cash]
        self.mid_price_history = [self.lob.mid_price]
        self.action_history = []
        self.reward_history = []
        
        return self._get_state_index()
    
    def _get_state_index(self) -> int:
        """Convert continuous state to discrete state index"""
        # Inventory state
        inventory_state = np.digitize(self.inventory, self.inventory_bins) - 1
        inventory_state = min(max(inventory_state, 0), self.n_inventory_states - 1)
        
        # Time state (remaining steps)
        time_state = self.time_steps - self.current_step
        
        # Combined state index
        state_idx = inventory_state * (self.time_steps + 1) + time_state
        return state_idx
    
    def step(self, action_idx: int) -> Tuple[int, float, bool, Dict]:
        """Execute one timestep"""
        # Get action in ticks
        action = self.action_space.idx_to_action[action_idx]
        bid_offset, ask_offset = action
        
        # Cancel any existing orders
        self._cancel_all_orders()
        
        # Submit new limit orders
        bid_price = self.lob.best_bid - bid_offset * self.tick_size
        ask_price = self.lob.best_ask + ask_offset * self.tick_size
        
        # Submit orders
        bid_id = self.lob.add_limit_order(bid_price, self.order_size, is_bid=True)
        ask_id = self.lob.add_limit_order(ask_price, self.order_size, is_bid=False)
        
        self.current_orders = [(bid_id, bid_price, True), (ask_id, ask_price, False)]
        
        # Advance simulation for step duration
        events = []
        for _ in range(int(self.step_duration / 0.1)):
            step_events = self.lob.step(0.1)
            events.append(step_events)
        
        # Check for executions and update inventory/cash
        self._process_executions(events)
        
        # Calculate immediate reward (Equation 1 from paper)
        reward = self._calculate_immediate_reward()
        
        # Update step
        self.current_step += 1
        
        # Record history
        self.inventory_history.append(self.inventory)
        self.cash_history.append(self.cash)
        self.mid_price_history.append(self.lob.mid_price)
        self.action_history.append(action)
        self.reward_history.append(reward)
        
        # Check if done
        done = self.current_step >= self.time_steps
        
        # Get next state
        next_state = self._get_state_index() if not done else self._get_terminal_state()
        
        return next_state, reward, done, {
            'inventory': self.inventory,
            'cash': self.cash,
            'mid_price': self.lob.mid_price,
            'spread': self.lob.best_ask - self.lob.best_bid
        }
    
    def _cancel_all_orders(self):
        """Cancel all active orders"""
        self.current_orders = []
    
    def _process_executions(self, events):
        """Process trade executions and update inventory/cash"""
        for event_batch in events:
            for trade in event_batch.get('market_orders', []):
                # Simplified: check if our orders were executed
                # In full version, we'd track order IDs and match
                pass
    
    def _calculate_immediate_reward(self, a: float = 1.0, b: float = 0.01) -> float:
        """Calculate reward as in Equation 1"""
        if len(self.cash_history) < 2:
            return 0.0
        
        # V_t - V_{t-1}
        current_value = self.cash + self.inventory * self.lob.mid_price
        prev_value = self.cash_history[-2] + self.inventory_history[-2] * self.mid_price_history[-2]
        value_change = current_value - prev_value
        
        # Inventory change penalty
        inv_change = abs(self.inventory) - abs(self.inventory_history[-2])
        time_factor = np.exp(b * (self.time_steps - self.current_step))
        
        reward = a * value_change + time_factor * np.sign(inv_change)
        return reward
    
    def _calculate_terminal_reward(self, alpha: float = 1.0, r: float = 0.1) -> float:
        """Calculate CARA utility terminal reward (Equation 2)"""
        # C_T is total cash (profit/loss)
        C_T = self.cash
        
        # S_T is liquidation price (assume mid-price with linear market impact)
        S_T = self.lob.mid_price  # Simplified
        
        terminal_reward = alpha - np.exp(-r * (C_T - self.inventory * S_T))
        return terminal_reward
    
    def _get_terminal_state(self) -> int:
        """Get terminal state index"""
        return self.n_inventory_states * (self.time_steps + 1)  # Special terminal state
    
    def liquidate_inventory(self) -> float:
        """Liquidate remaining inventory at end of episode"""
        # Simplified: liquidate at mid-price with market impact
        liquidation_value = self.inventory * self.lob.mid_price
        market_impact = 0.001 * abs(self.inventory)  # Small linear impact
        self.cash += liquidation_value - market_impact
        self.inventory = 0
        return liquidation_value - market_impact
    
    def get_state_info(self, state_idx: int) -> Tuple[int, int]:
        """Convert state index back to inventory and time states"""
        time_state = state_idx % (self.time_steps + 1)
        inventory_state = state_idx // (self.time_steps + 1)
        return inventory_state, time_state