# environment/lob_simulator.py
import numpy as np
from typing import Tuple, Optional, Dict
from dataclasses import dataclass
from collections import deque
import heapq

@dataclass
class Order:
    """Represents a limit order in the book"""
    order_id: int
    price: float
    quantity: int
    timestamp: float
    is_bid: bool
    trader_id: Optional[str] = None

@dataclass  
class Trade:
    """Represents an executed trade"""
    price: float
    quantity: int
    timestamp: float
    bid_order_id: Optional[int] = None
    ask_order_id: Optional[int] = None

class PoissonLOB:
    """
    Simulates a Limit Order Book using Poisson processes for order arrivals
    Based on Cont et al. (2010) model
    """
    
    def __init__(self, tick_size: float = 0.01, initial_price: float = 100.0):
        self.tick_size = tick_size
        self.mid_price = initial_price
        self.best_bid = initial_price - tick_size/2
        self.best_ask = initial_price + tick_size/2
        
        # Order books: price -> list of orders (heapq for bids, list for asks)
        self.bids = {}  # price -> max-heap (use negative prices for heapq)
        self.asks = {}  # price -> min-heap
        
        # For tracking
        self.order_counter = 0
        self.time = 0.0
        self.trade_history = []
        
        # Poisson parameters (from Cont et al. 2010)
        self.lambda_mo = 1.0  # Market order arrival rate
        self.lambda_lo = 1.5  # Limit order arrival rate  
        self.lambda_cancel = 0.5  # Cancellation rate
        
    def add_limit_order(self, price: float, quantity: int, is_bid: bool) -> int:
        """Add a limit order to the book"""
        self.order_counter += 1
        order = Order(
            order_id=self.order_counter,
            price=price,
            quantity=quantity,
            timestamp=self.time,
            is_bid=is_bid
        )
        
        if is_bid:
            # For bids: higher prices are better, use max-heap
            if price not in self.bids:
                self.bids[price] = []
            # Store negative price for max-heap behavior
            heapq.heappush(self.bids[price], (-order.timestamp, order))
            self.best_bid = max(self.best_bid, price)
        else:
            # For asks: lower prices are better
            if price not in self.asks:
                self.asks[price] = []
            heapq.heappush(self.asks[price], (order.timestamp, order))
            self.best_ask = min(self.best_ask, price)
            
        return order.order_id
    
    def process_market_order(self, quantity: int, is_buy: bool) -> List[Trade]:
        """Process a market order (buy or sell)"""
        trades = []
        remaining_quantity = quantity
        
        if is_buy:
            # Buying: hit the ask side
            while remaining_quantity > 0 and self.asks:
                best_price = min(self.asks.keys())
                orders_at_price = self.asks[best_price]
                
                while orders_at_price and remaining_quantity > 0:
                    timestamp, order = heapq.heappop(orders_at_price)
                    executed_qty = min(remaining_quantity, order.quantity)
                    
                    trade = Trade(
                        price=best_price,
                        quantity=executed_qty,
                        timestamp=self.time
                    )
                    trades.append(trade)
                    
                    remaining_quantity -= executed_qty
                    order.quantity -= executed_qty
                    
                    if order.quantity > 0:
                        # Reinsert partially filled order
                        heapq.heappush(orders_at_price, (timestamp, order))
                
                if not orders_at_price:
                    del self.asks[best_price]
            
        else:
            # Selling: hit the bid side
            while remaining_quantity > 0 and self.bids:
                best_price = max(self.bids.keys())
                orders_at_price = self.bids[best_price]
                
                while orders_at_price and remaining_quantity > 0:
                    timestamp, order = heapq.heappop(orders_at_price)
                    executed_qty = min(remaining_quantity, order.quantity)
                    
                    trade = Trade(
                        price=best_price,
                        quantity=executed_qty,
                        timestamp=self.time
                    )
                    trades.append(trade)
                    
                    remaining_quantity -= executed_qty
                    order.quantity -= executed_qty
                    
                    if order.quantity > 0:
                        heapq.heappush(orders_at_price, (timestamp, order))
                
                if not orders_at_price:
                    del self.bids[best_price]
        
        # Update best bid/ask
        self._update_best_prices()
        return trades
    
    def cancel_order(self, order_id: int, price: float, is_bid: bool) -> bool:
        """Cancel an order (simplified - in reality we'd need order_id lookup)"""
        # Simplified implementation - in full version you'd maintain order_id -> order mapping
        pass
    
    def step(self, dt: float = 0.1) -> Dict:
        """
        Simulate Poisson events over time interval dt
        Returns events that occurred
        """
        events = {
            'limit_orders': [],
            'market_orders': [],
            'cancellations': []
        }
        
        # Generate Poisson events
        n_mo = np.random.poisson(self.lambda_mo * dt)
        n_lo = np.random.poisson(self.lambda_lo * dt)
        n_cancel = np.random.poisson(self.lambda_cancel * dt)
        
        self.time += dt
        
        # Process market orders
        for _ in range(n_mo):
            is_buy = np.random.random() > 0.5
            quantity = np.random.randint(1, 10) * 100  # 100-1000 shares
            trades = self.process_market_order(quantity, is_buy)
            events['market_orders'].extend(trades)
        
        # Process limit orders
        for _ in range(n_lo):
            # Place around current mid-price
            price_offset = np.random.normal(0, 2) * self.tick_size
            price = self.mid_price + price_offset
            price = round(price / self.tick_size) * self.tick_size  # Align to tick
            
            is_bid = np.random.random() > 0.5
            quantity = np.random.randint(1, 5) * 100
            
            order_id = self.add_limit_order(price, quantity, is_bid)
            events['limit_orders'].append(order_id)
        
        # Update mid-price
        if self.bids and self.asks:
            self.mid_price = (self.best_bid + self.best_ask) / 2
        
        return events
    
    def _update_best_prices(self):
        """Update best bid and ask prices"""
        self.best_bid = max(self.bids.keys()) if self.bids else self.mid_price - self.tick_size/2
        self.best_ask = min(self.asks.keys()) if self.asks else self.mid_price + self.tick_size/2
    
    def get_order_book_state(self, levels: int = 5) -> Dict:
        """Get current state of order book for visualization"""
        bid_prices = sorted(self.bids.keys(), reverse=True)[:levels]
        ask_prices = sorted(self.asks.keys())[:levels]
        
        state = {
            'bids': [(p, sum(o.quantity for _, o in self.bids[p])) for p in bid_prices],
            'asks': [(p, sum(o.quantity for _, o in self.asks[p])) for p in ask_prices],
            'mid_price': self.mid_price,
            'spread': self.best_ask - self.best_bid if self.bids and self.asks else self.tick_size,
            'time': self.time
        }
        return state