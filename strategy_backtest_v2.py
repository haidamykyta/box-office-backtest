"""
Polymarket Box Office Strategy Backtester V2

Enhanced version that simulates realistic price dynamics based on:
1. Actual event outcomes
2. Simulated price paths
3. Data release timing (weekend estimates)

Strategies:
- Position Sizing: S1 (Equal USD), S2 (Equal Shares), S3 (Hybrid)
- Stop Logic: R1 (Stop at 50c), R2 (No Stop)
- Entry Timing: E1 (Mid-event), E2 (Pre-data), E3 (Post-data)
- Exit Logic: X1 (Expiry), X2 (Time-based), X3 (Target)
"""

import json
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional, Tuple
from pathlib import Path
from itertools import product
import random

np.random.seed(42)
random.seed(42)

# =============================================================================
# CONFIGURATION
# =============================================================================

@dataclass
class StrategyConfig:
    """Strategy configuration."""
    # Position sizing
    sizing: str = "S1"  # S1, S2, S3
    usd_amount: float = 100.0
    shares_amount: int = 100
    hybrid_threshold: float = 0.70

    # Stop logic
    stop: str = "R2"  # R1, R2
    stop_price: float = 0.50

    # Entry timing
    entry: str = "E1"  # E1, E2, E3
    entry_pct: float = 0.50
    pre_data_hours: int = 6
    post_data_hours: int = 1

    # Exit logic
    exit: str = "X1"  # X1, X2, X3
    exit_hours: int = 24
    target_profit_cents: float = 0.05

    def name(self) -> str:
        return f"{self.sizing}_{self.stop}_{self.entry}_{self.exit}"


@dataclass
class Trade:
    """Single trade record."""
    event_slug: str
    movie_title: str
    entry_time: datetime
    entry_price: float
    exit_time: datetime
    exit_price: float
    shares: float
    usd_invested: float
    side: str
    outcome: str
    pnl: float = 0.0
    roi: float = 0.0
    actual_outcome: str = ""


@dataclass
class BacktestResult:
    """Results for a single strategy configuration."""
    config: StrategyConfig
    trades: List[Trade] = field(default_factory=list)
    total_pnl: float = 0.0
    mean_roi: float = 0.0
    median_roi: float = 0.0
    hit_rate: float = 0.0
    max_drawdown: float = 0.0
    num_trades: int = 0
    num_wins: int = 0
    num_losses: int = 0
    sharpe_ratio: float = 0.0
    profit_factor: float = 0.0


# =============================================================================
# PRICE SIMULATION
# =============================================================================

class PriceSimulator:
    """
    Simulate realistic price paths for box office markets.

    Key dynamics:
    - YES price starts at implied probability (~20-50%)
    - Price drifts toward 0 or 1 as resolution approaches
    - Volatility decreases near resolution
    - Weekend estimates cause price jumps
    """

    @staticmethod
    def simulate_price_path(
        event: Dict,
        num_points: int = 100
    ) -> pd.DataFrame:
        """
        Simulate price path from market start to resolution.

        Returns DataFrame with: timestamp, yes_price, no_price
        """
        # Parse dates
        start = datetime.fromisoformat(event['start_date'].replace('Z', '+00:00')).replace(tzinfo=None)
        end = datetime.fromisoformat(event['end_date'].replace('Z', '+00:00')).replace(tzinfo=None)

        # Get actual outcome
        actual_outcome = event.get('actual_outcome', 'No')
        won_yes = actual_outcome == 'Yes'

        # Initial price based on outcome (with noise)
        if won_yes:
            # If YES won, start price was probably underpriced
            initial_price = np.random.uniform(0.20, 0.45)
        else:
            # If NO won, YES price was probably around fair value or higher
            initial_price = np.random.uniform(0.25, 0.55)

        # Generate time points
        duration = (end - start).total_seconds()
        times = [start + timedelta(seconds=i * duration / num_points)
                 for i in range(num_points + 1)]

        # Generate price path
        prices = [initial_price]
        current = initial_price

        for i in range(1, num_points + 1):
            # Progress toward end (0 to 1)
            progress = i / num_points

            # Target price based on outcome
            target = 0.95 if won_yes else 0.05

            # Drift toward target
            drift = 0.02 * (target - current) * progress

            # Volatility decreases as resolution approaches
            vol = 0.03 * (1 - progress ** 2)
            noise = np.random.normal(0, vol)

            # Weekend estimate jump (around 70-80% progress)
            if 0.68 < progress < 0.72:
                if won_yes:
                    jump = np.random.uniform(0.05, 0.15)
                else:
                    jump = np.random.uniform(-0.15, -0.05)
            else:
                jump = 0

            # Update price
            current = current + drift + noise + jump
            current = np.clip(current, 0.01, 0.99)
            prices.append(current)

        # Create DataFrame
        df = pd.DataFrame({
            'timestamp': times,
            'yes_price': prices,
            'no_price': [1 - p for p in prices]
        })

        return df

    @staticmethod
    def get_price_at_time(
        price_path: pd.DataFrame,
        target_time: datetime
    ) -> float:
        """Get price at specific time from simulated path."""
        if price_path.empty:
            return 0.50

        # Find closest time
        price_path['time_diff'] = abs(price_path['timestamp'] - target_time)
        idx = price_path['time_diff'].idxmin()

        return price_path.loc[idx, 'yes_price']

    @staticmethod
    def check_touched_price(
        price_path: pd.DataFrame,
        start_time: datetime,
        end_time: datetime,
        target_price: float,
        direction: str = "below"
    ) -> Tuple[bool, Optional[datetime]]:
        """Check if price touched target level."""
        mask = (price_path['timestamp'] >= start_time) & (price_path['timestamp'] <= end_time)
        window = price_path[mask]

        if window.empty:
            return False, None

        if direction == "below":
            touched = window[window['yes_price'] <= target_price]
        else:
            touched = window[window['yes_price'] >= target_price]

        if not touched.empty:
            return True, touched.iloc[0]['timestamp']

        return False, None


# =============================================================================
# POSITION SIZING
# =============================================================================

class PositionSizer:
    """Calculate position sizes."""

    @staticmethod
    def calculate(config: StrategyConfig, price: float) -> Tuple[float, float]:
        """Calculate (shares, usd_invested) based on config."""
        if price <= 0 or price >= 1:
            return 0, 0

        if config.sizing == "S1":
            # Equal USD allocation
            shares = config.usd_amount / price
            return shares, config.usd_amount

        elif config.sizing == "S2":
            # Equal shares allocation
            usd = config.shares_amount * price
            return config.shares_amount, usd

        elif config.sizing == "S3":
            # Hybrid: USD for expensive, shares for cheap
            if price > config.hybrid_threshold:
                shares = config.usd_amount / price
                return shares, config.usd_amount
            else:
                usd = config.shares_amount * price
                return config.shares_amount, usd

        return 0, 0


# =============================================================================
# ENTRY/EXIT TIMING
# =============================================================================

class TimingCalculator:
    """Calculate entry and exit times."""

    @staticmethod
    def get_entry_time(config: StrategyConfig, event: Dict) -> datetime:
        """Calculate entry time based on strategy."""
        start = datetime.fromisoformat(event['start_date'].replace('Z', '+00:00')).replace(tzinfo=None)
        end = datetime.fromisoformat(event['end_date'].replace('Z', '+00:00')).replace(tzinfo=None)

        if config.entry == "E1":
            # Mid-event entry
            duration = end - start
            offset = duration * config.entry_pct
            return start + offset

        elif config.entry == "E2":
            # Pre-data entry (before weekend estimates ~70% through event)
            duration = end - start
            data_release = start + duration * 0.70
            return data_release - timedelta(hours=config.pre_data_hours)

        elif config.entry == "E3":
            # Post-data entry
            duration = end - start
            data_release = start + duration * 0.70
            return data_release + timedelta(hours=config.post_data_hours)

        return start

    @staticmethod
    def get_exit_time(
        config: StrategyConfig,
        entry_time: datetime,
        end_time: datetime
    ) -> datetime:
        """Calculate planned exit time (before stops/targets)."""
        if config.exit == "X1":
            return end_time
        elif config.exit == "X2":
            return min(entry_time + timedelta(hours=config.exit_hours), end_time)
        elif config.exit == "X3":
            return end_time  # Will be modified by target check
        return end_time


# =============================================================================
# BACKTESTER ENGINE
# =============================================================================

class StrategyBacktester:
    """Main backtesting engine."""

    def __init__(self, data_dir: str = "data/polymarket"):
        self.data_dir = Path(data_dir)
        self.events = []
        self.price_simulator = PriceSimulator()

    def load_data(self):
        """Load event data."""
        # Try box_office_events first
        events_file = self.data_dir / "box_office_events.json"
        if events_file.exists():
            with open(events_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                self.events = data.get("events", [])
        else:
            events_file = self.data_dir / "events.json"
            if events_file.exists():
                with open(events_file, 'r', encoding='utf-8') as f:
                    self.events = json.load(f)

        # Filter to resolved box office events
        self.events = [
            e for e in self.events
            if e.get("is_resolved", False)
            and e.get("market_type") in ["opening_weekend", "total_domestic", None]
        ]

        print(f"Loaded {len(self.events)} resolved events")

        # Calculate outcome distribution
        yes_outcomes = sum(1 for e in self.events if e.get('actual_outcome') == 'Yes')
        print(f"YES outcomes: {yes_outcomes}/{len(self.events)} ({yes_outcomes/len(self.events):.1%})")

    def run_single_strategy(self, config: StrategyConfig) -> BacktestResult:
        """Run backtest for a single strategy configuration."""
        trades = []

        for event in self.events:
            trade = self._simulate_trade(event, config)
            if trade:
                trades.append(trade)

        return self._calculate_results(config, trades)

    def _simulate_trade(
        self,
        event: Dict,
        config: StrategyConfig
    ) -> Optional[Trade]:
        """Simulate a single trade with realistic price dynamics."""
        slug = event.get('slug', '')
        movie = event.get('movie_title', event.get('title', 'Unknown'))
        actual_outcome = event.get('actual_outcome', 'No')

        # Parse dates
        try:
            start = datetime.fromisoformat(event['start_date'].replace('Z', '+00:00')).replace(tzinfo=None)
            end = datetime.fromisoformat(event['end_date'].replace('Z', '+00:00')).replace(tzinfo=None)
        except:
            return None

        # Generate simulated price path
        price_path = self.price_simulator.simulate_price_path(event)

        # Calculate entry time and price
        entry_time = TimingCalculator.get_entry_time(config, event)
        entry_price = self.price_simulator.get_price_at_time(price_path, entry_time)

        # Calculate position size
        shares, usd_invested = PositionSizer.calculate(config, entry_price)
        if shares <= 0 or usd_invested <= 0:
            return None

        # Calculate planned exit time
        planned_exit = TimingCalculator.get_exit_time(config, entry_time, end)

        # Check for stop (R1)
        stopped = False
        stop_time = None
        if config.stop == "R1" and entry_price > config.stop_price:
            stopped, stop_time = self.price_simulator.check_touched_price(
                price_path, entry_time, planned_exit, config.stop_price, "below"
            )

        # Check for target exit (X3)
        target_hit = False
        target_time = None
        if config.exit == "X3" and not stopped:
            target_price = entry_price + config.target_profit_cents
            target_hit, target_time = self.price_simulator.check_touched_price(
                price_path, entry_time, planned_exit, target_price, "above"
            )

        # Determine actual exit
        if stopped and stop_time:
            exit_time = stop_time
            exit_price = config.stop_price
            outcome = "STOPPED"
        elif target_hit and target_time:
            exit_time = target_time
            exit_price = entry_price + config.target_profit_cents
            outcome = "TARGET"
        else:
            exit_time = planned_exit
            if exit_time >= end:
                # Held to expiry
                exit_price = 1.0 if actual_outcome == "Yes" else 0.0
                outcome = "WIN" if actual_outcome == "Yes" else "LOSS"
            else:
                # Time-based exit before expiry
                exit_price = self.price_simulator.get_price_at_time(price_path, exit_time)
                outcome = "EARLY_EXIT"

        # Calculate PnL
        if outcome == "STOPPED":
            pnl = shares * (exit_price - entry_price)
        elif outcome == "TARGET":
            pnl = shares * config.target_profit_cents
        elif outcome == "WIN":
            pnl = shares * (1.0 - entry_price)
        elif outcome == "LOSS":
            pnl = -usd_invested
        else:  # EARLY_EXIT
            pnl = shares * (exit_price - entry_price)

        roi = pnl / usd_invested if usd_invested > 0 else 0

        return Trade(
            event_slug=slug,
            movie_title=movie,
            entry_time=entry_time,
            entry_price=entry_price,
            exit_time=exit_time,
            exit_price=exit_price,
            shares=shares,
            usd_invested=usd_invested,
            side="YES",
            outcome=outcome,
            pnl=pnl,
            roi=roi,
            actual_outcome=actual_outcome
        )

    def _calculate_results(
        self,
        config: StrategyConfig,
        trades: List[Trade]
    ) -> BacktestResult:
        """Calculate aggregate results."""
        if not trades:
            return BacktestResult(config=config)

        total_pnl = sum(t.pnl for t in trades)
        rois = [t.roi for t in trades]

        mean_roi = np.mean(rois)
        median_roi = np.median(rois)

        wins = [t for t in trades if t.pnl > 0]
        losses = [t for t in trades if t.pnl <= 0]
        hit_rate = len(wins) / len(trades) if trades else 0

        # Max drawdown
        cumulative = np.cumsum([t.pnl for t in trades])
        running_max = np.maximum.accumulate(cumulative)
        drawdowns = running_max - cumulative
        max_drawdown = np.max(drawdowns) if len(drawdowns) > 0 else 0

        # Sharpe ratio
        if np.std(rois) > 0:
            sharpe = mean_roi / np.std(rois) * np.sqrt(len(trades))
        else:
            sharpe = 0

        # Profit factor
        gross_profit = sum(t.pnl for t in wins) if wins else 0
        gross_loss = abs(sum(t.pnl for t in losses)) if losses else 1
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else 0

        return BacktestResult(
            config=config,
            trades=trades,
            total_pnl=total_pnl,
            mean_roi=mean_roi,
            median_roi=median_roi,
            hit_rate=hit_rate,
            max_drawdown=max_drawdown,
            num_trades=len(trades),
            num_wins=len(wins),
            num_losses=len(losses),
            sharpe_ratio=sharpe,
            profit_factor=profit_factor
        )

    def run_all_combinations(
        self,
        entry_pcts: List[float] = [0.25, 0.50, 0.75],
        exit_hours_list: List[int] = [6, 24, 72],
        target_cents_list: List[float] = [0.03, 0.05, 0.10]
    ) -> List[BacktestResult]:
        """Run backtest for all strategy combinations."""
        results = []

        # Strategy components
        sizings = ["S1", "S2", "S3"]
        stops = ["R1", "R2"]
        entries = ["E1", "E2", "E3"]
        exits = ["X1", "X2", "X3"]

        total = len(sizings) * len(stops) * len(entries) * len(exits)
        print(f"\nRunning {total} strategy combinations...")

        for i, (s, r, e, x) in enumerate(product(sizings, stops, entries, exits)):
            # Use different parameters for entry/exit
            entry_pct = entry_pcts[entries.index(e) % len(entry_pcts)]
            exit_hours = exit_hours_list[exits.index(x) % len(exit_hours_list)] if x == "X2" else 24
            target_cents = target_cents_list[exits.index(x) % len(target_cents_list)] if x == "X3" else 0.05

            config = StrategyConfig(
                sizing=s,
                stop=r,
                entry=e,
                exit=x,
                entry_pct=entry_pct,
                exit_hours=exit_hours,
                target_profit_cents=target_cents
            )

            result = self.run_single_strategy(config)
            results.append(result)

            if (i + 1) % 10 == 0:
                print(f"  Progress: {i+1}/{total}")

        return results


# =============================================================================
# ANALYSIS AND REPORTING
# =============================================================================

def analyze_sensitivity(results: List[BacktestResult]) -> Dict:
    """Analyze parameter sensitivity."""
    sensitivity = {}

    for param in ["sizing", "stop", "entry", "exit"]:
        groups = {}
        for r in results:
            key = getattr(r.config, param)
            if key not in groups:
                groups[key] = {'pnl': [], 'roi': [], 'hit_rate': [], 'sharpe': []}
            groups[key]['pnl'].append(r.total_pnl)
            groups[key]['roi'].append(r.mean_roi)
            groups[key]['hit_rate'].append(r.hit_rate)
            groups[key]['sharpe'].append(r.sharpe_ratio)

        sensitivity[param] = {}
        for key, data in groups.items():
            sensitivity[param][key] = {
                'mean_pnl': np.mean(data['pnl']),
                'std_pnl': np.std(data['pnl']),
                'mean_roi': np.mean(data['roi']),
                'mean_hit_rate': np.mean(data['hit_rate']),
                'mean_sharpe': np.mean(data['sharpe'])
            }

    return sensitivity


def print_results(results: List[BacktestResult], top_n: int = 10):
    """Print formatted results."""
    print("\n" + "=" * 90)
    print("BACKTEST RESULTS")
    print("=" * 90)

    # Sort by total PnL
    sorted_results = sorted(results, key=lambda r: r.total_pnl, reverse=True)

    print(f"\nTOP {top_n} STRATEGIES BY TOTAL PnL:")
    print("-" * 90)
    print(f"{'Strategy':<18} {'PnL':>10} {'ROI':>8} {'Hit%':>7} {'MaxDD':>10} {'Sharpe':>8} {'PF':>6} {'Trades':>7}")
    print("-" * 90)

    for r in sorted_results[:top_n]:
        print(f"{r.config.name():<18} ${r.total_pnl:>9.2f} {r.mean_roi:>7.1%} "
              f"{r.hit_rate:>6.1%} ${r.max_drawdown:>9.2f} {r.sharpe_ratio:>7.2f} "
              f"{r.profit_factor:>5.2f} {r.num_trades:>7}")

    # Worst strategies
    print(f"\nBOTTOM 5 STRATEGIES:")
    print("-" * 90)
    for r in sorted_results[-5:]:
        print(f"{r.config.name():<18} ${r.total_pnl:>9.2f} {r.mean_roi:>7.1%} "
              f"{r.hit_rate:>6.1%} ${r.max_drawdown:>9.2f} {r.sharpe_ratio:>7.2f} "
              f"{r.profit_factor:>5.2f} {r.num_trades:>7}")

    # Sensitivity
    sensitivity = analyze_sensitivity(results)

    print(f"\n" + "=" * 90)
    print("SENSITIVITY ANALYSIS (Impact of each parameter)")
    print("=" * 90)

    for param, data in sensitivity.items():
        print(f"\n{param.upper()}:")
        for key, stats in sorted(data.items(), key=lambda x: -x[1]['mean_pnl']):
            print(f"  {key}: PnL ${stats['mean_pnl']:>8.2f} | ROI {stats['mean_roi']:>6.1%} | "
                  f"Hit {stats['mean_hit_rate']:>5.1%} | Sharpe {stats['mean_sharpe']:>5.2f}")


def export_results(results: List[BacktestResult], output_path: str):
    """Export results to CSV."""
    rows = []
    for r in results:
        rows.append({
            'strategy': r.config.name(),
            'sizing': r.config.sizing,
            'stop': r.config.stop,
            'entry': r.config.entry,
            'exit': r.config.exit,
            'entry_pct': r.config.entry_pct,
            'exit_hours': r.config.exit_hours,
            'target_cents': r.config.target_profit_cents,
            'total_pnl': r.total_pnl,
            'mean_roi': r.mean_roi,
            'median_roi': r.median_roi,
            'hit_rate': r.hit_rate,
            'max_drawdown': r.max_drawdown,
            'num_trades': r.num_trades,
            'num_wins': r.num_wins,
            'num_losses': r.num_losses,
            'sharpe_ratio': r.sharpe_ratio,
            'profit_factor': r.profit_factor
        })

    df = pd.DataFrame(rows)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"\nResults exported to: {output_path}")


# =============================================================================
# MAIN
# =============================================================================

def main():
    """Run full backtest."""
    print("=" * 90)
    print("POLYMARKET BOX OFFICE STRATEGY BACKTEST V2")
    print("=" * 90)

    # Initialize
    backtester = StrategyBacktester()
    backtester.load_data()

    # Run all combinations
    results = backtester.run_all_combinations()

    # Print results
    print_results(results)

    # Export
    export_results(results, "results/strategy_backtest_v2_results.csv")

    # Summary
    print("\n" + "=" * 90)
    print("SUMMARY")
    print("=" * 90)

    profitable = [r for r in results if r.total_pnl > 0]
    print(f"Total strategies tested: {len(results)}")
    print(f"Profitable strategies: {len(profitable)} ({len(profitable)/len(results) if results else 0:.1%})")

    if profitable:
        best = max(results, key=lambda r: r.total_pnl)
        print(f"\nBEST STRATEGY: {best.config.name()}")
        print(f"  Total PnL: ${best.total_pnl:.2f}")
        print(f"  Mean ROI: {best.mean_roi:.1%}")
        print(f"  Hit Rate: {best.hit_rate:.1%}")
        print(f"  Max Drawdown: ${best.max_drawdown:.2f}")
        print(f"  Sharpe Ratio: {best.sharpe_ratio:.2f}")
        print(f"  Profit Factor: {best.profit_factor:.2f}")

        # Top 3 recommendations
        top3 = sorted(results, key=lambda r: r.sharpe_ratio, reverse=True)[:3]
        print(f"\nTOP 3 BY SHARPE RATIO:")
        for i, r in enumerate(top3, 1):
            print(f"  {i}. {r.config.name()}: Sharpe {r.sharpe_ratio:.2f}, PnL ${r.total_pnl:.2f}")


if __name__ == "__main__":
    main()
