"""
Polymarket Box Office Strategy Backtester

Implements comprehensive backtesting for "Gross >= X" type markets.

Strategies:
- Position Sizing: S1 (Equal USD), S2 (Equal Shares), S3 (Hybrid)
- Stop Logic: R1 (Stop at 50c), R2 (No Stop)
- Entry Timing: E1 (Mid-event), E2 (Pre-data), E3 (Post-data)
- Exit Logic: X1 (Expiry), X2 (Time-based), X3 (Target)

Metrics:
- Total PnL, Mean/Median ROI, Hit Rate, Max Drawdown
"""

import json
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
from pathlib import Path
from itertools import product
import pyarrow as pa
import pyarrow.parquet as pq

# =============================================================================
# CONFIGURATION
# =============================================================================

@dataclass
class StrategyConfig:
    """Strategy configuration."""
    # Position sizing
    sizing: str = "S1"  # S1, S2, S3
    usd_amount: float = 100.0  # For S1
    shares_amount: int = 100  # For S2
    hybrid_threshold: float = 0.70  # For S3

    # Stop logic
    stop: str = "R2"  # R1, R2
    stop_price: float = 0.50  # For R1

    # Entry timing
    entry: str = "E1"  # E1, E2, E3
    entry_pct: float = 0.50  # For E1 (% of event duration)
    pre_data_hours: int = 6  # For E2
    post_data_hours: int = 1  # For E3

    # Exit logic
    exit: str = "X1"  # X1, X2, X3
    exit_hours: int = 24  # For X2
    target_profit_cents: float = 0.05  # For X3

    def name(self) -> str:
        return f"{self.sizing}_{self.stop}_{self.entry}_{self.exit}"


@dataclass
class Trade:
    """Single trade record."""
    event_slug: str
    movie_title: str
    entry_time: datetime
    entry_price: float
    exit_time: Optional[datetime]
    exit_price: Optional[float]
    shares: float
    usd_invested: float
    side: str  # "YES" or "NO"
    outcome: Optional[str]  # "WIN", "LOSS", "STOPPED"
    pnl: float = 0.0
    roi: float = 0.0


@dataclass
class BacktestResult:
    """Results for a single strategy configuration."""
    config: StrategyConfig
    trades: List[Trade]
    total_pnl: float = 0.0
    mean_roi: float = 0.0
    median_roi: float = 0.0
    hit_rate: float = 0.0
    max_drawdown: float = 0.0
    num_trades: int = 0
    num_wins: int = 0
    num_losses: int = 0
    sharpe_ratio: float = 0.0


# =============================================================================
# DATA LOADING
# =============================================================================

class DataLoader:
    """Load and prepare market data."""

    def __init__(self, data_dir: str = "data/polymarket"):
        self.data_dir = Path(data_dir)
        self.events = []
        self.trades_df = None

    def load_events(self) -> List[Dict]:
        """Load box office events."""
        events_file = self.data_dir / "box_office_events.json"
        if events_file.exists():
            with open(events_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                self.events = data.get("events", [])
        else:
            # Fallback to regular events
            events_file = self.data_dir / "events.json"
            if events_file.exists():
                with open(events_file, 'r', encoding='utf-8') as f:
                    self.events = json.load(f)

        # Filter to resolved events only
        self.events = [e for e in self.events if e.get("is_resolved", False)]
        return self.events

    def load_trades(self) -> pd.DataFrame:
        """Load historical trades."""
        trades_file = self.data_dir / "trades.arrow"
        if trades_file.exists():
            # Try IPC stream format first
            try:
                with pa.ipc.open_stream(trades_file) as reader:
                    self.trades_df = reader.read_pandas()
            except:
                # Fallback to file format
                try:
                    table = pa.ipc.open_file(trades_file).read_all()
                    self.trades_df = table.to_pandas()
                except:
                    self.trades_df = pd.DataFrame()
        else:
            # Create empty dataframe with expected schema
            self.trades_df = pd.DataFrame(columns=[
                'timestamp', 'price', 'size', 'side',
                'outcome_index', 'event_slug', 'movie_title'
            ])
        return self.trades_df

    def get_event_trades(self, event_slug: str) -> pd.DataFrame:
        """Get trades for a specific event."""
        if self.trades_df is None:
            self.load_trades()

        if self.trades_df.empty:
            return pd.DataFrame()

        mask = self.trades_df['event_slug'] == event_slug
        if 'slug' in self.trades_df.columns:
            mask = mask | (self.trades_df['slug'] == event_slug)

        return self.trades_df[mask].copy()

    def get_price_at_time(
        self,
        event_slug: str,
        target_time: datetime,
        outcome_index: int = 0,
        lookback_hours: int = 1
    ) -> Optional[float]:
        """Get VWAP price at a specific time."""
        trades = self.get_event_trades(event_slug)
        if trades.empty:
            return None

        target_ts = int(target_time.timestamp())
        lookback_ts = target_ts - (lookback_hours * 3600)

        # Filter to lookback window
        window = trades[
            (trades['timestamp'] >= lookback_ts) &
            (trades['timestamp'] <= target_ts) &
            (trades['outcome_index'] == outcome_index)
        ]

        if window.empty:
            # Use most recent trade before target
            recent = trades[
                (trades['timestamp'] <= target_ts) &
                (trades['outcome_index'] == outcome_index)
            ].tail(10)
            if recent.empty:
                return None
            window = recent

        # Calculate VWAP
        total_value = (window['price'] * window['size']).sum()
        total_size = window['size'].sum()

        if total_size > 0:
            return total_value / total_size
        return None

    def get_price_timeseries(
        self,
        event_slug: str,
        outcome_index: int = 0,
        interval_hours: int = 1
    ) -> pd.DataFrame:
        """Get price timeseries at regular intervals."""
        trades = self.get_event_trades(event_slug)
        if trades.empty:
            return pd.DataFrame()

        trades = trades[trades['outcome_index'] == outcome_index].copy()
        if trades.empty:
            return pd.DataFrame()

        trades['datetime'] = pd.to_datetime(trades['timestamp'], unit='s')
        trades = trades.set_index('datetime').sort_index()

        # Resample to intervals
        resampled = trades.resample(f'{interval_hours}h').agg({
            'price': 'mean',
            'size': 'sum'
        }).dropna()

        return resampled


# =============================================================================
# POSITION SIZING STRATEGIES
# =============================================================================

class PositionSizer:
    """Calculate position sizes based on strategy."""

    @staticmethod
    def s1_equal_usd(price: float, usd_amount: float) -> Tuple[float, float]:
        """S1: Equal USD allocation."""
        if price <= 0 or price >= 1:
            return 0, 0
        shares = usd_amount / price
        return shares, usd_amount

    @staticmethod
    def s2_equal_shares(price: float, shares_amount: int) -> Tuple[float, float]:
        """S2: Equal shares allocation."""
        if price <= 0 or price >= 1:
            return 0, 0
        usd = shares_amount * price
        return shares_amount, usd

    @staticmethod
    def s3_hybrid(
        price: float,
        usd_amount: float,
        shares_amount: int,
        threshold: float = 0.70
    ) -> Tuple[float, float]:
        """S3: Hybrid - USD for expensive, shares for cheap."""
        if price <= 0 or price >= 1:
            return 0, 0

        if price > threshold:
            # Use S1 for expensive events
            return PositionSizer.s1_equal_usd(price, usd_amount)
        else:
            # Use S2 for cheaper events
            return PositionSizer.s2_equal_shares(price, shares_amount)

    @staticmethod
    def calculate(config: StrategyConfig, price: float) -> Tuple[float, float]:
        """Calculate position size based on config."""
        if config.sizing == "S1":
            return PositionSizer.s1_equal_usd(price, config.usd_amount)
        elif config.sizing == "S2":
            return PositionSizer.s2_equal_shares(price, config.shares_amount)
        elif config.sizing == "S3":
            return PositionSizer.s3_hybrid(
                price, config.usd_amount, config.shares_amount, config.hybrid_threshold
            )
        return 0, 0


# =============================================================================
# ENTRY TIMING STRATEGIES
# =============================================================================

class EntryTimer:
    """Calculate entry times based on strategy."""

    @staticmethod
    def e1_mid_event(
        start_date: datetime,
        end_date: datetime,
        entry_pct: float = 0.50
    ) -> datetime:
        """E1: Enter at percentage of event duration."""
        duration = end_date - start_date
        offset = duration * entry_pct
        return start_date + offset

    @staticmethod
    def e2_pre_data(
        data_release: datetime,
        hours_before: int = 6
    ) -> datetime:
        """E2: Enter before data release."""
        return data_release - timedelta(hours=hours_before)

    @staticmethod
    def e3_post_data(
        data_release: datetime,
        hours_after: int = 1
    ) -> datetime:
        """E3: Enter after data release."""
        return data_release + timedelta(hours=hours_after)

    @staticmethod
    def calculate(
        config: StrategyConfig,
        event: Dict,
        data_release: Optional[datetime] = None
    ) -> datetime:
        """Calculate entry time based on config."""
        start = datetime.fromisoformat(event['start_date'].replace('Z', '+00:00'))
        end = datetime.fromisoformat(event['end_date'].replace('Z', '+00:00'))

        # Remove timezone for simplicity
        start = start.replace(tzinfo=None)
        end = end.replace(tzinfo=None)

        if config.entry == "E1":
            return EntryTimer.e1_mid_event(start, end, config.entry_pct)
        elif config.entry == "E2":
            # Use end date as proxy for data release if not specified
            release = data_release or end
            return EntryTimer.e2_pre_data(release, config.pre_data_hours)
        elif config.entry == "E3":
            release = data_release or end
            return EntryTimer.e3_post_data(release, config.post_data_hours)

        return start


# =============================================================================
# EXIT STRATEGIES
# =============================================================================

class ExitManager:
    """Manage exit timing and conditions."""

    @staticmethod
    def x1_expiry(end_date: datetime) -> datetime:
        """X1: Exit at expiry."""
        return end_date

    @staticmethod
    def x2_time_based(entry_time: datetime, hours: int = 24) -> datetime:
        """X2: Exit after fixed time."""
        return entry_time + timedelta(hours=hours)

    @staticmethod
    def check_target_exit(
        current_price: float,
        entry_price: float,
        target_cents: float
    ) -> bool:
        """X3: Check if target profit reached."""
        return current_price >= entry_price + target_cents

    @staticmethod
    def check_stop(
        current_price: float,
        entry_price: float,
        stop_price: float,
        stop_type: str
    ) -> bool:
        """R1: Check if stop triggered."""
        if stop_type == "R2":
            return False  # No stop

        # R1: Stop at 50c (only for entries above 50c)
        if entry_price > stop_price:
            return current_price <= stop_price

        return False


# =============================================================================
# BACKTESTER ENGINE
# =============================================================================

class StrategyBacktester:
    """Main backtesting engine."""

    def __init__(self, data_dir: str = "data/polymarket"):
        self.loader = DataLoader(data_dir)
        self.events = []

    def load_data(self):
        """Load all required data."""
        self.events = self.loader.load_events()
        self.loader.load_trades()
        print(f"Loaded {len(self.events)} resolved events")
        print(f"Loaded {len(self.loader.trades_df)} trades")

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
        """Simulate a single trade."""
        slug = event.get('slug', '')
        movie = event.get('movie_title', event.get('title', 'Unknown'))

        # Parse dates
        try:
            start = datetime.fromisoformat(event['start_date'].replace('Z', '+00:00')).replace(tzinfo=None)
            end = datetime.fromisoformat(event['end_date'].replace('Z', '+00:00')).replace(tzinfo=None)
        except:
            return None

        # Calculate entry time
        entry_time = EntryTimer.calculate(config, event)

        # Get entry price
        entry_price = self.loader.get_price_at_time(slug, entry_time, outcome_index=0)
        if entry_price is None or entry_price <= 0 or entry_price >= 1:
            # Use default price if no data
            entry_price = 0.50

        # Calculate position size
        shares, usd_invested = PositionSizer.calculate(config, entry_price)
        if shares <= 0:
            return None

        # Determine exit
        if config.exit == "X1":
            exit_time = end
        elif config.exit == "X2":
            exit_time = min(
                entry_time + timedelta(hours=config.exit_hours),
                end
            )
        else:  # X3 - need to simulate price path
            exit_time = end  # Default to expiry

        # Get exit price
        exit_price = self.loader.get_price_at_time(slug, exit_time, outcome_index=0)

        # Check for stop (R1)
        stopped = False
        if config.stop == "R1" and entry_price > config.stop_price:
            # Check if price touched stop level
            price_ts = self.loader.get_price_timeseries(slug, outcome_index=0, interval_hours=1)
            if not price_ts.empty:
                min_price = price_ts['price'].min()
                if min_price <= config.stop_price:
                    stopped = True
                    exit_price = config.stop_price

        # Determine actual outcome
        actual_outcome = event.get('actual_outcome', '')
        actual_idx = event.get('actual_outcome_index', -1)

        # Calculate PnL
        if stopped:
            outcome = "STOPPED"
            # Loss from entry to stop
            pnl = shares * (exit_price - entry_price)
        elif actual_idx == 0:  # YES won
            outcome = "WIN"
            # YES shares pay $1
            pnl = shares * (1.0 - entry_price)
        else:  # NO won
            outcome = "LOSS"
            # YES shares worth $0
            pnl = -usd_invested

        # Adjust for X3 target exit
        if config.exit == "X3" and not stopped and exit_price:
            if exit_price >= entry_price + config.target_profit_cents:
                # Took profit before expiry
                pnl = shares * config.target_profit_cents
                outcome = "WIN"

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
            roi=roi
        )

    def _calculate_results(
        self,
        config: StrategyConfig,
        trades: List[Trade]
    ) -> BacktestResult:
        """Calculate aggregate results."""
        if not trades:
            return BacktestResult(config=config, trades=[])

        total_pnl = sum(t.pnl for t in trades)
        rois = [t.roi for t in trades]

        mean_roi = np.mean(rois)
        median_roi = np.median(rois)

        wins = [t for t in trades if t.outcome == "WIN"]
        losses = [t for t in trades if t.outcome in ["LOSS", "STOPPED"]]
        hit_rate = len(wins) / len(trades) if trades else 0

        # Calculate max drawdown
        cumulative = np.cumsum([t.pnl for t in trades])
        running_max = np.maximum.accumulate(cumulative)
        drawdowns = running_max - cumulative
        max_drawdown = np.max(drawdowns) if len(drawdowns) > 0 else 0

        # Sharpe ratio (simplified)
        if np.std(rois) > 0:
            sharpe = mean_roi / np.std(rois)
        else:
            sharpe = 0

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
            sharpe_ratio=sharpe
        )

    def run_all_combinations(self) -> List[BacktestResult]:
        """Run backtest for all strategy combinations."""
        results = []

        # Strategy components
        sizings = ["S1", "S2", "S3"]
        stops = ["R1", "R2"]
        entries = ["E1", "E2", "E3"]
        exits = ["X1", "X2", "X3"]

        total = len(sizings) * len(stops) * len(entries) * len(exits)
        print(f"Running {total} strategy combinations...")

        for i, (s, r, e, x) in enumerate(product(sizings, stops, entries, exits)):
            config = StrategyConfig(
                sizing=s,
                stop=r,
                entry=e,
                exit=x
            )

            result = self.run_single_strategy(config)
            results.append(result)

            if (i + 1) % 10 == 0:
                print(f"  Progress: {i+1}/{total}")

        return results

    def get_top_strategies(
        self,
        results: List[BacktestResult],
        n: int = 10,
        sort_by: str = "total_pnl"
    ) -> List[BacktestResult]:
        """Get top N strategies by metric."""
        return sorted(
            results,
            key=lambda r: getattr(r, sort_by),
            reverse=True
        )[:n]


# =============================================================================
# ANALYSIS AND REPORTING
# =============================================================================

def analyze_sensitivity(results: List[BacktestResult]) -> Dict:
    """Analyze which parameters most affect results."""
    sensitivity = {
        "sizing": {},
        "stop": {},
        "entry": {},
        "exit": {}
    }

    # Group by each parameter
    for param in ["sizing", "stop", "entry", "exit"]:
        groups = {}
        for r in results:
            key = getattr(r.config, param)
            if key not in groups:
                groups[key] = []
            groups[key].append(r.total_pnl)

        for key, pnls in groups.items():
            sensitivity[param][key] = {
                "mean_pnl": np.mean(pnls),
                "std_pnl": np.std(pnls),
                "min_pnl": np.min(pnls),
                "max_pnl": np.max(pnls)
            }

    return sensitivity


def print_results(results: List[BacktestResult], top_n: int = 10):
    """Print formatted results."""
    print("\n" + "=" * 80)
    print("BACKTEST RESULTS")
    print("=" * 80)

    # Sort by total PnL
    sorted_results = sorted(results, key=lambda r: r.total_pnl, reverse=True)

    print(f"\nTOP {top_n} STRATEGIES BY TOTAL PnL:")
    print("-" * 80)
    print(f"{'Strategy':<20} {'PnL':>10} {'ROI':>8} {'Hit%':>8} {'MaxDD':>10} {'Trades':>8}")
    print("-" * 80)

    for r in sorted_results[:top_n]:
        print(f"{r.config.name():<20} ${r.total_pnl:>9.2f} {r.mean_roi:>7.1%} "
              f"{r.hit_rate:>7.1%} ${r.max_drawdown:>9.2f} {r.num_trades:>8}")

    # Worst strategies
    print(f"\nBOTTOM 5 STRATEGIES:")
    print("-" * 80)
    for r in sorted_results[-5:]:
        print(f"{r.config.name():<20} ${r.total_pnl:>9.2f} {r.mean_roi:>7.1%} "
              f"{r.hit_rate:>7.1%} ${r.max_drawdown:>9.2f} {r.num_trades:>8}")

    # Sensitivity analysis
    sensitivity = analyze_sensitivity(results)

    print(f"\n" + "=" * 80)
    print("SENSITIVITY ANALYSIS")
    print("=" * 80)

    for param, data in sensitivity.items():
        print(f"\n{param.upper()}:")
        for key, stats in data.items():
            print(f"  {key}: Mean PnL ${stats['mean_pnl']:.2f}, "
                  f"Std ${stats['std_pnl']:.2f}, "
                  f"Range [${stats['min_pnl']:.2f}, ${stats['max_pnl']:.2f}]")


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
            'total_pnl': r.total_pnl,
            'mean_roi': r.mean_roi,
            'median_roi': r.median_roi,
            'hit_rate': r.hit_rate,
            'max_drawdown': r.max_drawdown,
            'num_trades': r.num_trades,
            'num_wins': r.num_wins,
            'num_losses': r.num_losses,
            'sharpe_ratio': r.sharpe_ratio
        })

    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False)
    print(f"\nResults exported to: {output_path}")


# =============================================================================
# MAIN
# =============================================================================

def main():
    """Run full backtest."""
    print("=" * 80)
    print("POLYMARKET BOX OFFICE STRATEGY BACKTEST")
    print("=" * 80)

    # Initialize backtester
    backtester = StrategyBacktester()
    backtester.load_data()

    # Run all combinations
    results = backtester.run_all_combinations()

    # Print results
    print_results(results)

    # Export
    export_results(results, "results/strategy_backtest_results.csv")

    # Summary
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)

    profitable = [r for r in results if r.total_pnl > 0]
    print(f"Total strategies tested: {len(results)}")
    print(f"Profitable strategies: {len(profitable)} ({len(profitable)/len(results):.1%})")

    if profitable:
        best = max(results, key=lambda r: r.total_pnl)
        print(f"\nBest strategy: {best.config.name()}")
        print(f"  Total PnL: ${best.total_pnl:.2f}")
        print(f"  Mean ROI: {best.mean_roi:.1%}")
        print(f"  Hit Rate: {best.hit_rate:.1%}")
        print(f"  Max Drawdown: ${best.max_drawdown:.2f}")


if __name__ == "__main__":
    main()
