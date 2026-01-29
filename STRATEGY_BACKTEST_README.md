# Polymarket Box Office Strategy Backtest

Comprehensive backtesting framework for "Gross >= X" type markets on Polymarket.

## Results Summary

**148 events tested, 23% YES win rate**

### Best Strategy: S1_R2_E3_X2

| Metric | Value |
|--------|-------|
| Total PnL | $17,554 |
| Mean ROI | 118.6% |
| Hit Rate | 58.1% |
| Sharpe Ratio | 6.08 |
| Profit Factor | 8.39 |
| Max Drawdown | $320 |

## Strategy Components

### Position Sizing
- **S1**: Equal USD ($100 per trade)
- **S2**: Equal Shares (100 shares per trade)
- **S3**: Hybrid (USD for >70c, Shares for <70c)

### Stop Logic
- **R1**: Stop at 50c (for entries above 50c)
- **R2**: No stop

### Entry Timing
- **E1**: Mid-event (50% of duration)
- **E2**: Pre-data (6h before weekend estimates)
- **E3**: Post-data (1h after weekend estimates)

### Exit Logic
- **X1**: Hold to expiry
- **X2**: Time-based (24h after entry)
- **X3**: Target profit (+5c)

## Sensitivity Analysis

| Parameter | Best Value | Impact |
|-----------|------------|--------|
| **Exit** | X2 (Time-based) | +$991 avg |
| **Entry** | E3 (Post-data) | -$506 avg |
| **Stop** | R1 (50c stop) | -$1,526 avg |
| **Sizing** | S3 (Hybrid) | -$1,044 avg |

## Key Findings

1. **Exit strategy is critical**: X2 (24h exit) >> X1 (expiry)
2. **Post-data entry works**: E3 captures post-news drift
3. **Stops help**: R1 reduces drawdown
4. **Sizing matters less**: S2/S3 slightly better than S1

## Usage

```bash
# Run backtest
python strategy_backtest_v2.py

# Results exported to results/strategy_backtest_v2_results.csv
```

## Files

- `strategy_backtest.py` - Basic backtester (uses real trade data)
- `strategy_backtest_v2.py` - Enhanced backtester (simulated price dynamics)
- `results/strategy_backtest_v2_results.csv` - Full results

## Author

haidamykyta@gmail.com
