
# startup.py - updated to use backtest_runner with real yfinance data for local testing
import json
from your_strategy import Strategy
from reports.backtest_runner import run_backtest

DEFAULT_CONFIG = {
    "risk_per_trade": 0.01,
    "ema_len": 50,
    "rsi_len": 14,
    "atr_len": 14,
    "min_trade_usd": 50,
    "cooldown_bars": 4,
    "max_position_pct": 0.40,
    "starting_balance": 10000.0,
    "fee_per_trade": 1.0
}

if __name__ == '__main__':
    # Run a local backtest for verification before submission
    report = run_backtest(Strategy, DEFAULT_CONFIG, symbol='AAPL', period='1y', interval='1d')
    print(json.dumps(report, indent=2))
