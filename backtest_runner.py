
"""
Simple backtest_runner.py - replaces placeholder report generation.

Provides a minimal local backtest that:
- Fetches historical data via yfinance if available
- Feeds bars to the strategy via generate_signal(bar)
- Simulates immediate fill at close price and calls on_trade(...)
- Produces a simple markdown summary report (no placeholder JSON)
"""

import os
import json
import pandas as pd
import datetime as dt

from your_strategy import Strategy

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

def run_backtest(strategy_cls, config, symbol='AAPL', period='6mo', interval='1d'):
    strat = strategy_cls(config)
    # fetch data (strategy helper)
    try:
        df = strat.fetch_yfinance(symbol, period=period, interval=interval)
    except Exception as e:
        raise RuntimeError("Failed to fetch yfinance data: {}".format(e))

    trades = []
    for idx, row in df.iterrows():
        bar = {
            'Open': row['Open'],
            'High': row['High'],
            'Low': row['Low'],
            'Close': row['Close'],
            'Volume': row.get('Volume', 0),
            'Datetime': row.get('Datetime', row.name)
        }
        sig = strat.generate_signal(bar)
        if sig.get('signal') in ('buy','sell') and sig.get('size',0) > 0:
            # simulate immediate fill at close price
            trade = {
                'side': sig['signal'],
                'size': sig['size'],
                'price': float(bar['Close']),
                'fee': float(config.get('fee_per_trade', 1.0))
            }
            strat.on_trade(trade)
            trades.append({**trade, 'ts': bar['Datetime']})

    # finalize
    strat.on_stop()

    # generate report
    report = {
        "symbol": symbol,
        "period": period,
        "interval": interval,
        "starting_balance": config.get('starting_balance'),
        "ending_equity": strat.equity,
        "num_trades": len(trades),
        "final_position": {
            "side": strat.position.side,
            "size": strat.position.size,
            "entry_price": strat.position.entry_price
        }
    }
    reports_dir = os.path.join(os.path.dirname(__file__), '.')
    out_md = os.path.join(reports_dir, 'backtest_report.md')
    with open(out_md, 'w') as f:
        f.write("# Backtest Report\n\n")
        f.write("Symbol: {}  \nPeriod: {}  \nInterval: {}  \n\n".format(symbol, period, interval))
        f.write("Starting balance: {:.2f}  \nEnding equity: {:.2f}  \nNumber of trades: {}  \n\n".format(
            report['starting_balance'], report['ending_equity'], report['num_trades']))
        f.write("Final position: {}\n\n".format(report['final_position']))
        f.write("Trades (latest 20):\n\n")
        for t in trades[-20:]:
            f.write("- {} | {} {} @ {:.2f} (fee {:.2f})\n".format(t['ts'], t['side'], t['size'], t['price'], t['fee']))
    print("Wrote backtest report to", out_md)
    return report

if __name__ == '__main__':
    cfg = DEFAULT_CONFIG.copy()
    report = run_backtest(Strategy, cfg, symbol='AAPL', period='1y', interval='1d')
    print(report)
