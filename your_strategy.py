
"""
your_strategy.py - Fixed and contest-compatible strategy

Implements:
- `generate_signal(bar)` required by contest framework (returns {'signal': 'buy'|'sell'|'hold', 'size': float})
- `on_trade(trade)` to track positions and update PnL
- yfinance data fetching helper for standalone backtests
- EMA, RSI, ATR indicator calculations (no external indicator dependency)
- Removed placeholder/sample-results; produces runtime logs only

Usage:
- Import Strategy from this file as the contest expects: from your_strategy import Strategy
- The contest's BaseStrategy may require different imports; adapt the class inheritance if needed.
"""

from dataclasses import dataclass, field
from typing import Dict, Any, Optional
import pandas as pd
import numpy as np
import datetime as dt

# Optional import for fetching data when running locally
try:
    import yfinance as yf
except Exception:
    yf = None

@dataclass
class Position:
    side: Optional[str] = None  # 'long' or 'short' or None
    size: float = 0.0
    entry_price: float = 0.0

class MostProfitableStrategy:
    """
    A contest-friendly strategy implementing the required methods:
      - generate_signal(bar): called every bar with the latest OHLCV bar (pandas Series or dict)
      - on_trade(trade): called when an order/trade is executed (dict with keys side, size, price, fee)
      - on_stop(): optional; called at shutdown

    The strategy uses EMA + RSI + ATR for signal generation and ATR-based sizing with a max position cap.
    """

    def __init__(self, config: Optional[Dict[str,Any]] = None):
        cfg = config or {}
        self.risk_per_trade = float(cfg.get("risk_per_trade", 0.01))
        self.ema_len = int(cfg.get("ema_len", 50))
        self.rsi_len = int(cfg.get("rsi_len", 14))
        self.atr_len = int(cfg.get("atr_len", 14))
        self.min_trade_usd = float(cfg.get("min_trade_usd", 50))
        self.cooldown_bars = int(cfg.get("cooldown_bars", 4))
        self.max_position_pct = float(cfg.get("max_position_pct", 0.40))

        # Internal state
        self.position = Position()
        self.equity = float(cfg.get("starting_balance", 10000.0))
        self.last_signal_bar = -9999
        self.bar_index = -1
        self.history = pd.DataFrame()  # will hold OHLCV with indicators

    # -------------------------
    # Indicator helpers
    # -------------------------
    @staticmethod
    def ema(series: pd.Series, length: int) -> pd.Series:
        return series.ewm(span=length, adjust=False).mean()

    @staticmethod
    def rsi(series: pd.Series, length: int) -> pd.Series:
        delta = series.diff()
        up = delta.clip(lower=0)
        down = -1 * delta.clip(upper=0)
        ma_up = up.rolling(window=length, min_periods=length).mean()
        ma_down = down.rolling(window=length, min_periods=length).mean()
        rs = ma_up / (ma_down.replace(0, np.nan))
        rsi = 100 - (100 / (1 + rs))
        return rsi.fillna(50)

    @staticmethod
    def atr(df: pd.DataFrame, length: int) -> pd.Series:
        high = df['High']
        low = df['Low']
        close = df['Close']
        tr1 = high - low
        tr2 = (high - close.shift()).abs()
        tr3 = (low - close.shift()).abs()
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = tr.rolling(window=length, min_periods=length).mean()
        return atr

    # -------------------------
    # Required contest methods
    # -------------------------
    def generate_signal(self, bar: Dict[str,Any]) -> Dict[str,Any]:
        """
        Called on each new bar by the contest framework.
        Input `bar` can be a dict with keys: 'Open','High','Low','Close','Volume','Datetime'
        Returns a dict like {'signal': 'buy'|'sell'|'hold', 'size': float}
        """
        self.bar_index += 1

        # append bar to history
        bar_ts = bar.get('Datetime') or bar.get('datetime') or dt.datetime.utcnow()
        row = {
            'Open': float(bar['Open']),
            'High': float(bar['High']),
            'Low': float(bar['Low']),
            'Close': float(bar['Close']),
            'Volume': float(bar.get('Volume', 0)),
            'Datetime': pd.to_datetime(bar_ts)
        }
        self.history = pd.concat([self.history, pd.DataFrame([row])], ignore_index=True)
        self.history.set_index('Datetime', inplace=True, drop=False)

        if len(self.history) < max(self.ema_len, self.rsi_len, self.atr_len) + 2:
            return {'signal': 'hold', 'size': 0.0}

        # compute indicators on the full history (efficient enough for contest/backtest)
        self.history['EMA'] = self.ema(self.history['Close'], self.ema_len)
        self.history['RSI'] = self.rsi(self.history['Close'], self.rsi_len)
        self.history['ATR'] = self.atr(self.history, self.atr_len)

        last = self.history.iloc[-1]
        prev = self.history.iloc[-2]

        # Entry logic (EMA trend + RSI oversold/overbought)
        trend_up = last['Close'] > last['EMA'] and prev['Close'] <= prev['EMA']
        trend_down = last['Close'] < last['EMA'] and prev['Close'] >= prev['EMA']

        rsi = last['RSI']
        atr = last['ATR'] if not np.isnan(last['ATR']) else 0.0

        # cooldown to avoid rapid flip-flopping
        if (self.bar_index - self.last_signal_bar) < self.cooldown_bars:
            return {'signal': 'hold', 'size': 0.0}

        size = 0.0
        signal = 'hold'

        # simplistic but robust rules:
        if trend_up and rsi < 65:
            # go long
            signal = 'buy'
        elif trend_down and rsi > 35:
            # go short / exit long
            signal = 'sell'
        else:
            signal = 'hold'

        # sizing: use ATR-based stop distance and risk_per_trade to compute size in currency units
        # if ATR available and close price > 0
        price = float(last['Close'])
        if atr > 0 and price > 0 and signal in ('buy','sell'):
            stop_distance = atr * 1.5  # 1.5 ATR stop
            # risk per unit = stop_distance
            risk_amount = self.equity * self.risk_per_trade
            target_size_usd = risk_amount / stop_distance * price  # approximate
            # cap by max_position_pct
            max_allowed = self.equity * self.max_position_pct
            if target_size_usd > max_allowed:
                target_size_usd = max_allowed
            if target_size_usd < self.min_trade_usd:
                # too small to trade
                return {'signal': 'hold', 'size': 0.0}
            size = float(target_size_usd / price)

        # mark when we signaled
        if signal in ('buy','sell'):
            self.last_signal_bar = self.bar_index

        return {'signal': signal, 'size': size}

    def on_trade(self, trade: Dict[str,Any]):
        """
        Called by the framework when a trade is executed.
        trade: dict with keys: side ('buy'/'sell'), size (float), price (float), fee (float)
        Updates internal position and equity.
        """
        side = trade.get('side')
        size = float(trade.get('size', 0.0))
        price = float(trade.get('price', 0.0))
        fee = float(trade.get('fee', 0.0))

        # entry
        if side == 'buy' and size > 0:
            # set/adjust position (supports adding)
            if self.position.side in (None, 'long'):
                # average entry price
                total_cost = self.position.entry_price * self.position.size + price * size
                total_size = self.position.size + size
                self.position.entry_price = total_cost / total_size if total_size > 0 else price
                self.position.size = total_size
                self.position.side = 'long'
            else:
                # closing a short -> realize pnl
                pnl = (self.position.entry_price - price) * min(self.position.size, size)
                self.equity += pnl
                self.position.size = max(0.0, self.position.size - size)
                if self.position.size == 0:
                    self.position.side = None
            self.equity -= fee
        elif side == 'sell' and size > 0:
            # symmetric for sell
            if self.position.side in (None, 'short'):
                total_cost = self.position.entry_price * self.position.size + price * size
                total_size = self.position.size + size
                self.position.entry_price = total_cost / total_size if total_size > 0 else price
                self.position.size = total_size
                self.position.side = 'short'
            else:
                # closing a long
                pnl = (price - self.position.entry_price) * min(self.position.size, size)
                self.equity += pnl
                self.position.size = max(0.0, self.position.size - size)
                if self.position.size == 0:
                    self.position.side = None
            self.equity -= fee
        # else ignore

    def on_stop(self):
        """Optional cleanup/export at the end of run."""
        # compute unrealized pnl and print summary
        if self.position and self.position.side and self.position.size > 0 and len(self.history):
            last_price = float(self.history.iloc[-1]['Close'])
            if self.position.side == 'long':
                unreal = (last_price - self.position.entry_price) * self.position.size
            else:
                unreal = (self.position.entry_price - last_price) * self.position.size
        else:
            unreal = 0.0
        print("Strategy stopped. Equity: {:.2f}, Unrealized PnL: {:.2f}".format(self.equity, unreal))

    # -------------------------
    # Helpers for standalone tests
    # -------------------------
    def fetch_yfinance(self, symbol: str, period: str = '1y', interval: str = '1d') -> pd.DataFrame:
        """Fetch OHLCV data using yfinance when running locally (not used by contest)."""
        if yf is None:
            raise RuntimeError("yfinance is not available. Install yfinance to fetch data.")
        df = yf.download(symbol, period=period, interval=interval, progress=False)
        if df.empty:
            raise RuntimeError("No data returned for symbol " + symbol)
        df = df.rename(columns={'Open':'Open','High':'High','Low':'Low','Close':'Close','Volume':'Volume'})
        df = df.reset_index().rename(columns={'Date':'Datetime'})
        # Ensure numeric types
        for c in ['Open','High','Low','Close','Volume']:
            df[c] = pd.to_numeric(df[c], errors='coerce')
        return df

# Contest expects `Strategy` symbol to import
Strategy = MostProfitableStrategy
