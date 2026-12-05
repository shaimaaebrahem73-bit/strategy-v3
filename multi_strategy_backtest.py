#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""multi_strategy_backtest.py - shared test bench for the year of data.

Reads data_1y/<SYM>_1y_M30.csv, runs several strategies on the SAME
signals-then-settle pipeline, and reports win rate + net units
(win +1 / loss -2) with splits by pair, direction, hour bucket,
quarter of the year, and first-vs-second half.

Strategies included:
  alliance   - the 4-layer Alliance strategy (from alliance_strategy)
  momentum   - pullback-to-EMA20 continuation in an EMA/ADX trend
  reversion  - RSI(14) extremes fading back to the mean
  breakout   - 20-bar Donchian breakout continuation (turtle spirit)

Usage:
    python multi_strategy_backtest.py                # all strategies
    python multi_strategy_backtest.py alliance       # one only
"""

import os
import sys
from collections import defaultdict

import pandas as pd

import alliance_strategy as A

DATA_DIR = "data_1y"
SYMBOLS = ["EURUSD", "USDJPY", "AUDCAD"]
STEP = 3
PAYOUT = 0.78
EXPIRY_DEFAULT = 2


def load(sym):
    path = os.path.join(DATA_DIR, sym + "_1y_M30.csv")
    df = pd.read_csv(path)
    df["datetime"] = pd.to_datetime(df["datetime"], format="%Y.%m.%d %H:%M")
    for c in ("open", "high", "low", "close"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna().sort_values("datetime").reset_index(drop=True)
    print(sym + ": loaded " + str(len(df)) + " bars  ("
          + str(df["datetime"].iloc[0]) + " .. " + str(df["datetime"].iloc[-1]) + ")")
    return df


def add_common(df):
    close = df["close"]
    df["ema20"] = close.ewm(span=20, adjust=False).mean()
    df["ema50"] = close.ewm(span=50, adjust=False).mean()
    df["ema200"] = close.ewm(span=200, adjust=False).mean()
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    rs = gain / loss.replace(0, float("nan"))
    df["rsi"] = (100 - 100 / (1 + rs)).fillna(50)
    high, low = df["high"], df["low"]
    prev_close = close.shift(1)
    tr = pd.concat([high - low, (high - prev_close).abs(),
                    (low - prev_close).abs()], axis=1).max(axis=1)
    df["atr"] = tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    up = high.diff()
    down = -low.diff()
    plus_dm = up.where((up > down) & (up > 0), 0.0)
    minus_dm = down.where((down > up) & (down > 0), 0.0)
    plus_di = 100 * plus_dm.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean() / df["atr"]
    minus_di = 100 * minus_dm.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean() / df["atr"]
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, float("nan"))
    df["adx"] = dx.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().fillna(0)
    df["hh20"] = high.rolling(20).max().shift(1)
    df["ll20"] = low.rolling(20).min().shift(1)
    df["body_ratio"] = (df["close"] - df["open"]).abs() / (high - low).replace(0, float("nan"))
    return df


def sig_alliance(pair, df, i):
    sig, _r = A.check_signal(pair, df, i, int(df["datetime"].iloc[i].hour))
    if sig is None:
        return None
    return {"direction": sig["direction"], "tag": "alliance"}


def sig_momentum(pair, df, i):
    row = df.iloc[i]
    hour = int(row["datetime"].hour)
    if not (7 <= hour < 21):
        return None
    if row["adx"] < 25:
        return None
    if row["ema20"] > row["ema50"] > row["ema200"]:
        d = "CALL"
    elif row["ema20"] < row["ema50"] < row["ema200"]:
        d = "PUT"
    else:
        return None
    # pullback: candle touched ema20 but closed on trend side
    if d == "CALL":
        if not (row["low"] <= row["ema20"] and row["close"] > row["ema20"]):
            return None
        if row["body_ratio"] < 0.4:
            return None
    else:
        if not (row["high"] >= row["ema20"] and row["close"] < row["ema20"]):
            return None
        if row["body_ratio"] < 0.4:
            return None
    return {"direction": d, "tag": "momentum"}


def sig_reversion(pair, df, i):
    row = df.iloc[i]
    hour = int(row["datetime"].hour)
    if not (7 <= hour < 21):
        return None
    if row["adx"] > 25:
        return None          # only fade in calm/range conditions
    prev = df.iloc[i - 1]
    if row["rsi"] < 28 and prev["rsi"] < row["rsi"] and row["close"] > row["open"]:
        return {"direction": "CALL", "tag": "reversion"}
    if row["rsi"] > 72 and prev["rsi"] > row["rsi"] and row["close"] < row["open"]:
        return {"direction": "PUT", "tag": "reversion"}
    return None


def sig_breakout(pair, df, i):
    row = df.iloc[i]
    hour = int(row["datetime"].hour)
    if not (7 <= hour < 21):
        return None
    if row["adx"] < 20:
        return None
    if row["close"] > row["hh20"] and row["body_ratio"] >= 0.5:
        return {"direction": "CALL", "tag": "breakout"}
    if row["close"] < row["ll20"] and row["body_ratio"] >= 0.5:
        return {"direction": "PUT", "tag": "breakout"}
    return None


STRATEGIES = {
    "alliance": sig_alliance,
    "momentum": sig_momentum,
    "reversion": sig_reversion,
    "breakout": sig_breakout,
}


def run(name, fn, pair, df, expiry):
    opens = df["open"].values
    closes = df["close"].values
    times = df["datetime"].values
    mid = len(df) // 2
    trades = []
    cooldown = -1
    for i in range(A.MIN_WINDOW, len(df) - expiry - 2, STEP):
        if i < cooldown:
            continue
        s = fn(pair, df, i)
        if s is None:
            continue
        entry = opens[i + 1]
        exit_ = closes[i + 1 + expiry]
        d = s["direction"]
        if d == "CALL":
            res = "win" if exit_ > entry else ("tie" if exit_ == entry else "loss")
        else:
            res = "win" if exit_ < entry else ("tie" if exit_ == entry else "loss")
        ts = pd.Timestamp(times[i])
        trades.append({
            "pair": pair,
            "quarter": str((ts.month - 1) // 3 + 1),
            "hour": int(ts.hour),
            "direction": d,
            "result": res,
            "half": "first" if i < mid else "second",
        })
        cooldown = i + 1 + expiry + 2
    return trades


def net_units(trades):
    w = sum(1 for t in trades if t["result"] == "win")
    l = sum(1 for t in trades if t["result"] == "loss")
    return round(w - 2 * l, 2)


def winrate(trades):
    decided = [t for t in trades if t["result"] in ("win", "loss")]
    if not decided:
        return 0.0, 0
    w = sum(1 for t in decided if t["result"] == "win")
    return round(100.0 * w / len(decided), 1), len(decided)


def line(label, trades):
    wr, n = winrate(trades)
    print("  " + label + ": n=" + str(n) + " | win% " + str(wr) + " | net " + str(net_units(trades)))


def report(name, trades):
    print("")
    print("========== " + name + " ==========")
    if not trades:
        print("  no signals")
        return
    wr, n = winrate(trades)
    print("  TOTAL: n=" + str(n) + " | win% " + str(wr) + " | net " + str(net_units(trades)) + " units")
    print("  (breakeven direct win rate at 78% payout = 56.2%)")
    for label, key in (("by pair", "pair"), ("by direction", "direction")):
        print("  -- " + label + " --")
        buckets = defaultdict(list)
        for t in trades:
            buckets[t[key]].append(t)
        for k in sorted(buckets, key=str):
            line(str(k), buckets[k])
    print("  -- by quarter of the year --")
    qs = defaultdict(list)
    for t in trades:
        qs[t["quarter"]].append(t)
    for q in sorted(qs):
        line("Q" + q, qs[q])
    print("  -- overfitting guard --")
    line("first half", [t for t in trades if t["half"] == "first"])
    line("second half", [t for t in trades if t["half"] == "second"])


def main():
    wanted = sys.argv[1:] if len(sys.argv) > 1 else list(STRATEGIES)
    data = {s: add_common(load(s)) for s in SYMBOLS}
    for name in wanted:
        if name not in STRATEGIES:
            print("unknown strategy: " + name)
            continue
        all_trades = []
        for sym, df in data.items():
            all_trades.extend(run(name, STRATEGIES[name], sym, df, EXPIRY_DEFAULT))
        report(name + " (expiry " + str(EXPIRY_DEFAULT) + " bars)", all_trades)
    print("")
    print("done. send the whole output back to the chat.")


if __name__ == "__main__":
    main()
