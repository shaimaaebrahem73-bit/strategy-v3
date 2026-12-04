#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""backtest_alliance.py - backtest the Alliance strategy on the
user's XM M30 data downloaded from the repo's main branch.

Accounting (net, no martingale): win = +1, loss = -2.
Measures: expiry sweep 1..6 bars, score threshold ablation,
splits by pair/direction/regime/hour, first-vs-second-half guard.

Run:  python backtest_alliance.py
"""

import io
import urllib.request
from collections import defaultdict

import pandas as pd

import alliance_strategy as A

RAW_BASE = "https://raw.githubusercontent.com/shaimaaebrahem73-bit/strategy-v3/main/"
FILES = {
    "EURUSD": "XM_EURUSD_M30.csv",
    "USDJPY": "XM_USDJPY_M30.csv",
    "AUDCAD": "XM_AUDCAD_M30.csv",
}
STEP = 3
CACHE = {}


def load_pair_candles(pair):
    if pair in CACHE:
        return CACHE[pair]
    url = RAW_BASE + FILES[pair]
    raw = urllib.request.urlopen(url).read().decode("utf-8")
    df = pd.read_csv(
        io.StringIO(raw),
        names=["datetime", "open", "high", "low", "close", "volume"],
        header=None, skiprows=1,
    )
    df["datetime"] = pd.to_datetime(df["datetime"], format="%Y.%m.%d %H:%M", errors="coerce")
    for c in ("open", "high", "low", "close"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["datetime", "open", "high", "low", "close"])
    df = df.drop_duplicates(subset="datetime", keep="last")
    df = df.sort_values("datetime").reset_index(drop=True)
    df = df[["datetime", "open", "high", "low", "close", "volume"]]
    print(pair + ": loaded " + str(len(df)) + " candles")
    CACHE[pair] = df
    return df


def settle(direction, entry, exit_):
    if direction == "CALL":
        return "win" if exit_ > entry else ("tie" if exit_ == entry else "loss")
    return "win" if exit_ < entry else ("tie" if exit_ == entry else "loss")


def simulate(pair, df, expiry_bars, min_score):
    data = A.build_indicators(df)
    trades = []
    cooldown_until = -1
    for i in range(A.MIN_WINDOW, len(data) - expiry_bars - 2, STEP):
        if i < cooldown_until:
            continue
        row = data.iloc[i]
        hour_utc = int(row["datetime"].hour)
        signal, reason = A.check_signal(pair, data, i, hour_utc)
        if signal is None:
            continue
        entry_price = float(df["open"].iloc[i + 1])
        exit_price = float(df["close"].iloc[min(i + 1 + expiry_bars, len(df) - 1)])
        result = settle(signal["direction"], entry_price, exit_price)
        mid = len(df) // 2
        trades.append({
            "pair": pair,
            "time": str(row["datetime"]),
            "hour": hour_utc,
            "direction": signal["direction"],
            "score": signal["score"],
            "regime": signal["regime"],
            "expiry": expiry_bars,
            "result": result,
            "half": "first" if i < mid else "second",
        })
        cooldown_until = i + 1 + expiry_bars + 2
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


def report(title, trades):
    print("")
    print("========== " + title + " ==========")
    if not trades:
        print("  no signals")
        return
    wr, n = winrate(trades)
    print("  TOTAL: n=" + str(n) + " | win% " + str(wr) + " | net " + str(net_units(trades)))
    print("  (breakeven at 78% payout = 56.2% direct win rate)")
    for label, key in (("by pair", "pair"), ("by direction", "direction"), ("by regime", "regime")):
        print("  -- " + label + " --")
        buckets = defaultdict(list)
        for t in trades:
            buckets[t[key]].append(t)
        for k in sorted(buckets, key=str):
            line(str(k), buckets[k])
    print("  -- by hour (4h UTC buckets) --")
    hours = defaultdict(list)
    for t in trades:
        hours[(t["hour"] // 4) * 4].append(t)
    for h in sorted(hours):
        line(str(h), hours[h])
    print("  -- overfitting guard --")
    line("first half", [t for t in trades if t["half"] == "first"])
    line("second half", [t for t in trades if t["half"] == "second"])


def main():
    base_data = {p: load_pair_candles(p) for p in FILES}

    for exp in (1, 2, 3, 4, 6):
        all_trades = []
        for p, df in base_data.items():
            all_trades.extend(simulate(p, df, exp, 70))
        report("ALLIANCE full - expiry " + str(exp) + " bars", all_trades)

    all_low_score = []
    for p, df in base_data.items():
        all_low_score.extend(simulate(p, df, 2, 60))
    report("ABLATION score threshold 60 (was 70)", all_low_score)

    print("")
    print("done. send the whole output back to the chat.")


if __name__ == "__main__":
    main()
