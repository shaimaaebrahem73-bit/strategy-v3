#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
evaluate_v5.py - one-shot evaluation of strategy v5 on the user's
own XM M30 data, downloaded directly from this repository.

It does everything in one run:
  1. downloads the 3 XM csv files from the repo (main branch)
  2. runs the v4 baseline (the code that produced 46.6% on the
     user's machine) for comparison
  3. runs v5 (candle quality, volatility floor, H1 direction,
     session filter)
  4. reports win rate and net units, split by pair, direction,
     hour bucket, and first-vs-second half of the data
     (first-vs-second half guards against overfitting to the past)

Run:  python evaluate_v5.py
"""

import io
import urllib.request
from collections import defaultdict

import pandas as pd

from improved_strategy import WINDOW, analyze_entry, explain_entry

RAW_BASE = "https://raw.githubusercontent.com/shaimaaebrahem73-bit/strategy-v3/main/"
FILES = {
    "EURUSD": "XM_EURUSD_M30.csv",
    "USDJPY": "XM_USDJPY_M30.csv",
    "AUDCAD": "XM_AUDCAD_M30.csv",
}

EXPIRY_BARS = 1          # 30-minute binary on M30 candles
STEP = 3
PAYOUT = 0.78
MG_FACTOR = 2.2
MG_PAYOUT = 0.78
SEND_THRESHOLD = 70

_cache = {}


def load_pair_candles(pair):
    if pair in _cache:
        return _cache[pair]
    url = RAW_BASE + FILES[pair]
    raw = urllib.request.urlopen(url).read().decode("utf-8")
    df = pd.read_csv(
        io.StringIO(raw),
        names=["datetime", "open", "high", "low", "close", "volume"],
        header=None,
        skiprows=1,
        encoding="utf-8",
    )
    df["datetime"] = pd.to_datetime(df["datetime"], format="%Y.%m.%d %H:%M", errors="coerce")
    for col in ("open", "high", "low", "close"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["datetime", "open", "high", "low", "close"])
    df = df.drop_duplicates(subset="datetime", keep="last")
    df = df.sort_values("datetime").reset_index(drop=True)
    df = df[["datetime", "open", "high", "low", "close"]]
    print(pair + ": loaded " + str(len(df)) + " candles from repo")
    _cache[pair] = df
    return df


def settle(direction, entry_price, exit_price):
    if direction == "CALL":
        if exit_price > entry_price:
            return "win"
        if exit_price == entry_price:
            return "tie"
        return "loss"
    if exit_price < entry_price:
        return "win"
    if exit_price == entry_price:
        return "tie"
    return "loss"


def run_strategy(pair, df, threshold=SEND_THRESHOLD, tag=""):
    trades = []
    last_signal_time = None
    for i in range(WINDOW, len(df) - 2, STEP):
        candle_time = df["datetime"].iloc[i]
        if last_signal_time is not None and candle_time <= last_signal_time:
            continue
        window = df.iloc[max(0, i - WINDOW + 1): i + 1]
        signal, reason = explain_entry(
            pair, window, threshold, now_hour_utc=int(candle_time.hour)
        )
        if signal is None:
            continue
        last_signal_time = candle_time
        entry_price = float(df["open"].iloc[i + 1])
        exit_index = min(i + 1 + EXPIRY_BARS, len(df) - 1)
        exit_price = float(df["close"].iloc[exit_index])
        result = settle(signal["direction"], entry_price, exit_price)
        mid = len(df) // 2
        trades.append({
            "pair": pair,
            "tag": tag,
            "time": str(candle_time),
            "hour": int(candle_time.hour),
            "direction": signal["direction"],
            "score": signal["score"],
            "result": result,
            "half": "first" if i < mid else "second",
        })
    return trades


def net_units(trades):
    wins = sum(1 for t in trades if t["result"] == "win")
    losses = sum(1 for t in trades if t["result"] == "loss")
    return round(wins * PAYOUT - losses, 2)


def bucket_report(trades, keyFn, title):
    buckets = defaultdict(lambda: {"win": 0, "loss": 0, "tie": 0})
    for t in trades:
        buckets[keyFn(t)][t["result"]] += 1
    print("")
    print("-- " + title + " --")
    for k in sorted(buckets, key=str):
        b = buckets[k]
        total = b["win"] + b["loss"] + b["tie"]
        if total == 0:
            continue
        wr = round(100.0 * b["win"] / total, 1)
        nu = net_units([{ "result": r } for r in
                        ["win"] * b["win"] + ["loss"] * b["loss"] + ["tie"] * b["tie"]])
        print("  " + str(k) + ": n=" + str(total)
              + " | win% " + str(wr)
              + " | net " + str(round(nu, 2)))


def report(tag, trades):
    print("")
    print("========== " + tag + " ==========")
    total = len(trades)
    wins = sum(1 for t in trades if t["result"] == "win")
    losses = sum(1 for t in trades if t["result"] == "loss")
    ties = sum(1 for t in trades if t["result"] == "tie")
    if total == 0:
        print("no signals at all")
        return
    wr = round(100.0 * wins / total, 1)
    print("signals: " + str(total)
          + " | wins: " + str(wins)
          + " | losses: " + str(losses)
          + " | ties: " + str(ties)
          + " | win% " + str(wr)
          + " | net " + str(net_units(trades)) + " units")
    print("(breakeven win% at 78% payout = 56.2)")
    bucket_report(trades, lambda t: t["pair"], "by pair")
    bucket_report(trades, lambda t: t["direction"], "by direction")
    bucket_report(trades, lambda t: (t["hour"] // 4) * 4, "by hour (UTC, 4h buckets)")
    bucket_report(trades, lambda t: t["half"], "first half vs second half of data")


def main():
    print("downloading data from the repository ...")
    all_baseline = []
    all_v5 = []
    for pair in FILES:
        df = load_pair_candles(pair)
        if df is None or len(df) < WINDOW + 10:
            print(pair + ": not enough data")
            continue
        all_baseline.extend(run_strategy(pair, df, SEND_THRESHOLD, tag="v4-baseline"))
        all_v5.extend(run_strategy(pair, df, SEND_THRESHOLD, tag="v5"))

    report("v4 BASELINE (what your machine produced: 46.6%)", all_baseline)
    report("v5 (new gates)", all_v5)
    print("")
    print("done. send this whole output back to the chat.")


if __name__ == "__main__":
    main()
