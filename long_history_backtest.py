#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""long_history_backtest.py - the long-data test.

Downloads the full pre-compiled M30 series (~200,000 bars, roughly
11 years) per pair from ForexSB's Dukascopy-backed feed, converts
the binary format to CSV, then backtests the Alliance strategy on
the whole history.

Usage:
    python long_history_backtest.py            # download + backtest
    python long_history_backtest.py skipdl     # backtest only (CSVs exist)

Output CSVs: LONG_<SYMBOL>_M30.csv (next to this script).
Data is real-market Dukascopy pricing in UTC - NOT your broker's
OTC feed. Results measure whether the strategy logic has any edge
on the real market at all.
"""

import gzip
import json
import os
import struct
import sys
import urllib.request
from collections import defaultdict
from datetime import datetime, timedelta

import pandas as pd

import alliance_strategy as A

DATA_URL = "https://data.forexsb.com/datafeed/data/dukascopy/{sym}{period}.lb.gz"
INFO_URL = "https://data.forexsb.com/datafeed/info/premium.json.gz"
SYMBOLS = ["EURUSD", "USDJPY", "AUDCAD"]
PERIOD = "M30"
EPOCH = datetime(2000, 1, 1)
STEP = 3
PAYOUT = 0.78
EXPIRIES = (1, 2, 3, 4, 6, 8)
DEFAULT_SCALES = {"EURUSD": 100000, "USDJPY": 1000, "AUDCAD": 100000}


def fetch_price_scales():
    try:
        raw = gzip.decompress(urllib.request.urlopen(INFO_URL, timeout=60).read())
        info = json.loads(raw.decode("utf-8"))
        scales = {}
        for sym in SYMBOLS:
            entry = info.get(sym) if isinstance(info, dict) else None
            if isinstance(entry, dict) and "priceScale" in entry:
                scales[sym] = int(entry["priceScale"])
        return scales
    except Exception as exc:
        print("price-scale lookup failed (" + str(exc) + "), using defaults")
        return {}


def download_and_convert(sym, price_scale):
    path = "LONG_" + sym + "_" + PERIOD + ".csv"
    if os.path.exists(path):
        print(sym + ": " + path + " already exists - skipping download")
        return path
    url = DATA_URL.format(sym=sym, period=PERIOD)
    print(sym + ": downloading " + url)
    raw = gzip.decompress(urllib.request.urlopen(url, timeout=300).read())
    rec = 28 if len(raw) % 28 == 0 else 24
    fmt = "<7i" if rec == 28 else "<6i"
    n = len(raw) // rec
    print(sym + ": parsing " + str(n) + " binary bars ...")
    rows = []
    for off in range(0, len(raw), rec):
        vals = struct.unpack_from(fmt, raw, off)
        dt = EPOCH + timedelta(minutes=vals[0])
        rows.append((
            dt,
            vals[1] / price_scale,
            vals[2] / price_scale,
            vals[3] / price_scale,
            vals[4] / price_scale,
            vals[5],
        ))
    df = pd.DataFrame(rows, columns=["datetime", "open", "high", "low", "close", "volume"])
    df = df.drop_duplicates(subset="datetime").sort_values("datetime").reset_index(drop=True)
    df.to_csv(path, index=False, date_format="%Y.%m.%d %H:%M")
    print(sym + ": saved " + str(len(df)) + " bars  ("
          + str(df["datetime"].iloc[0]) + "  ..  " + str(df["datetime"].iloc[-1]) + ")")
    return path


def load_local(sym):
    df = pd.read_csv("LONG_" + sym + "_" + PERIOD + ".csv")
    df["datetime"] = pd.to_datetime(df["datetime"], format="%Y.%m.%d %H:%M")
    return df


def collect_signals(pair, df):
    data = A.build_indicators(df)
    signals = []
    for i in range(A.MIN_WINDOW, len(data) - 10, STEP):
        row = data.iloc[i]
        sig, reason = A.check_signal(pair, data, i, int(row["datetime"].hour))
        if sig is not None:
            signals.append((i, sig))
    print(pair + ": " + str(len(signals)) + " signals over the full history")
    return signals


def trades_for_expiry(pair, df, signals, expiry):
    opens = df["open"].values
    closes = df["close"].values
    times = df["datetime"].values
    mid = len(df) // 2
    trades = []
    cooldown = -1
    for i, sig in signals:
        if i < cooldown:
            continue
        entry = opens[i + 1]
        exit_price = closes[min(i + 1 + expiry, len(df) - 1)]
        d = sig["direction"]
        if d == "CALL":
            res = "win" if exit_price > entry else ("tie" if exit_price == entry else "loss")
        else:
            res = "win" if exit_price < entry else ("tie" if exit_price == entry else "loss")
        ts = pd.Timestamp(times[i])
        trades.append({
            "pair": pair,
            "year": str(ts.year),
            "hour": int(ts.hour),
            "direction": d,
            "score": sig["score"],
            "regime": sig["regime"],
            "expiry": expiry,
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


def report(title, trades):
    print("")
    print("========== " + title + " ==========")
    if not trades:
        print("  no signals")
        return
    wr, n = winrate(trades)
    print("  TOTAL: n=" + str(n) + " | win% " + str(wr) + " | net " + str(net_units(trades)) + " units")
    print("  (breakeven direct win rate at 78% payout = 56.2%)")
    for label, key in (("by pair", "pair"), ("by direction", "direction"), ("by regime", "regime")):
        print("  -- " + label + " --")
        buckets = defaultdict(list)
        for t in trades:
            buckets[t[key]].append(t)
        for k in sorted(buckets, key=str):
            line(str(k), buckets[k])
    print("  -- by year --")
    years = defaultdict(list)
    for t in trades:
        years[t["year"]].append(t)
    for y in sorted(years):
        line(y, years[y])
    print("  -- overfitting guard --")
    line("first half of history", [t for t in trades if t["half"] == "first"])
    line("second half of history", [t for t in trades if t["half"] == "second"])


def main():
    skip_download = len(sys.argv) > 1 and sys.argv[1].lower() == "skipdl"
    scales = DEFAULT_SCALES.copy()
    if not skip_download:
        scales.update(fetch_price_scales())
    for sym in SYMBOLS:
        if not skip_download:
            download_and_convert(sym, scales.get(sym, DEFAULT_SCALES.get(sym, 100000)))

    print("")
    print("building indicators and collecting signals (this can take a few minutes) ...")
    per_pair = {}
    for sym in SYMBOLS:
        df = load_local(sym)
        print(sym + ": loaded " + str(len(df)) + " bars")
        per_pair[sym] = (df, collect_signals(sym, df))

    for expiry in EXPIRIES:
        all_trades = []
        for sym, (df, signals) in per_pair.items():
            all_trades.extend(trades_for_expiry(sym, df, signals, expiry))
        report("ALLIANCE on ~11y data - expiry " + str(expiry) + " bars", all_trades)

    print("")
    print("done. send the whole output back to the chat.")


if __name__ == "__main__":
    main()
