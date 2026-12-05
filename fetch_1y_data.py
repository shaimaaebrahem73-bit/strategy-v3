#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""fetch_1y_data.py - prepares one year of clean M30 data per pair.

Downloads the pre-compiled M30 series from ForexSB's Dukascopy-backed
feed (real-market UTC data), keeps only the LAST ~380 days, converts
the binary format to a clean CSV with a header row, and saves:

    data_1y/EURUSD_1y_M30.csv
    data_1y/USDJPY_1y_M30.csv
    data_1y/AUDCAD_1y_M30.csv

CSV format (ready for any strategy backtest):
    datetime,open,high,low,close,volume
    2025.11.20 00:00,1.08123,1.08145,1.08101,1.08130,938

Run:  python fetch_1y_data.py
Then upload the three files in data_1y/ to the data-long-history
branch of the GitHub repo.
"""

import gzip
import json
import os
import struct
import urllib.request
from datetime import datetime, timedelta, timezone

EPOCH = datetime(2000, 1, 1, tzinfo=timezone.utc)
NOW = datetime.now(timezone.utc)
CUTOFF = NOW - timedelta(days=380)
SYMBOLS = ["EURUSD", "USDJPY", "AUDCAD"]
BASE = "https://data.forexsb.com/datafeed/data/dukascopy/{s}M30.lb.gz"
INFO = "https://data.forexsb.com/datafeed/info/premium.json.gz"
DEFAULT_SCALE = {"EURUSD": 100000, "USDJPY": 1000, "AUDCAD": 100000}
OUT_DIR = "data_1y"


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    print("fetching symbol metadata ...")
    scales = {}
    try:
        raw = gzip.decompress(urllib.request.urlopen(INFO, timeout=60).read())
        info = json.loads(raw.decode("utf-8"))
        for sym in SYMBOLS:
            entry = info.get(sym) if isinstance(info, dict) else None
            if isinstance(entry, dict) and "priceScale" in entry:
                scales[sym] = int(entry["priceScale"])
    except Exception as exc:
        print("metadata lookup failed (" + str(exc) + ") - using default scales")

    for sym in SYMBOLS:
        scale = scales.get(sym, DEFAULT_SCALE.get(sym, 100000))
        url = BASE.format(s=sym)
        print(sym + ": downloading " + url)
        raw = gzip.decompress(urllib.request.urlopen(url, timeout=600).read())
        rec = 28 if len(raw) % 28 == 0 else 24
        fmt = "<7i" if rec == 28 else "<6i"
        rows = []
        for off in range(0, len(raw), rec):
            v = struct.unpack_from(fmt, raw, off)
            dt = EPOCH + timedelta(minutes=v[0])
            if dt < CUTOFF:
                continue
            rows.append((dt, v[1] / scale, v[2] / scale, v[3] / scale,
                         v[4] / scale, v[5]))
        rows.sort(key=lambda r: r[0])
        out_path = os.path.join(OUT_DIR, sym + "_1y_M30.csv")
        with open(out_path, "w", newline="\n", encoding="utf-8") as f:
            f.write("datetime,open,high,low,close,volume\n")
            for r in rows:
                f.write(r[0].strftime("%Y.%m.%d %H:%M") + ","
                        + repr(r[1]) + "," + repr(r[2]) + ","
                        + repr(r[3]) + "," + repr(r[4]) + ","
                        + str(r[5]) + "\n")
        print(sym + ": saved " + str(len(rows)) + " bars -> " + out_path
              + "  (" + str(rows[0][0]) + " .. " + str(rows[-1][0]) + ")")

    print("")
    print("done. upload the three CSV files from the data_1y folder")
    print("to the data-long-history branch of your GitHub repo.")


if __name__ == "__main__":
    main()
