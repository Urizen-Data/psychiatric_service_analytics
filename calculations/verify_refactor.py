# -*- coding: utf-8 -*-
"""Верификация рефакторинга: сравнивает baseline/ и output_new/ построчно и по SHA-256.

Вывод: ТОЛЬКО_СОВПАДАЮТ (exit 0) или список расхождений (exit 1).
"""
import hashlib
import os
import sys

import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASELINE = os.path.join(BASE, "baseline")
OUTPUT = os.path.join(BASE, "output_new")
FILES = ["indicators.csv", "psychiatry_russia.csv", "psychiatry_regions.csv", "benchmark_mart.csv"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def main():
    problems = []
    for fn in FILES:
        b = os.path.join(BASELINE, fn)
        o = os.path.join(OUTPUT, fn)
        if not (os.path.exists(b) and os.path.exists(o)):
            problems.append(f"{fn}: файл отсутствует (baseline={os.path.exists(b)}, output={os.path.exists(o)})")
            continue
        if sha256(b) == sha256(o):
            print(f"{fn}: OK (SHA-256 совпадает)")
            continue
        bdf = pd.read_csv(b, dtype=str, keep_default_na=False)
        odf = pd.read_csv(o, dtype=str, keep_default_na=False)
        if list(bdf.columns) != list(odf.columns):
            problems.append(f"{fn}: колонки различаются")
            continue
        if bdf.shape != odf.shape:
            problems.append(f"{fn}: размер различается ({bdf.shape} vs {odf.shape})")
            continue
        eq = bdf == odf
        diff = eq[~eq.all(axis=1)]
        for idx in diff.index:
            cols = [c for c in bdf.columns if bdf.at[idx, c] != odf.at[idx, c]]
            problems.append(f"{fn}: строка {idx} различается в колонках {cols}")

    if problems:
        print("\nРАСХОЖДЕНИЯ:")
        for p in problems:
            print("  " + p)
        sys.exit(1)
    print("\nТОЛЬКО_СОВПАДАЮТ")


if __name__ == "__main__":
    main()
