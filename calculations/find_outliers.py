# -*- coding: utf-8 -*-
"""Поиск подозрительных аномальных выбросов во временных рядах (IQR).

Читает факт-таблицу (НЕ витрины, НЕ перезапускает пайплайн) и для каждого
показателя (id) проверяет значения `indicator` по годам 2013–2024. Значение
вне границ [Q1 − k·IQR, Q3 + k·IQR] помечается как подозрительный выброс.

Скрипт read-only: ничего не пересчитывает и не меняет — только отчёт.

Запуск (из calculations/):
    python find_outliers.py          # порог 1.5 (стандартный «мягкий»)
    python find_outliers.py 3.0      # строже — только экстремальные выбросы

Выход: data/prepared/outliers_iqr.csv (id, name, year, value, границы IQR).
"""
import os
import sys

import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FACT_CSV = os.path.join(BASE, "data", "prepared", "indicators_2013_2024.csv")
FACT_XLSX = os.path.join(BASE, "data", "prepared", "indicators_fact_2013_2024.xlsx")
OUT = os.path.join(BASE, "data", "prepared", "outliers_iqr.csv")


def load_fact() -> pd.DataFrame:
    """Факт-таблица (CSV при наличии, иначе Excel)."""
    if os.path.exists(FACT_CSV):
        return pd.read_csv(FACT_CSV)
    return pd.read_excel(FACT_XLSX)


def detect_outliers(df: pd.DataFrame, k: float = 1.5) -> pd.DataFrame:
    """Возвращает строки-выбросы: id, name, year, value + границы IQR."""
    rows = []
    for iid, grp in df.groupby("id"):
        vals = pd.to_numeric(grp["indicator"], errors="coerce").dropna()
        if len(vals) < 4:
            continue
        q1, q3 = vals.quantile(0.25), vals.quantile(0.75)
        iqr = q3 - q1
        if iqr == 0:
            continue
        lo, hi = q1 - k * iqr, q3 + k * iqr
        for _, r in grp.iterrows():
            v = pd.to_numeric(r["indicator"], errors="coerce")
            if pd.isna(v) or lo <= v <= hi:
                continue
            rows.append({
                "id": iid,
                "name": r.get("name", ""),
                "year": r["year"],
                "value": v,
                "q1": round(q1, 3),
                "q3": round(q3, 3),
                "lower_bound": round(lo, 3),
                "upper_bound": round(hi, 3),
            })
    return pd.DataFrame(rows)


def main() -> None:
    k = float(sys.argv[1]) if len(sys.argv) > 1 else 1.5
    df = load_fact()
    out = detect_outliers(df, k)
    print(f"показателей проверено: {df['id'].nunique()}")
    print(f"выбросов (k={k}): {len(out)}")
    if len(out):
        out = out.sort_values(["id", "year"])
        out.to_csv(OUT, index=False, encoding="utf-8-sig")
        print(f"сохранено: {OUT}")
        print("\nсводка по id (кол-во выбросов):")
        print(out.groupby("id").size().to_string())


if __name__ == "__main__":
    main()
