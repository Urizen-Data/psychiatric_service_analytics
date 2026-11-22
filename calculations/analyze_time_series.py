# -*- coding: utf-8 -*-
"""
Заполняет пропуски (NaN) в «Показатели психиатрии — 2013–2024 (all_tables)»
значениями из эталона «Показатели психиатрии — 2014–2024 (all_tables)».

Логика:
  - пропуски (NaN) — это просто отсутствие данных в отчёте (не аномалия);
  - для лет 2014–2024 пропуски (если в эталоне есть значение) заполняются из эталона
    с флагом "from_etalon";
  - выявление аномалий ОТКЛЮЧЕНО: значения сверены с отчётами и признаны корректными.
"""
import os, glob
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MY = os.path.join(BASE, "data", "prepared", "indicators_fact_2013_2024.xlsx")
ET = os.path.join(BASE, "data", "raw", "etalon", "Показатели психиатрии  —  2014–2024 (all_tables).xlsx")
OUT = MY  # перезаписать


def detect_missing(s):
    """Пропуски (NaN) — отсутствие данных в отчёте."""
    return pd.to_numeric(s, errors="coerce").isna()


my = pd.read_excel(MY)
et = pd.read_excel(ET)

et_map = et.set_index(["id", "year"])[["indicator", "denominator"]]
et_map.columns = ["et_ind", "et_den"]

my["_missing"] = my.groupby("id")["indicator"].transform(detect_missing)
my = my.join(et_map, on=["id", "year"])

# прежний флаг — чтобы не потерять уже заполненные из эталона строки
prev_flag = my["flag"].astype(str).fillna("").tolist() if "flag" in my.columns else [""] * len(my)

n_from_etalon = 0
flags = []

for idx in my.index:
    year = my.at[idx, "year"]
    missing = bool(my.at[idx, "_missing"])
    et_ind = my.at[idx, "et_ind"]
    if year >= 2014 and missing and pd.notna(et_ind):
        ind = et_ind
        den = my.at[idx, "et_den"]
        scale = my.at[idx, "scale"]
        my.at[idx, "indicator"] = ind
        my.at[idx, "denominator"] = den
        my.at[idx, "numerator"] = ind * den / scale if scale not in (0, np.nan) else np.nan
        flags.append("from_etalon")
        n_from_etalon += 1
    elif prev_flag[idx] == "from_etalon":
        flags.append("from_etalon")  # сохранить прежний
    else:
        flags.append("")

my["flag"] = flags
my = my.drop(columns=["_missing", "et_ind", "et_den"])

# сохранить порядок: базовые + flag + остальные (source, formula, name_N, row_values)
base = ["id", "name", "short_name", "year", "indicator", "numerator", "denominator", "scale", "flag"]
extra = [c for c in my.columns if c not in base]
my = my[base + extra]
my = my.sort_values(["id", "year"]).reset_index(drop=True)

my.to_excel(OUT, index=False)
print(f"заполнено из эталона: {n_from_etalon}")
print("сохранено:", OUT)
