# -*- coding: utf-8 -*-
"""
Раскладывает формулу каждого показателя на ячейки-источники и добавляет колонки:
  name_1..N   — составное название (entity_name | metric_name из psychiatry_all_long / form_30);
  source_1..N — источник «форма, табл., год, стр., гр.»;
  value_1..N  — сырое значение ячейки (value_num).
Максимум компонентов — 2.
"""
import os, json, re
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ALL = os.path.join(BASE, "data", "prepared", "indicators_fact_2013_2024.xlsx")
ETALON = os.path.join(BASE, "data", "raw", "etalon", "Показатели психиатрии  —  2014–2024 (all_tables).xlsx")
MANUAL = os.path.join(BASE, "data", "raw", "reference", "manual_corrections.json")
FORMULAS = os.path.join(BASE, "data", "raw", "reference", "formulas.json")
MARTS = os.path.join(BASE, "data", "marts")
PREPARED = os.path.join(BASE, "data", "prepared")

CELL_RE = re.compile(r"форма\s*(\d+)\s*,\s*табл\.\s*(\d+)\s*,\s*(?:стр\.\s*(\d+)\s*,\s*)?гр\.\s*(\d+)")
PART_MARK = re.compile(r"^[А-Я]\)")
MAXC = 2


def split_parts(t):
    l = [x.strip() for x in t.split("\n") if x.strip()]
    p = [x for x in l if PART_MARK.match(x)]
    return [PART_MARK.sub("", x).strip() for x in p] if p else [t]


# ---------- единый механизм чтения ячеек (формы 10/36/30) ----------
from cells import make_cell_resolver

resolve = make_cell_resolver()


# ---------- формулы ----------
formulas = json.load(open(FORMULAS, encoding="utf-8"))
# те же исправления опечаток docx, что и в build_all_tables
for f in formulas:
    if f["id"] in ("3.23", "3.29", "3.35", "4.23", "4.29", "4.35"):
        f["formula"] = f["formula"].replace("гр.10", "гр.11")

id_cells = {}
source_map = {}
formula_map = {}
for f in formulas:
    parts = split_parts(f["formula"])
    base = "id_" + f["id"]
    eids = [base] if len(parts) == 1 else [base + "." + str(i) for i in range(1, len(parts) + 1)]
    for eid, part in zip(eids, parts):
        refs = []
        for m in CELL_RE.finditer(part):
            k = (int(m.group(1)), m.group(2), m.group(3) or "1", m.group(4))
            if k not in refs:
                refs.append(k)
        id_cells[eid] = refs
        source_map[eid] = "; ".join(f"форма {a}, табл.{b}, стр.{r}, гр.{c}" for a, b, r, c in refs)
        formula_map[eid] = re.sub(r"\s+", " ", part).strip()

# ---------- построение колонок ----------
def fill_from_etalon(my):
    """Заполняет пропуски (NaN) значениями эталона за 2014–2024 (flag='from_etalon').

    Дублирует логику analyze_time_series.py, но встроена сюда намеренно: чтобы
    подстановка не терялась, если build_all_tables.py перезапускается без
    analyze_time_series.py (этот скрипт вызывается всегда при сборке витрины).
    """
    et = pd.read_excel(ETALON)
    et_map = et.set_index(["id", "year"])[["indicator", "denominator"]]
    et_map.columns = ["et_ind", "et_den"]
    my = my.join(et_map, on=["id", "year"])
    prev_flag = (my["flag"].astype(str).fillna("").tolist()
                 if "flag" in my.columns else [""] * len(my))
    flags = []
    n = 0
    for idx in my.index:
        year = my.at[idx, "year"]
        missing = pd.isna(my.at[idx, "indicator"])
        et_ind = my.at[idx, "et_ind"]
        if year >= 2014 and missing and pd.notna(et_ind):
            scale = my.at[idx, "scale"]
            den = my.at[idx, "et_den"]
            my.at[idx, "indicator"] = et_ind
            my.at[idx, "denominator"] = den
            my.at[idx, "numerator"] = (et_ind * den / scale
                                       if pd.notna(scale) and scale != 0 else np.nan)
            flags.append("from_etalon")
            n += 1
        elif prev_flag[idx] == "from_etalon":
            flags.append("from_etalon")  # сохранить прежний флаг
        else:
            flags.append("")
    my["flag"] = flags
    my = my.drop(columns=["et_ind", "et_den"], errors="ignore")
    return my


def apply_manual_corrections(my):
    """Применяет ручные правки (id, year) → numerator/denominator из аудита «комментарии к данным».

    Числитель в наших данных уже исправлен; фактически правятся редкие расхождения
    в знаменателе (среднегодовая численность). Строки с изменением помечаются
    flag='manual', показатель пересчитывается.
    """
    corrections = json.load(open(MANUAL, encoding="utf-8"))
    corr = {(c["id"], int(c["year"])): c for c in corrections}
    my = my.copy()
    if "flag" not in my.columns:
        my["flag"] = ""
    n_changed = 0
    for idx in my.index:
        c = corr.get((my.at[idx, "id"], int(my.at[idx, "year"])))
        if c is None:
            continue
        changed = False
        if ("numerator" in c and pd.notna(c["numerator"])
                and abs(my.at[idx, "numerator"] - c["numerator"]) > 1e-6):
            my.at[idx, "numerator"] = c["numerator"]
            changed = True
        if ("denominator" in c and pd.notna(c["denominator"])
                and abs(my.at[idx, "denominator"] - c["denominator"]) > 1e-6):
            my.at[idx, "denominator"] = c["denominator"]
            changed = True
        if changed:
            num = my.at[idx, "numerator"]
            den = my.at[idx, "denominator"]
            scale = my.at[idx, "scale"]
            if pd.notna(num) and pd.notna(den) and den != 0 and pd.notna(scale):
                my.at[idx, "indicator"] = num / den * scale
            my.at[idx, "flag"] = "manual"
            n_changed += 1
    return my


my = pd.read_excel(ALL)
my = fill_from_etalon(my)
my = apply_manual_corrections(my)
if "source" not in my.columns:
    my["source"] = my["id"].map(source_map)
if "formula" not in my.columns:
    my["formula"] = my["id"].map(formula_map)
if "row_values" not in my.columns:
    my["row_values"] = np.nan
for k in range(1, MAXC + 1):
    my[f"name_{k}"] = ""
    my[f"source_{k}"] = ""
    my[f"value_{k}"] = np.nan

cell_warnings = []
for idx in my.index:
    iid = my.at[idx, "id"]
    year = my.at[idx, "year"]
    for k, (f, t, r, c) in enumerate(id_cells.get(iid, []), start=1):
        if k > MAXC:
            break
        res = resolve(f, t, r, c, year)
        if res["status"] != "ok":
            cell_warnings.append(f"{iid}/{year}: {res['warning']}")
        my.at[idx, f"name_{k}"] = res["label"]
        my.at[idx, f"source_{k}"] = f"форма {f}, табл.{t}, год {year}, стр.{res['row']}, гр.{res['col']}"
        my.at[idx, f"value_{k}"] = res["value"]
if cell_warnings:
    print(f"\nне разрешено ячеек (missing/ambiguous): {len(cell_warnings)}")
    for w in cell_warnings[:50]:
        print("  ", w)

cols = ["id", "name", "short_name", "year", "indicator", "numerator", "denominator",
        "scale", "flag", "source", "formula"]
for k in range(1, MAXC + 1):
    cols += [f"name_{k}", f"source_{k}", f"value_{k}"]
cols += ["row_values"]
my = my[cols]
my.to_excel(ALL, index=False)
my.to_csv(os.path.join(PREPARED, "indicators_2013_2024.csv"), index=False, encoding="utf-8-sig")
print("добавлены колонки компонентов (максимум", MAXC, "ячеек)")
