# -*- coding: utf-8 -*-
"""
Пересчитывает indicator / numerator / denominator из колонки row_values
(ручные сырые значения из отчётов, через «; » если ячеек несколько).

Правило:
  - числитель — значения из row_values, подставленные в формулу;
  - знаменатель-население — берётся уже имеющийся знаменатель;
  - знаменатель-ячейка (отношения, структура) — тоже из row_values.
"""
import os
import json
import re
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ALL = os.path.join(BASE, "data", "prepared", "indicators_fact_2013_2024.xlsx")
FORMULAS = os.path.join(BASE, "data", "raw", "reference", "formulas.json")

CELL_RE = re.compile(r"форма\s*(\d+)\s*,\s*табл\.\s*(\d+)\s*,\s*(?:стр\.\s*(\d+)\s*,\s*)?гр\.\s*(\d+)")
POP_RE = re.compile(r"Среднегодовая численность[^*/]*")
PART_MARK = re.compile(r"^[А-Я]\)")


def split_parts(ftext):
    lines = [ln.strip() for ln in ftext.split("\n") if ln.strip()]
    parts = [ln for ln in lines if PART_MARK.match(ln)]
    if parts:
        return [PART_MARK.sub("", p).strip() for p in parts]
    return [ftext]


def safe_eval(expr):
    expr = expr.replace(",", ".")
    expr = re.sub(r"[^0-9+\-*/().]", " ", expr)
    expr = expr.replace(" ", "")
    out, stack = [], []
    for ch in expr:
        if ch == "(":
            stack.append(len(out)); out.append(ch)
        elif ch == ")":
            if stack:
                stack.pop(); out.append(ch)
        else:
            out.append(ch)
    for idx in reversed(stack):
        out.pop(idx)
    expr = "".join(out)
    try:
        return float(eval(expr))
    except Exception:
        return np.nan


def scale_of(part):
    p = re.sub(r"\s+", "", part)  # убрать пробелы (формулы вида «*100» и «* 100»)
    if "*100000" in p:
        return 100000
    if "*10000" in p:
        return 10000
    if "*1000" in p:
        return 1000
    if "*100" in p:
        return 100
    return 1


def strip_scale(expr, scale):
    if scale != 1:
        expr = re.sub(r"\*\s*" + str(scale) + r"\s*%?\s*$", "", expr)
    return expr


# карта id -> формула (часть)
formulas = json.load(open(FORMULAS, encoding="utf-8"))
id_formula = {}
for f in formulas:
    docx_id = f["id"]
    parts = split_parts(f["formula"])
    base = "id_" + docx_id
    eids = [base] if len(parts) == 1 else [base + "." + str(i) for i in range(1, len(parts) + 1)]
    for eid, part in zip(eids, parts):
        id_formula[eid] = part


my = pd.read_excel(ALL)
if "row_values" not in my.columns:
    my["row_values"] = np.nan

n = 0
for idx in my.index:
    rv = my.at[idx, "row_values"]
    if pd.isna(rv) or str(rv).strip() == "":
        continue
    iid = my.at[idx, "id"]
    part = id_formula.get(iid, "")
    if not part or "/" not in part:
        continue
    scale = scale_of(part)
    expr = strip_scale(part, scale)
    num_expr, den_expr = expr.split("/", 1)

    refs = []
    for m in CELL_RE.finditer(part):
        key = (m.group(1), m.group(2), m.group(3) or "1", m.group(4))
        if key not in refs:
            refs.append(key)
    vals = [v.strip() for v in str(rv).replace(",", ".").split(";") if v.strip()]

    if not refs:
        # формула-отношение показателей (напр. id_7.7 = «Показатель 2.2 / показатель 7.2»):
        # row_values — это готовые значения числителя и знаменателя (индикаторы-операнды)
        try:
            num = float(vals[0]) if len(vals) >= 1 else np.nan
            den = float(vals[1]) if len(vals) >= 2 else np.nan
        except ValueError:
            num = den = np.nan
    else:
        raw = {}
        for i in range(min(len(refs), len(vals))):
            try:
                raw[refs[i]] = float(vals[i])
            except ValueError:
                raw[refs[i]] = np.nan

        def rc(m):
            key = (m.group(1), m.group(2), m.group(3) or "1", m.group(4))
            return str(raw.get(key, np.nan))

        num = safe_eval(CELL_RE.sub(rc, num_expr))
        if POP_RE.search(den_expr):
            den = my.at[idx, "denominator"]
        else:
            den = safe_eval(CELL_RE.sub(rc, den_expr))

    if pd.notna(num) and pd.notna(den) and den != 0:
        my.at[idx, "numerator"] = num
        my.at[idx, "denominator"] = den
        my.at[idx, "indicator"] = num / den * scale
        my.at[idx, "scale"] = scale
        n += 1

my.to_excel(ALL, index=False)
print("пересчитано строк из row_values:", n)
