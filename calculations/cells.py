# -*- coding: utf-8 -*-
"""Единый механизм чтения ячеек исходных форм (10/36/30).

Расчёт (build_all_tables), прогноз (forecast) и расшифровка (add_component_details)
должны читать одну и ту же ячейку одним правилом. `make_cell_resolver()` возвращает
функцию `resolve(form, table, row, col, year)`, которая по ссылке
«форма, табл., стр., гр.» отдаёт:

  - value   — числовое значение ячейки (NaN, если ячейки нет);
  - row/col — ФАКТИЧЕСКИЙ адрес ячейки (после сдвигов строк/граф);
  - label   — подпись «entity_name | metric_name» (мода по годам);
  - status  — 'ok' | 'missing' | 'ambiguous';
  - warning — пояснение для missing/ambiguous.

Форма 30: строка резолвится по НАЗВАНИЮ сущности через F30_ENTITY, потому что
номера строк в формах менялись (например, в табл.1100 «психиатры» — это стр.68,
а формула ссылается на старую нумерацию «стр.67», где теперь «профпатологи»).
"""
import glob
import os
import re

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FORMS_1036 = os.path.join(BASE, "data", "processed", "psychiatry_all_long.csv")
FORM30_DIR = os.path.join(BASE, "data", "processed", "form_30_long")

# форма 30: надёжный маппинг строк по названию (номера строк в форме менялись)
F30_ENTITY = {
    (3100, "37"): "психиатрические для взрослых",
    (3100, "38"): "психиатрические для детей",
    (1100, "67"): "психиатры",
    (1100, "68"): "из них участковые",
}

# 2018/2020: в форме 30 табл.3100 сдвиг граф («умерло» 13→14, «койко-дни» 15→17)
COL_SHIFT_F30_3100 = {2018: {"13": "14", "15": "17"}, 2020: {"13": "14", "15": "17"}}

# 2023–2024: в форму 36 добавлена графа «дети, проживающие в ДДИ» → сдвиг граф
COL_SHIFT_2023 = {
    ("2100", "8"): "9", ("2100", "9"): "10", ("2100", "10"): "11",
    ("2110", "10"): "11", ("2180", "7"): "8", ("2300", "10"): "11", ("2300", "11"): "12",
}

# табл.2120/2150: парсер в 2020/2022/2023 нумерует графы с 3 → сдвиг +2
COL_OFFSET_2120_2150 = {2020: 2, 2022: 2, 2023: 2}


def build_row_map_2013(c):
    """Сопоставление строк форм 10/36 за 2013 с нумерацией 2014+.

    В 2013 году нумерация строк в формах отличалась (например, «умственная
    отсталость» — стр.22, ПРНХ — стр.14 вместо 24/15). Сверяем по связке
    ICD-10 + наименование (entity_name) без приписки «сумма строк …»; имя —
    запасной ключ только при уникальности.
    Возвращает {(form, table, row_2014) -> row_2013} для сдвинутых строк.
    """
    def _norm(s):
        s = str(s).lower().replace("ё", "е")
        s = re.sub(r"[^a-zа-я0-9 ]", " ", s)
        return re.sub(r"\s+", " ", s).strip()

    def _key(s):
        return re.sub(r"сумма строк.*$", "", _norm(s)).strip()

    def _icd(v):
        v = _norm(v)
        if not v or v.startswith("сумма") or v == "nan":
            return ""
        return v

    ref = c[c.year >= 2014]
    sub = c[c.year == 2013]
    canon = {}
    for (f, t, r), grp in ref.groupby(["form_number", "table_code", "row_number"]):
        icds = [x for x in grp.icd10.map(_icd) if x]
        icd = pd.Series(icds).mode().iloc[0] if icds else ""
        name = grp.entity_name.astype(str).map(_key).mode().iloc[0]
        canon[(int(f), str(t), str(r))] = (icd, name)
    tup13 = {}
    name13 = {}
    for (f, t), grp in sub.groupby(["form_number", "table_code"]):
        tm = {}
        nm = {}
        for rn, g in grp.groupby("row_number"):
            icd = _icd(g.icd10.iloc[0])
            name = _key(g.entity_name.iloc[0])
            tm.setdefault((icd, name), str(rn))
            nm.setdefault(name, []).append(str(rn))
        tup13[(int(f), str(t))] = tm
        name13[(int(f), str(t))] = nm
    out = {}
    for (f, t, r), (icd, name) in canon.items():
        r13 = tup13.get((f, t), {}).get((icd, name))
        if r13 is None:
            rows = name13.get((f, t), {}).get(name, [])
            if len(rows) == 1:
                r13 = rows[0]
        if r13 is not None and r13 != r:
            out[(f, t, r)] = r13
    return out


def make_cell_resolver():
    """Строит resolve(form, table, row, col, year) -> dict (см. модульный докстринг)."""
    c = pd.read_csv(FORMS_1036)
    c["form_number"] = c.form_number.astype(int)
    c["year"] = c.year.astype(int)
    c["table_code"] = c.table_code.astype(str).str.strip()
    c["row_number"] = c.row_number.astype(str).str.strip()
    c["column_number"] = c.column_number.astype(str).str.strip()
    c = c.drop_duplicates(subset=["form_number", "year", "table_code", "row_number", "column_number"])
    c_idx = c.set_index(["form_number", "year", "table_code", "row_number", "column_number"])["value_num"]

    ROW_2013 = build_row_map_2013(c)

    f30 = pd.concat([pd.read_excel(f) for f in glob.glob(os.path.join(FORM30_DIR, "*.xlsx"))],
                    ignore_index=True)
    f30["form_number"] = f30.form_number.astype(int)
    f30["year"] = f30.year.astype(int)
    f30["table_code"] = f30.table_code.astype(str).str.strip()
    f30["row_number"] = f30.row_number.astype(str).str.strip()
    f30["column_number"] = f30.column_number.astype(str).str.strip()
    f30 = f30.drop_duplicates(subset=["form_number", "year", "table_code", "row_number", "column_number"])
    f30["entity_l"] = f30.entity_name.astype(str).str.strip().str.lower()

    # подпись ячейки (мода по годам) — ключ по ФАКТИЧЕСКОМУ адресу
    src = pd.concat([c, f30], ignore_index=True, sort=False)
    name_map = {}
    for key, grp in src.groupby(["form_number", "table_code", "row_number", "column_number"]):
        nm = grp.entity_name.astype(str) + " | " + grp.metric_name.astype(str)
        name_map[key] = nm.mode().iloc[0] if not nm.mode().empty else nm.iloc[0]

    def _res(form, table, row, col, year):
        form = int(form)
        table = int(table)
        row = str(row)
        col = str(col)

        if form == 30:
            ent = F30_ENTITY.get((table, row))
            if ent is None:
                return {"value": np.nan, "row": row, "col": col, "label": "", "status": "missing",
                        "warning": f"F30_ENTITY: нет маппинга для табл.{table} стр.{row}"}
            actual_col = col
            if table == 3100 and year in COL_SHIFT_F30_3100:
                actual_col = COL_SHIFT_F30_3100[year].get(col, col)
            sub = f30[(f30.table_code == str(table)) & (f30.year == year) &
                      (f30.entity_l == ent) & (f30.column_number == actual_col)]
            if len(sub) == 0:
                return {"value": np.nan, "row": row, "col": actual_col, "label": "", "status": "missing",
                        "warning": f"форма 30 табл.{table} '{ent}' гр.{actual_col} не найдена за {year}"}
            if len(sub) > 1:
                addrs = "; ".join(f"{r.row_number}/{r.column_number}" for _, r in sub.iterrows())
                return {"value": np.nan, "row": row, "col": actual_col, "label": "", "status": "ambiguous",
                        "warning": f"форма 30 табл.{table} '{ent}' гр.{actual_col} за {year}: {len(sub)} совпадений ({addrs})"}
            r0 = sub.iloc[0]
            actual_row = str(r0.row_number)
            label = name_map.get((30, str(table), actual_row, actual_col), "")
            val = float(r0.value_num) if pd.notna(r0.value_num) else np.nan
            return {"value": val, "row": actual_row, "col": actual_col, "label": label,
                    "status": "ok", "warning": ""}

        # формы 10/36
        actual_row = row
        if year == 2013 and form in (10, 36):
            actual_row = ROW_2013.get((form, str(table), str(row)), row)
        actual_col = col
        if year in (2023, 2024) and form == 36:
            actual_col = COL_SHIFT_2023.get((str(table), str(col)), col)
        if form == 36 and str(table) in ("2120", "2150") and year in COL_OFFSET_2120_2150:
            actual_col = str(int(actual_col) + COL_OFFSET_2120_2150[year])
        try:
            val = float(c_idx.loc[(form, year, str(table), actual_row, actual_col)])
        except KeyError:
            val = np.nan
        label = name_map.get((form, str(table), actual_row, actual_col), "")
        status = "ok" if pd.notna(val) else "missing"
        warning = "" if status == "ok" else \
            f"форма {form} табл.{table} стр.{actual_row} гр.{actual_col} не найдена за {year}"
        return {"value": val, "row": actual_row, "col": actual_col, "label": label,
                "status": status, "warning": warning}

    return _res

