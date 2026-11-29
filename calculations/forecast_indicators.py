# -*- coding: utf-8 -*-
"""
Прогноз показателей психиатрической службы до 2030 года.

Архитектура:
  1) справочник показателей строится из формул: тип знаменателя (население/ячейка/показатель),
     группа населения или ячейки, масштаб, признак is_proportion (доля части в целом);
  2) исходные ячейки форм (число случаев и т.п.) прогнозируются ОДИН раз и используются
     во всех показателях, где встречаются;
  3) знаменатели-население берутся из единого прогноза population_avg_forecast_2030.csv;
  4) проверка — walk-forward всей цепочки (ячейка → показатель), MAE по горизонтам.

Выход (новые файлы, исходники не меняются):
  data/prepared/indicator_reference.csv        — справочник показателей
  data/prepared/indicators_forecast_2030.csv   — прогноз 2025–2030
  data/prepared/indicators_forecast_validation.csv — диагностика
"""
import os, re, json, glob
import numpy as np
import pandas as pd

from forecast_models import forecast_series, select_model, build_model, label

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MARTS = os.path.join(BASE, "data", "marts")
PREPARED = os.path.join(BASE, "data", "prepared")
FORMULAS = os.path.join(BASE, "data", "raw", "reference", "formulas.json")
ALL = os.path.join(BASE, "data", "prepared", "indicators_fact_2013_2024.xlsx")
POP_AVG = os.path.join(PREPARED, "population_avg_forecast_2030.csv")
FORMS_1036 = os.path.join(BASE, "data", "processed", "psychiatry_all_long.csv")
FORM30_DIR = os.path.join(BASE, "data", "processed", "form_30_long")

REFERENCE = os.path.join(PREPARED, "indicator_reference.csv")
FORECAST = os.path.join(PREPARED, "indicators_forecast_2030.csv")
VALIDATION = os.path.join(PREPARED, "indicators_forecast_validation.csv")

FORECAST_YEARS = [2025, 2026, 2027, 2028, 2029, 2030]
HORIZON = 6

CELL_RE = re.compile(r"форма\s*(\d+)\s*,\s*табл\.\s*(\d+)\s*,\s*(?:стр\.\s*(\d+)\s*,\s*)?гр\.\s*(\d+)")
POP_RE = re.compile(r"Среднегодовая численность[^*/]*")
IND_RE = re.compile(r"[Пп]оказатель\s*([\d.]+)")
PART_MARK = re.compile(r"^[А-Я]\)")

# форма 30: маппинг строк по названию (номера строк менялись)
F30_ENTITY = {
    (3100, "37"): "психиатрические для взрослых",
    (3100, "38"): "психиатрические для детей",
    (1100, "67"): "психиатры",
    (1100, "68"): "из них участковые",
}

# 2018/2020: в форме 30 табл.3100 сдвиг граф («умерло» 13→14, «койко-дни» 15→17)
COL_SHIFT_F30_3100 = {2018: {"13": "14", "15": "17"}, 2020: {"13": "14", "15": "17"}}

# частоты на 100, где числитель — поток за год, знаменатель — запас (НЕ доли)
NOT_PROPORTION = {"id_7.2", "id_7.3", "id_7.4", "id_7.5", "id_7.8"}


def split_parts(ftext):
    lines = [ln.strip() for ln in ftext.split("\n") if ln.strip()]
    parts = [ln for ln in lines if PART_MARK.match(ln)]
    return [PART_MARK.sub("", p).strip() for p in parts] if parts else [ftext]


def scale_of(part):
    p = re.sub(r"\s+", "", part)
    for k in [100000, 10000, 1000, 100]:
        if "*" + str(k) in p:
            return k
    return 1


def strip_scale(expr, scale):
    if scale != 1:
        expr = re.sub(r"\*\s*" + str(scale) + r"\s*%?\s*$", "", expr)
    return expr


def pop_key(phrase):
    """Группа населения → имя колонки population_avg_forecast_2030.csv."""
    for w, k in [("мужского", "male"), ("женского", "female"), ("городского", "urban"),
                 ("сельского", "rural"), ("взрослого", "adult"), ("детского", "child")]:
        if w in phrase:
            return k
    m = re.search(r"от\s*(\d+)\s*до\s*(\d+)\s*лет", phrase)
    if m:
        a, b = int(m.group(1)), int(m.group(2))
        mp = {(0, 14): "0–14", (15, 17): "15–17", (18, 19): "18–19", (20, 39): "20–39", (40, 59): "40–59"}
        if (a, b) in mp:
            return mp[(a, b)]
    if "60 лет и старше" in phrase:
        return "60 и старше"
    return "total"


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


# ------------------------- модели рядов (в forecast_models.py) -------------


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


# ---------------------- загрузка ячеек форм ----------------------
def load_cell_lookup():
    c = pd.read_csv(FORMS_1036)
    c["form_number"] = c.form_number.astype(int)
    c["year"] = c.year.astype(int)
    c["table_code"] = c.table_code.astype(str).str.strip()
    c["row_number"] = c.row_number.astype(str).str.strip()
    c["column_number"] = c.column_number.astype(str).str.strip()
    c = c.drop_duplicates(subset=["form_number", "year", "table_code", "row_number", "column_number"])
    c_idx = c.set_index(["form_number", "year", "table_code", "row_number", "column_number"])["value_num"]

    ROW_2013 = build_row_map_2013(c)

    # 2023–2024: в форму 36 добавлена графа «дети, проживающие в ДДИ», из-за чего
    # последующие графы сдвинулись на +1 (сверка по metric_name). Маппинг граф,
    # используемых в формулах (нумерация 2014–2022), -> фактическая графа 2023/2024.
    COL_SHIFT_2023 = {
        ("2100", "8"): "9",
        ("2100", "9"): "10",
        ("2100", "10"): "11",
        ("2110", "10"): "11",
        ("2180", "7"): "8",
        ("2300", "10"): "11",
        ("2300", "11"): "12",
    }

    # Парсер по-разному нумерует графы табл.2120/2150: в 2020/2022/2023 (xlsx) графы
    # начинаются с 3, в остальные годы — с 1. Формулы используют 1-базовую нумерацию,
    # поэтому для этих лет нужен сдвиг +2 (сверка по metric_name).
    COL_OFFSET_2120_2150 = {2020: 2, 2022: 2, 2023: 2}

    f30 = pd.concat([pd.read_excel(f) for f in glob.glob(os.path.join(FORM30_DIR, "*.xlsx"))],
                    ignore_index=True)
    f30["form_number"] = f30.form_number.astype(int)
    f30["year"] = f30.year.astype(int)
    f30["table_code"] = f30.table_code.astype(str).str.strip()
    f30["row_number"] = f30.row_number.astype(str).str.strip()
    f30["column_number"] = f30.column_number.astype(str).str.strip()
    f30 = f30.drop_duplicates(subset=["form_number", "year", "table_code", "row_number", "column_number"])
    f30["entity_l"] = f30.entity_name.astype(str).str.strip().str.lower()

    def cell(form, table, row, col, year):
        if form == 30:
            ent = F30_ENTITY.get((int(table), str(row)))
            if ent:
                # 2018/2020: сдвиг граф табл.3100 («умерло» 13→14, «койко-дни» 15→17)
                if int(table) == 3100 and year in COL_SHIFT_F30_3100:
                    col = COL_SHIFT_F30_3100[year].get(str(col), col)
                sub = f30[(f30.table_code == str(table)) & (f30.year == year) &
                          (f30.entity_l == ent) & (f30.column_number == str(col))]
                if len(sub):
                    return float(sub.value_num.iloc[0])
            return np.nan
        # 2013: нумерация строк форм 10/36 отличалась от 2014+ — подставляем верную строку
        if year == 2013 and form in (10, 36):
            row = ROW_2013.get((int(form), str(table), str(row)), row)
        # 2023/2024: в форме 36 добавлена графа «дети ДДИ» — сдвиг последующих граф
        if year in (2023, 2024) and form == 36:
            col = COL_SHIFT_2023.get((str(table), str(col)), col)
        # табл.2120/2150: парсер в 2020/2022/2023 нумерует графы с 3 — сдвиг +2
        if form == 36 and str(table) in ("2120", "2150") and year in COL_OFFSET_2120_2150:
            col = str(int(col) + COL_OFFSET_2120_2150[year])
        try:
            return float(c_idx.loc[(form, year, str(table), str(row), str(col))])
        except KeyError:
            return np.nan

    return cell


# ---------------------- справочник показателей ----------------------
def build_reference(formulas):
    refs = []
    for f in formulas:
        parts = split_parts(f["formula"])
        base = "id_" + f["id"]
        eids = [base] if len(parts) == 1 else [base + "." + str(i) for i in range(1, len(parts) + 1)]
        for eid, part in zip(eids, parts):
            sc = scale_of(part)
            expr = strip_scale(part, sc)
            rec = {"id": eid, "scale": sc, "den_type": "none", "pop_group": "",
                   "num_expr": "", "den_expr": "", "is_proportion": False}
            if "/" in expr:
                num_expr, den_expr = expr.split("/", 1)
                rec["num_expr"] = num_expr.strip()
                rec["den_expr"] = den_expr.strip()
                ind_num = IND_RE.findall(num_expr)
                ind_den = IND_RE.findall(den_expr)
                pop_phrase = POP_RE.findall(den_expr)
                den_cells = CELL_RE.findall(den_expr)
                if ind_den:
                    rec["den_type"] = "indicator"
                    rec["den_indicator"] = "id_" + ind_den[0]
                    rec["num_indicator"] = "id_" + ind_num[0] if ind_num else ""
                elif pop_phrase:
                    rec["den_type"] = "population"
                    rec["pop_group"] = pop_key(pop_phrase[0])
                elif den_cells:
                    rec["den_type"] = "cell"
                else:
                    rec["den_type"] = "special"
            # is_proportion: доли части в целом (по умолчанию для scale=100, кроме частот на 100)
            if sc == 100 and eid not in NOT_PROPORTION:
                rec["is_proportion"] = True
            refs.append(rec)
    return refs


# ---------------------------- основная логика ----------------------------
def main():
    formulas = json.load(open(FORMULAS, encoding="utf-8"))
    for f in formulas:
        if f["id"] in ("3.23", "3.29", "3.35", "4.23", "4.29", "4.35"):
            f["formula"] = f["formula"].replace("гр.10", "гр.11")

    refs = build_reference(formulas)

    # имена/источники из таблицы факта
    my = pd.read_excel(ALL)
    meta = my.drop_duplicates("id")[["id", "name", "short_name", "source", "formula"]]
    fact = my[my.year <= 2024].copy()
    fact_ind = fact.set_index(["id", "year"])["indicator"].to_dict()
    fact_den = fact.set_index(["id", "year"])["denominator"].to_dict()

    # знаменатели-население из единого прогноза
    pavg = pd.read_csv(POP_AVG)
    pop_den = {int(r["year"]): r.to_dict() for _, r in pavg.iterrows()}

    # ячейки форм
    cell_lookup = load_cell_lookup()

    # уникальные ячейки (числители + знаменатели-ячейки)
    unique_cells = set()
    for ref in refs:
        for m in CELL_RE.finditer(ref["num_expr"]):
            unique_cells.add((int(m.group(1)), m.group(2), m.group(3) or "1", m.group(4)))
        if ref["den_type"] == "cell":
            for m in CELL_RE.finditer(ref["den_expr"]):
                unique_cells.add((int(m.group(1)), m.group(2), m.group(3) or "1", m.group(4)))

    # прогноз каждой ячейки ОДИН раз
    fact_years = list(range(2013, 2025))
    fc_cells = {}
    cell_model = {}
    for key in sorted(unique_cells):
        f, t, r, c = key
        vals = [cell_lookup(f, t, r, c, y) for y in fact_years]
        fc, best, _, _ = forecast_series(fact_years, vals, FORECAST_YEARS, HORIZON)
        fc_cells[key] = {y: (max(0.0, v) if pd.notna(v) else np.nan)
                         for y, v in zip(FORECAST_YEARS, fc)}
        cell_model[key] = label(best) if best else "недостаточно данных"

    def cell_fn(f, t, r, c, year):
        if year <= 2024:
            return cell_lookup(f, t, r, c, year)
        return fc_cells.get((f, t, r, c), {}).get(year, np.nan)

    def eval_expr(expr, year):
        def rc(m):
            v = cell_fn(int(m.group(1)), m.group(2), m.group(3) or "1", m.group(4), year)
            return str(v) if pd.notna(v) else "nan"
        return safe_eval(CELL_RE.sub(rc, expr))

    # индикаторы-зависимости (id_7.7 = id_2.2 / id_7.2) — вычисляются после основных
    ind_fc = {}  # eid -> {year: indicator}
    rows = []
    for ref in refs:
        name = meta.loc[meta.id == ref["id"], "name"]
        name = name.iloc[0] if len(name) else ""
        short = meta.loc[meta.id == ref["id"], "short_name"]
        short = short.iloc[0] if len(short) else ""
        src = meta.loc[meta.id == ref["id"], "source"]
        src = src.iloc[0] if len(src) else ""
        fml = meta.loc[meta.id == ref["id"], "formula"]
        fml = fml.iloc[0] if len(fml) else ""
        if ref["den_type"] == "indicator":
            # зависимый показатель — заполним после первого прохода
            continue
        for y in FORECAST_YEARS:
            num = eval_expr(ref["num_expr"], y) if ref["num_expr"] else np.nan
            if pd.notna(num):
                num = max(0.0, num)
            if ref["den_type"] == "population":
                den = pop_den[y].get(ref["pop_group"], np.nan)
            elif ref["den_type"] == "cell":
                den = eval_expr(ref["den_expr"], y)
            else:
                den = np.nan
            if ref["is_proportion"] and pd.notna(num) and pd.notna(den):
                num = min(num, den)  # доля не может превышать 100%
            ind = num / den * ref["scale"] if (pd.notna(num) and pd.notna(den) and den != 0) else np.nan
            ind_fc.setdefault(ref["id"], {})[y] = ind
            rows.append(dict(id=ref["id"], name=name, short_name=short, year=y,
                             indicator=ind, numerator=num, denominator=den,
                             scale=ref["scale"], flag="forecast_2030",
                             is_proportion=ref["is_proportion"], den_type=ref["den_type"],
                             pop_group=ref["pop_group"], source=src, formula=fml,
                             forecast_model="ячейки формы"))

    # зависимые показатели (id_7.7 и подобные)
    dep_rows = []
    for ref in refs:
        if ref["den_type"] != "indicator":
            continue
        num_id = ref.get("num_indicator", "")
        den_id = ref.get("den_indicator", "")
        name = meta.loc[meta.id == ref["id"], "name"]
        name = name.iloc[0] if len(name) else ""
        short = meta.loc[meta.id == ref["id"], "short_name"]
        short = short.iloc[0] if len(short) else ""
        for y in FORECAST_YEARS:
            num = ind_fc.get(num_id, {}).get(y, np.nan)
            den = ind_fc.get(den_id, {}).get(y, np.nan)
            ind = num / den * ref["scale"] if (pd.notna(num) and pd.notna(den) and den != 0) else np.nan
            ind_fc.setdefault(ref["id"], {})[y] = ind
            dep_rows.append(dict(id=ref["id"], name=name, short_name=short, year=y,
                                 indicator=ind, numerator=num, denominator=den,
                                 scale=ref["scale"], flag="forecast_2030",
                                 is_proportion=ref["is_proportion"], den_type=ref["den_type"],
                                 pop_group="", source="", formula="показатель "
                                 + num_id.replace("id_", "") + " / показатель " + den_id.replace("id_", ""),
                                 forecast_model="производный"))

    # fallback: показатели с факт-данными, но без доступных ячеек → прямой прогноз показателя
    fallback_rows = []
    for ref in refs:
        if ref["den_type"] == "indicator":
            continue
        eid = ref["id"]
        if any(pd.notna(ind_fc.get(eid, {}).get(y)) for y in FORECAST_YEARS):
            continue
        hist = [(y, fact_ind[(eid, y)]) for y in fact_years
                if (eid, y) in fact_ind and pd.notna(fact_ind[(eid, y)])]
        if len(hist) < 2:
            continue
        fc, best, _, _ = forecast_series([h[0] for h in hist], [h[1] for h in hist], FORECAST_YEARS, HORIZON,
                                         lower=0.0, upper=100.0 if ref["is_proportion"] else None)
        # ограничение: доли — 0–100 %, прочие показатели — неотрицательные
        if ref["is_proportion"]:
            fc = [min(100.0, max(0.0, v)) if pd.notna(v) else np.nan for v in fc]
        else:
            fc = [max(0.0, v) if pd.notna(v) else np.nan for v in fc]
        ind_fc[eid] = {y: fc[i] for i, y in enumerate(FORECAST_YEARS)}
        name = meta.loc[meta.id == eid, "name"]
        name = name.iloc[0] if len(name) else ""
        short = meta.loc[meta.id == eid, "short_name"]
        short = short.iloc[0] if len(short) else ""
        src = meta.loc[meta.id == eid, "source"]
        src = src.iloc[0] if len(src) else ""
        fml = meta.loc[meta.id == eid, "formula"]
        fml = fml.iloc[0] if len(fml) else ""
        for i, y in enumerate(FORECAST_YEARS):
            fallback_rows.append(dict(id=eid, name=name, short_name=short, year=y,
                                      indicator=fc[i],
                                      numerator=np.nan, denominator=np.nan,
                                      scale=ref["scale"], flag="forecast_2030",
                                      is_proportion=ref["is_proportion"], den_type="direct",
                                      pop_group="", source=src, formula=fml,
                                      forecast_model=label(best) if best else None))

    fcdf = pd.DataFrame(rows + dep_rows + fallback_rows)
    # убрать дубли (id, year): прямой прогноз (fallback) приоритетнее, чем ячейки с NaN
    fcdf = (fcdf.sort_values("indicator", na_position="last")
                .drop_duplicates(["id", "year"], keep="first"))

    # ------------------- walk-forward валидация всей цепочки -------------------
    def forecast_from(years, values, start_year, H):
        a = [(t, v) for t, v in zip(years, values) if pd.notna(v) and t <= start_year]
        if len(a) < 2:
            return None, "недостаточно данных"
        best, _, _ = select_model([x[0] for x in a], [x[1] for x in a], H)
        if best is None:
            return None, "недостаточно данных"
        target = list(range(start_year + 1, start_year + 1 + H))
        fc = build_model(*best)([t for t, _ in a], [v for _, v in a], target)
        return {ty: (max(0.0, v) if pd.notna(v) else np.nan) for ty, v in zip(target, fc)}, label(best)

    def eval_expr_cells(expr, year, cells_dict):
        def rc(m):
            v = cells_dict.get((int(m.group(1)), m.group(2), m.group(3) or "1", m.group(4)), {}).get(year, np.nan)
            return str(v) if pd.notna(v) else "nan"
        return safe_eval(CELL_RE.sub(rc, expr))

    starts = [2017, 2018, 2019, 2020, 2021]
    # прогноз ячеек для каждой точки старта (один раз, не на каждый показатель)
    cells_by_start = {}
    for S in starts:
        cells_S = {}
        for key in unique_cells:
            f, t, r, c = key
            vals = [cell_lookup(f, t, r, c, y) for y in fact_years]
            fc, _ = forecast_from(fact_years, vals, S, HORIZON)
            cells_S[key] = fc or {}
        cells_by_start[S] = cells_S

    sigma_by_id = {}
    val_rows = []
    for ref in refs:
        if ref["den_type"] == "indicator":
            continue
        eid = ref["id"]
        errs_chain, errs_base = [], []
        errs_h = {h: [] for h in range(1, HORIZON + 1)}
        for S in starts:
            cells_S = cells_by_start[S]
            test_years = [y for y in range(S + 1, min(S + HORIZON, 2024) + 1)]
            for y in test_years:
                if (eid, y) not in fact_ind or pd.isna(fact_ind[(eid, y)]):
                    continue
                num = eval_expr_cells(ref["num_expr"], y, cells_S) if ref["num_expr"] else np.nan
                if pd.notna(num):
                    num = max(0.0, num)
                if ref["den_type"] == "population":
                    den = fact_den.get((eid, y), np.nan)
                elif ref["den_type"] == "cell":
                    den = eval_expr_cells(ref["den_expr"], y, cells_S)
                else:
                    den = np.nan
                if ref["is_proportion"] and pd.notna(num) and pd.notna(den):
                    num = min(num, den)
                pred = num / den * ref["scale"] if (pd.notna(num) and pd.notna(den) and den != 0) else np.nan
                if pd.notna(pred):
                    errs_chain.append(abs(pred - fact_ind[(eid, y)]))
                    errs_h[y - S].append(fact_ind[(eid, y)] - pred)
                hist_ind = [fact_ind[(eid, yy)] for yy in range(2013, S + 1)
                            if (eid, yy) in fact_ind and pd.notna(fact_ind[(eid, yy)])]
                if hist_ind:
                    errs_base.append(abs(hist_ind[-1] - fact_ind[(eid, y)]))
        sigma_by_id[eid] = {h: float(np.sqrt(np.mean(np.square(r)))) for h, r in errs_h.items() if len(r) >= 2}
        name = meta.loc[meta.id == eid, "name"]
        name = name.iloc[0] if len(name) else ""
        val_rows.append(dict(id=eid, name=name, scale=ref["scale"], den_type=ref["den_type"],
                             chain_mae=round(float(np.mean(errs_chain)), 3) if errs_chain else None,
                             baseline_mae=round(float(np.mean(errs_base)), 3) if errs_base else None,
                             n_validation=len(errs_chain)))

    valdf = pd.DataFrame(val_rows)

    # --- интервалы для «прямых» показателей (ячейки недоступны): walk-forward по самому ряду ---
    direct_ids = set(fcdf[fcdf.den_type == "direct"].id)
    for eid in direct_ids:
        hist = [(y, fact_ind[(eid, y)]) for y in fact_years
                if (eid, y) in fact_ind and pd.notna(fact_ind[(eid, y)])]
        if len(hist) < 4:
            continue
        errs_h = {h: [] for h in range(1, HORIZON + 1)}
        for S in starts:
            fc, _ = forecast_from([t for t, _ in hist], [v for _, v in hist], S, HORIZON)
            if fc is None:
                continue
            for ty, v in hist:
                if S < ty <= S + HORIZON and ty <= 2024 and ty in fc and pd.notna(fc[ty]):
                    errs_h[ty - S].append(v - fc[ty])
        sigma_by_id[eid] = {h: float(np.sqrt(np.mean(np.square(r)))) for h, r in errs_h.items() if len(r) >= 2}

    # --- интервалы в выходную таблицу (95% = ±1.96·RMSE по горизонту) ---
    def interval(row):
        eid = row["id"]
        y = int(row["year"])
        sig = sigma_by_id.get(eid, {}).get(y - 2024)
        if sig and pd.notna(row["indicator"]):
            lo = row["indicator"] - 1.96 * sig
            hi = row["indicator"] + 1.96 * sig
            if row.get("is_proportion"):
                lo = min(100.0, max(0.0, lo))
                hi = min(100.0, max(0.0, hi))
            else:
                lo = max(0.0, lo)
                hi = max(0.0, hi)
            return pd.Series({"lo": lo, "hi": hi})
        return pd.Series({"lo": np.nan, "hi": np.nan})

    fcdf[["lo", "hi"]] = fcdf.apply(interval, axis=1)

    # ------------------- справочник -------------------
    ref_out = []
    for ref in refs:
        nm = meta.loc[meta.id == ref["id"], "short_name"]
        nm = nm.iloc[0] if len(nm) else ""
        ref_out.append(dict(id=ref["id"], short_name=nm, scale=ref["scale"],
                            den_type=ref["den_type"], pop_group=ref["pop_group"],
                            is_proportion=ref["is_proportion"]))
    refdf = pd.DataFrame(ref_out)
    refdf.to_csv(REFERENCE, index=False, encoding="utf-8-sig")

    # ---------- балансовая модель: общая = f(первичная) ----------
    # Согласованность контингента: контингент[t] = контингент[t-1]·(1-k) + впервые[t].
    # Применяется к интенсивным показателям (числитель = число случаев), k = медиана(ПЗ/ОЗ).
    K_CLIP_IO = (0.005, 0.20)  # у ИО первичная включает ДН+КЛП, оборот выше, чем в СЗЗ
    ref_ids = {r["id"] for r in refs}
    prim_ids = sorted(r["id"] for r in refs if r["id"].startswith("id_3."))
    pairs = [("id_2.1", "id_2.2")] + [
        (p, p.replace("id_3.", "id_4."))
        for p in prim_ids if p.replace("id_3.", "id_4.") in ref_ids]
    n_bal = 0
    for prim_id, obsh_id in pairs:
        prim_ref = next((r for r in refs if r["id"] == prim_id), None)
        obsh_ref = next((r for r in refs if r["id"] == obsh_id), None)
        if prim_ref is None or obsh_ref is None:
            continue
        if obsh_ref["den_type"] != "population" or not obsh_ref["num_expr"] or not prim_ref["num_expr"]:
            continue  # баланс только для интенсивных показателей (числитель = контингент)
        pn = [eval_expr(prim_ref["num_expr"], y) for y in fact_years]
        on = [eval_expr(obsh_ref["num_expr"], y) for y in fact_years]
        ks = [pn[i] / on[i - 1] for i in range(1, len(fact_years))
              if pd.notna(pn[i]) and pd.notna(on[i - 1]) and on[i - 1] > 0 and pn[i] > 0]
        if not ks or pd.isna(on[-1]):
            continue
        k = float(np.clip(np.median(ks[-5:]), *K_CLIP_IO))
        prim_fc = fcdf[(fcdf.id == prim_id)].sort_values("year")
        prim_num_fc = dict(zip(prim_fc.year, prim_fc.numerator))
        o = on[-1]
        for y in FORECAST_YEARS:
            p = prim_num_fc.get(y, np.nan)
            if pd.isna(p):
                continue
            o = o * (1 - k) + max(0.0, p)
            mask = (fcdf.id == obsh_id) & (fcdf.year == y)
            if not mask.any():
                continue
            den = fcdf.loc[mask, "denominator"].iloc[0]
            ind = o / den * obsh_ref["scale"] if (pd.notna(den) and den) else np.nan
            fcdf.loc[mask, "numerator"] = max(0.0, o)
            fcdf.loc[mask, "indicator"] = ind
            fcdf.loc[mask, "lo"] = np.nan
            fcdf.loc[mask, "hi"] = np.nan
            fcdf.loc[mask, "forecast_model"] = f"баланс (k={k:.1%})"
        n_bal += 1
    print(f"баланс «первичная -> общая»: применён к {n_bal} парам показателей")

    # ---------- согласование: сумма нозологий (ПИСС+ПРНХ+УО) = всего (общая) ----------
    scale_by_id = {r["id"]: r["scale"] for r in refs}
    nosology_parts = ["id_4.13", "id_4.14", "id_4.15"]
    for y in FORECAST_YEARS:
        total = fcdf[(fcdf.id == "id_2.2") & (fcdf.year == y)]
        if total.empty:
            continue
        total_num = total.numerator.iloc[0]
        parts = fcdf[(fcdf.id.isin(nosology_parts)) & (fcdf.year == y)]
        s = parts.numerator.sum()
        if pd.notna(total_num) and pd.notna(s) and s > 0:
            f = total_num / s
            for eid in nosology_parts:
                mask = (fcdf.id == eid) & (fcdf.year == y)
                if not mask.any() or pd.isna(fcdf.loc[mask, "numerator"].iloc[0]):
                    continue
                num = fcdf.loc[mask, "numerator"].iloc[0] * f
                den = fcdf.loc[mask, "denominator"].iloc[0]
                sc = scale_by_id.get(eid, 1)
                ind = num / den * sc if (pd.notna(den) and den) else np.nan
                fcdf.loc[mask, "numerator"] = num
                fcdf.loc[mask, "indicator"] = ind

    fcdf.to_csv(FORECAST, index=False, encoding="utf-8-sig")
    valdf.to_csv(VALIDATION, index=False, encoding="utf-8-sig")
    cell_df = pd.DataFrame([dict(cell=f"{f},{t},{r},{c}", model=cell_model[(f, t, r, c)])
                            for f, t, r, c in sorted(unique_cells)])
    cell_df.to_csv(os.path.join(PREPARED, "indicators_cell_models.csv"),
                   index=False, encoding="utf-8-sig")

    # ------------------- итоговый отчёт -------------------
    direct_ids = set(fcdf[fcdf.den_type == "direct"].id)
    calc, skip, special, direct = [], [], [], []
    for ref in refs:
        eid = ref["id"]
        d = ind_fc.get(eid)
        if not isinstance(d, dict):
            d = {}
        has = any(pd.notna(d.get(y)) for y in FORECAST_YEARS)
        if ref["den_type"] in ("indicator", "special", "none"):
            (special if has else skip).append(eid)
        elif eid in direct_ids:
            direct.append(eid)
        elif has:
            calc.append(eid)
        else:
            skip.append(eid)

    print("=== ПРОГНОЗ ПОКАЗАТЕЛЕЙ ===")
    print(f"всего: {len(refs)} | через ячейки: {len(calc)} | прямой прогноз: {len(direct)} "
          f"| особый: {len(special)} | пропущено: {len(skip)}")
    print(f"уникальных ячеек форм: {len(unique_cells)}")
    print(f"знаменатель: население = {sum(1 for r in refs if r['den_type']=='population')}, "
          f"ячейка = {sum(1 for r in refs if r['den_type']=='cell')}, "
          f"показатель/особый = {sum(1 for r in refs if r['den_type'] in ('indicator','special','none'))}")
    print(f"is_proportion (доли, ограничение 0–100%): {sum(1 for r in refs if r['is_proportion'])}")
    print("\nОсобые показатели:")
    for eid in sorted(set(special)):
        r = next(x for x in refs if x["id"] == eid)
        print(f"  {eid}: den_type={r['den_type']} scale={r['scale']}")
    print("\nПрямой прогноз показателя (ячейки недоступны):")
    for eid in sorted(set(direct)):
        print(f"  {eid}")
    print("\nПропущенные показатели (нет данных):")
    for eid in sorted(set(skip)):
        print(f"  {eid}")
    print("\nПример прогноза (id_2.1, 95% интервал = ±1.96*RMSE по горизонту):")
    for _, r in fcdf[fcdf.id == "id_2.1"].iterrows():
        lo, hi = r.get("lo"), r.get("hi")
        iv = f"[{round(lo,1)} … {round(hi,1)}]" if pd.notna(lo) else "[—]"
        print(f"  {int(r['year'])}: {round(r['indicator'],2)} {iv}  (числ {round(r['numerator'],1)} / знам {round(r['denominator'],1)})")
    n_with_iv = int(fcdf["lo"].notna().sum())
    print(f"\nинтервалы рассчитаны для {n_with_iv} строк из {len(fcdf)} (нет интервала — недостаточно данных или зависимый показатель)")
    print("\nфайлы:", os.path.basename(REFERENCE), os.path.basename(FORECAST), os.path.basename(VALIDATION))


if __name__ == "__main__":
    main()