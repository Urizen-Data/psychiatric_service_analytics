# -*- coding: utf-8 -*-
"""
Раскладывает формулу каждого показателя на ячейки-источники и добавляет колонки:
  name_1..N   — составное название (entity_name | metric_name из psychiatry_all_long / form_30);
  source_1..N — источник «форма, табл., год, стр., гр.»;
  value_1..N  — сырое значение ячейки (value_num).
Максимум компонентов — 2.
"""
import os, json, re, glob
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ALL = os.path.join(BASE, "data", "prepared", "indicators_fact_2013_2024.xlsx")
ETALON = os.path.join(BASE, "data", "raw", "etalon", "Показатели психиатрии  —  2014–2024 (all_tables).xlsx")
MANUAL = os.path.join(BASE, "data", "raw", "reference", "manual_corrections.json")
FORMULAS = os.path.join(BASE, "data", "raw", "reference", "formulas.json")
FORMS_1036 = os.path.join(BASE, "data", "processed", "psychiatry_all_long.csv")
FORM30_DIR = os.path.join(BASE, "data", "processed", "form_30_long")
MARTS = os.path.join(BASE, "data", "marts")
PREPARED = os.path.join(BASE, "data", "prepared")

CELL_RE = re.compile(r"форма\s*(\d+)\s*,\s*табл\.\s*(\d+)\s*,\s*(?:стр\.\s*(\d+)\s*,\s*)?гр\.\s*(\d+)")
PART_MARK = re.compile(r"^[А-Я]\)")
MAXC = 2


def split_parts(t):
    l = [x.strip() for x in t.split("\n") if x.strip()]
    p = [x for x in l if PART_MARK.match(x)]
    return [PART_MARK.sub("", x).strip() for x in p] if p else [t]


# ---------- источники: формы 10/36 + форма 30 ----------
c = pd.read_csv(FORMS_1036)
f30 = pd.concat([pd.read_excel(f) for f in glob.glob(os.path.join(FORM30_DIR, "*.xlsx"))], ignore_index=True)
for df in (c, f30):
    df["form_number"] = df.form_number.astype(int)
    df["year"] = df.year.astype(int)
    df["table_code"] = df.table_code.astype(str).str.strip()
    df["row_number"] = df.row_number.astype(str).str.strip()
    df["column_number"] = df.column_number.astype(str).str.strip()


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

# 2018/2020: в форме 30 табл.3100 сдвиг граф («умерло» 13→14, «койко-дни» 15→17)
COL_SHIFT_F30_3100 = {2018: {"13": "14", "15": "17"}, 2020: {"13": "14", "15": "17"}}

src = pd.concat([c, f30], ignore_index=True, sort=False)
src = src.drop_duplicates(subset=["form_number", "year", "table_code", "row_number", "column_number"])

# составное название ячейки (наиболее частый вариант по годам)
name_map = {}
for key, grp in src.groupby(["form_number", "table_code", "row_number", "column_number"]):
    nm = grp.entity_name.astype(str) + " | " + grp.metric_name.astype(str)
    name_map[key] = nm.mode().iloc[0] if not nm.mode().empty else nm.iloc[0]

value_idx = src.set_index(["form_number", "table_code", "row_number", "column_number", "year"])["value_num"]


def value_of(f, t, r, c, year):
    # 2013: нумерация строк форм 10/36 отличалась от 2014+ — подставляем верную строку
    if year == 2013 and f in (10, 36):
        r = ROW_2013.get((int(f), str(t), str(r)), r)
    # 2023/2024: в форме 36 добавлена графа «дети ДДИ» — сдвиг последующих граф
    if year in (2023, 2024) and f == 36:
        c = COL_SHIFT_2023.get((str(t), str(c)), c)
    # табл.2120/2150: парсер в 2020/2022/2023 нумерует графы с 3 — сдвиг +2
    if f == 36 and str(t) in ("2120", "2150") and year in COL_OFFSET_2120_2150:
        c = str(int(c) + COL_OFFSET_2120_2150[year])
    # 2018/2020: сдвиг граф табл.3100 формы 30 («умерло» 13→14, «койко-дни» 15→17)
    if f == 30 and str(t) == "3100" and year in COL_SHIFT_F30_3100:
        c = COL_SHIFT_F30_3100[year].get(str(c), c)
    try:
        return float(value_idx.loc[(f, t, r, c, year)])
    except KeyError:
        return np.nan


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

for idx in my.index:
    iid = my.at[idx, "id"]
    year = my.at[idx, "year"]
    for k, (f, t, r, c) in enumerate(id_cells.get(iid, []), start=1):
        if k > MAXC:
            break
        my.at[idx, f"name_{k}"] = name_map.get((f, t, r, c), "")
        my.at[idx, f"source_{k}"] = f"форма {f}, табл.{t}, год {year}, стр.{r}, гр.{c}"
        my.at[idx, f"value_{k}"] = value_of(f, t, r, c, year)

cols = ["id", "name", "short_name", "year", "indicator", "numerator", "denominator",
        "scale", "flag", "source", "formula"]
for k in range(1, MAXC + 1):
    cols += [f"name_{k}", f"source_{k}", f"value_{k}"]
cols += ["row_values"]
my = my[cols]
my.to_excel(ALL, index=False)
my.to_csv(os.path.join(PREPARED, "indicators_2013_2024.csv"), index=False, encoding="utf-8-sig")
print("добавлены колонки компонентов (максимум", MAXC, "ячеек)")
