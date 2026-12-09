# -*- coding: utf-8 -*-
"""
Восстанавливает логику расчёта показателей по формам 10, 36, 30 и численности
населения (алгоритм из «Показатели по формам 10, 36 26.10-1»).
Создаёт «Показатели психиатрии — 2013–2024 (all_tables)» и проверяет сходимость
с эталоном «Показатели психиатрии — 2014–2024 (all_tables)».
"""
import os, re, json, glob
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ETALON = os.path.join(BASE, "data", "raw", "etalon", "Показатели психиатрии  —  2014–2024 (all_tables).xlsx")
FORMULAS = os.path.join(BASE, "data", "raw", "reference", "formulas.json")
FORMS_1036 = os.path.join(BASE, "data", "processed", "psychiatry_all_long.csv")
FORM30_DIR = os.path.join(BASE, "data", "processed", "form_30_long")
POP = os.path.join(BASE, "data", "prepared", "population_2013_2025.csv")
OUT = os.path.join(BASE, "data", "prepared", "indicators_fact_2013_2024.xlsx")

YEARS = list(range(2013, 2025))

# ----------------------------- Население ---------------------------------
# «на начало года» (population_2013_2025.csv) — для расчёта среднегодовой 2013
pop_raw = pd.read_csv(POP)
pop_raw.columns = ["year", "sex", "settlement", "a0_14", "a15_17", "a18_19",
                   "a20_39", "a40_59", "a60_plus", "total"]
for col in ["a0_14", "a15_17", "a18_19", "a20_39", "a40_59", "a60_plus", "total"]:
    pop_raw[col] = pd.to_numeric(pop_raw[col], errors="coerce")
pop_raw["year"] = pop_raw["year"].astype(int)

AGE_COLS = {"0-14": "a0_14", "15-17": "a15_17", "18-19": "a18_19",
            "20-39": "a20_39", "40-59": "a40_59", "60+": "a60_plus"}


def na_nachalo(year, key):
    y = pop_raw[pop_raw.year == year]
    if key == "total":
        return y.total.sum()
    if key == "male":
        return y[y.sex == "мужчины"].total.sum()
    if key == "female":
        return y[y.sex == "женщины"].total.sum()
    if key == "urban":
        return y[y.settlement.astype(str).str.contains("Городское", na=False)].total.sum()
    if key == "rural":
        return y[y.settlement.astype(str).str.contains("Сельское", na=False)].total.sum()
    if key == "adult":
        return y[["a18_19", "a20_39", "a40_59", "a60_plus"]].sum().sum()
    if key == "child":
        return y[["a0_14", "a15_17"]].sum().sum()
    if key in AGE_COLS:
        return y[AGE_COLS[key]].sum()
    return np.nan


# Среднегодовая численность (лист «Среднегодовая» эталонного файла, 2014–2024)
SGF = os.path.join(BASE, "data", "raw", "population", "Среднегодовая численность Иркутской обл 2014-2024.xlsx")
sg = pd.read_excel(SGF, sheet_name="Среднегодовая")
sg.columns = ["year", "total", "male", "female", "urban", "rural",
              "0-14", "15-17", "18-19", "20-39", "40-59", "60+", "note"]
sg = sg[sg["year"].astype(str).str.isdigit()].copy()
sg["year"] = sg["year"].astype(int)
sg = sg.set_index("year")

ADULT_COLS = ["18-19", "20-39", "40-59", "60+"]
CHILD_COLS = ["0-14", "15-17"]

# --- 2024: возрастная структура среднегодовой — из прогнозной модели ---
# На 01.01.2025 подтверждены только итоги (всего/пол/тип), возрастной разбивки нет.
# Возрастные знаменатели 2024 переопределяем согласованной моделью:
#   среднегодовая[2024] = (на начало[2024] + модель[на начало 2025]) / 2.
# Файл прогноза населения строится на этапе 0 конвейера (ДО этого скрипта), поэтому
# чтение БЕЗУСЛОВНОЕ — результат детерминирован (ревью п.11: чистая и повторная
# сборка дают одинаковые знаменатели).
FC_MODEL = os.path.join(BASE, "data", "prepared", "population_forecast_2030.csv")
if not os.path.exists(FC_MODEL):
    raise SystemExit(
        f"Нет {FC_MODEL}. Сначала запустите `python forecast.py population` "
        "(этап 0 конвейера) или `python main.py full`.")
_fc = pd.read_csv(FC_MODEL)
_fc25 = _fc[_fc["year"] == 2025]
_AGE_TO_FC = {"0-14": "0–14", "15-17": "15–17", "18-19": "18–19",
              "20-39": "20–39", "40-59": "40–59", "60+": "60 и старше"}
for _k, _fck in _AGE_TO_FC.items():
    _m25 = pd.to_numeric(_fc25[_fck], errors="coerce").sum()
    _b24 = na_nachalo(2024, _k)
    sg.loc[2024, _k] = (_b24 + _m25) / 2.0


def pop_lookup(key, year):
    """Среднегодовая численность, округлённая как в эталоне (round)."""
    if year == 2013:
        val = (na_nachalo(2013, key) + na_nachalo(2014, key)) / 2.0
        return round(val)
    if key == "adult":
        return int(round(sg.loc[year, ADULT_COLS].sum()))
    if key == "child":
        return int(round(sg.loc[year, CHILD_COLS].sum()))
    return int(round(sg.loc[year, key]))

# ------------------------ единый механизм чтения ячеек --------------------
from cells import make_cell_resolver

resolve = make_cell_resolver()


# --------------------------- Парсинг формул -----------------------------
CELL_RE = re.compile(r"форма\s*(\d+)\s*,\s*табл\.\s*(\d+)\s*,\s*(?:стр\.\s*(\d+)\s*,\s*)?гр\.\s*(\d+)")
POP_RE = re.compile(r"Среднегодовая численность[^*/]*")


def pop_key_from_phrase(phrase):
    if "мужского" in phrase:
        return "male"
    if "женского" in phrase:
        return "female"
    if "городского" in phrase:
        return "urban"
    if "сельского" in phrase:
        return "rural"
    if "взрослого" in phrase:
        return "adult"
    if "детского" in phrase:
        return "child"
    m = re.search(r"от\s*(\d+)\s*до\s*(\d+)\s*лет", phrase)
    if m:
        a, b = int(m.group(1)), int(m.group(2))
        if (a, b) == (0, 14):
            return "0-14"
        if (a, b) == (15, 17):
            return "15-17"
        if (a, b) == (18, 19):
            return "18-19"
        if (a, b) == (20, 39):
            return "20-39"
        if (a, b) == (40, 59):
            return "40-59"
    if "60 лет и старше" in phrase:
        return "60+"
    return "total"


def replace_tokens(expr, year):
    def rc(m):
        return str(resolve(int(m.group(1)), int(m.group(2)), int(m.group(3) or "1"), int(m.group(4)), year)["value"])
    e = CELL_RE.sub(rc, expr)
    def rp(m):
        return str(pop_lookup(pop_key_from_phrase(m.group(0)), year))
    e = POP_RE.sub(rp, e)
    return e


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


def safe_eval(expr):
    expr = expr.replace(",", ".")
    expr = re.sub(r"[^0-9+\-*/().]", " ", expr)
    expr = expr.replace(" ", "")
    # убрать непарные скобки (в формулах встречаются лишние «)» после «гр.N»)
    out = []
    stack = []
    for ch in expr:
        if ch == "(":
            stack.append(len(out))
            out.append(ch)
        elif ch == ")":
            if stack:
                stack.pop()
                out.append(ch)
        else:
            out.append(ch)
    for idx in reversed(stack):
        out.pop(idx)
    expr = "".join(out)
    try:
        return float(eval(expr))
    except Exception:
        return np.nan


def compute_part(part, year):
    """Возвращает (indicator, raw_num, raw_den, scale)."""
    scale = scale_of(part)
    expr = strip_scale(part, scale)
    if "/" not in expr:
        return np.nan, np.nan, np.nan, scale
    num_expr, den_expr = expr.split("/", 1)
    num = safe_eval(replace_tokens(num_expr, year))
    den = safe_eval(replace_tokens(den_expr, year))
    if den in (None, 0) or np.isnan(den):
        return np.nan, num, den, scale
    indicator = num / den * scale
    return indicator, num, den, scale

# ------------------ Сопоставление docx-id -> эталонные id ------------------
meta = pd.read_excel(ETALON).drop_duplicates("id")[["id", "name", "short_name"]]
formulas = json.load(open(FORMULAS, encoding="utf-8"))

# исправление опечаток в docx: для «60+» подгрупп (ПИСС/ПРНХ/УО) указана гр.10 вместо гр.11
for f in formulas:
    if f["id"] in ("3.23", "3.29", "3.35", "4.23", "4.29", "4.35"):
        f["formula"] = f["formula"].replace("гр.10", "гр.11")

PART_MARK = re.compile(r"^[А-Я]\)")


def split_parts(ftext):
    lines = [ln.strip() for ln in ftext.split("\n") if ln.strip()]
    parts = [ln for ln in lines if PART_MARK.match(ln)]
    if parts:
        return [PART_MARK.sub("", p).strip() for p in parts]
    return [ftext]


rows = []
for f in formulas:
    docx_id = f["id"]
    parts = split_parts(f["formula"])
    base = "id_" + docx_id
    eids = [base] if len(parts) == 1 else [base + "." + str(i) for i in range(1, len(parts) + 1)]
    for eid, part in zip(eids, parts):
        for year in YEARS:
            indicator, num, den, scale = compute_part(part, year)
            # числитель — сырой (число случаев), масштаб (10000/100000/100/1) — отдельным полем
            rows.append(dict(id=eid, year=year, indicator=indicator,
                             numerator=num, denominator=den, scale=scale))

res = pd.DataFrame(rows)
res = res.merge(meta, on="id", how="left")
res = res[["id", "name", "short_name", "year", "indicator", "numerator", "denominator", "scale"]]
res["row_values"] = np.nan
res = res.sort_values(["id", "year"]).reset_index(drop=True)

# id_7.7 = «Показатель 2.2 / показатель 7.2» (коэффициент хронизации) — ссылка на
# другие показатели, которую compute_part не разрешает (safe_eval трактует «2.2» и
# «7.2» как литералы, давая константу 2.2/7.2). Дочитываем после расчёта всех показателей.
_p22 = res[res.id == "id_2.2"].set_index("year")["indicator"]
_p72 = res[res.id == "id_7.2"].set_index("year")["indicator"]
for _y in YEARS:
    _v22 = _p22.get(_y, np.nan)
    _v72 = _p72.get(_y, np.nan)
    _m = (res.id == "id_7.7") & (res.year == _y)
    if _v72 not in (None, 0) and not pd.isna(_v72):
        res.loc[_m, "indicator"] = _v22 / _v72
        res.loc[_m, "numerator"] = _v22
        res.loc[_m, "denominator"] = _v72
        res.loc[_m, "scale"] = 1.0

# ---------------------- Проверка сходимости (2014–2024) -------------------
et = pd.read_excel(ETALON)
chk = res[res.year >= 2014].merge(
    et[["id", "year", "indicator", "numerator", "denominator"]],
    on=["id", "year"], suffixes=("_calc", "_etalon"), how="inner")


def close(a, b, rtol=1e-3, atol=1e-6):
    a = pd.to_numeric(a, errors="coerce")
    b = pd.to_numeric(b, errors="coerce")
    return np.isclose(a, b, rtol=rtol, atol=atol) | (a.isna() & b.isna())


print("=== СХОДИМОСТЬ (2014–2024) ===")
print("строк сравнения:", len(chk))
for col in ["indicator", "denominator"]:
    m = close(chk[col + "_calc"], chk[col + "_etalon"])
    print(f"{col}: совпало {int(m.sum())}/{len(m)}  ({100*m.mean():.2f}%)")
# числитель хранится сырым; для сверки с эталоном умножаем на масштаб
chk["num_scaled"] = pd.to_numeric(chk.numerator_calc, errors="coerce") * pd.to_numeric(chk.scale, errors="coerce")
m = close(chk["num_scaled"], chk["numerator_etalon"])
print(f"numerator x scale: совпало {int(m.sum())}/{len(m)}  ({100*m.mean():.2f}%)")

# значимая метрика: совпадение там, где в эталоне есть значение
a = pd.to_numeric(chk.indicator_calc, errors="coerce")
b = pd.to_numeric(chk.indicator_etalon, errors="coerce")
both = a.notna() & b.notna()
ok = np.isclose(a, b, rtol=1e-3, atol=1e-6)
print(f"\nindicator: оба имеют значение {int(both.sum())}, совпало {int((ok & both).sum())} "
      f"({100*(ok & both).sum()/both.sum():.2f}%)")
print(f"пусто в эталоне (дорасчитано скриптом): {int((~b.notna()).sum())} строк")

bad = chk[~close(chk.indicator_calc, chk.indicator_etalon)]
if len(bad):
    print("\nРасхождения по indicator (первые 25):")
    print(bad[["id", "year", "indicator_calc", "indicator_etalon"]].head(25).to_string(index=False))

# ------------------------------- Сохранение -------------------------------
# не перезаписывать вручную введённые row_values (если файл уже существует)
if os.path.exists(OUT):
    try:
        old = pd.read_excel(OUT)
        if "row_values" in old.columns:
            old_map = old.dropna(subset=["row_values"]).set_index(["id", "year"])["row_values"]
            res = res.set_index(["id", "year"])
            res["row_values"] = old_map
            res = res.reset_index()
            print("ручные row_values сохранены:", int(old_map.notna().sum()))
    except Exception as e:
        print("[warn] не удалось сохранить row_values:", e)
res = res[["id", "name", "short_name", "year", "indicator", "numerator", "denominator", "scale", "row_values"]]
res.to_excel(OUT, index=False)
print("\nСохранено:", OUT, "| строк:", len(res), "| показателей:", res.id.nunique())
print("годы:", sorted(res.year.unique()))


