# -*- coding: utf-8 -*-
"""Прогнозный этап: общие модели + население + показатели ИО + СЗЗ.

Публичные функции: forecast_population, forecast_indicators, forecast_szz;
main() выполняет их по порядку (порядок обязателен).
"""
import os
import re
import json
import glob

import numpy as np
import pandas as pd




# ================= forecast_models.py =================
# -*- coding: utf-8 -*-
"""
Общие модели прогноза (для forecast_population / forecast_indicators / forecast_szz).

Трендовые модели («линейный»/«робастный») выбираются по walk-forward. Плоское
«последнее значение» (naive) присутствует как ОРИЕНТИР: его MAE считается и
выводится в отчёт рядом с трендовыми, чтобы было видно, где тренд его обгоняет
(ревью п.7). Naive не участвует в выборе финальной модели.

Тренд оценивается по последним N годам, N подбирается по walk-forward из WINDOWS.
"""
import numpy as np
import pandas as pd

PHI = 0.9  # единый параметр: скорость реверсии к среднему + затухание тренда (10% в год)
REV_N = 10  # окно «типичного уровня» (медиана последних N лет) для реверсии к среднему
WINDOWS = [5, 6, 7, 8, None]  # None = весь ряд (мин. окно 5 лет: психиатрия инертна, короткие окна переобучаются)

MODEL_NAMES = {"linear": "линейный", "robust": "робастный"}

NAIVE = ("naive", None)  # ориентир «последнее значение» (в выборе не участвует)


def _pts(years, values, n):
    """Последние n валидных точек (None = весь ряд)."""
    a = sorted((int(t), float(v)) for t, v in zip(years, values) if pd.notna(v))
    return a[-n:] if (n and len(a) > n) else a


def build_model(kind, n, reversion=True):
    """Функция прогноза (years, values, target) для пары (вид, окно).

    Единая интерпретируемая структура для обеих моделей — робастный тренд
    + реверсия к среднему + затухание:
      · наклон и стартовый уровень: «линейный» — OLS, «робастный» — Theil-Sen
        (медиана попарных наклонов); выбросы (COVID-2020, скачок 2025) НЕ
        исключаются, а гасятся медианой;
      · прогноз каждый год делает шаг по тренду и шаг к «типичному уровню»
        (медиана последних REV_N лет) — формализация инертности психиатрии;
      · старт — последнее фактическое значение (скачок/выброс учитывается,
        а реверсия плавно тянет его обратно к типичному уровню);
      · тренд затухает на PHI.
    """
    def fn(years, values, target):
        a = _pts(years, values, n)
        if len(a) < 2:
            return [np.nan] * len(target)
        xs = np.array([p[0] for p in a], dtype=float)
        ys = np.array([p[1] for p in a], dtype=float)
        # центрируем: z=0 на последнем году (для наклона); старт — последнее фактическое значение
        zs = xs - xs[-1]
        if kind == "robust":
            ss = [(ys[j] - ys[i]) / (zs[j] - zs[i])
                  for i in range(len(a)) for j in range(i + 1, len(a))]
            slope = float(np.median(ss))
        else:
            c = np.polyfit(zs, ys, 1)
            slope = float(c[0])
        level = float(ys[-1])  # старт от последнего факта — скачок (выброс) учитывается
        # «типичный уровень» — медиана последних REV_N лет полного ряда (устойчив к выбросам)
        full = sorted((int(t), float(v)) for t, v in zip(years, values) if pd.notna(v))
        L = float(np.median([v for _, v in full[-REV_N:]])) if len(full) >= 3 else level
        cur, tr = level, slope
        out = []
        for _ in target:
            if reversion:
                cur = cur + tr + (L - cur) * (1 - PHI)   # шаг по тренду + реверсия к среднему
            else:
                cur = cur + tr                           # шаг по тренду (без реверсии — для населения)
            out.append(float(cur))
            tr *= PHI                                     # затухание тренда
        return out

    return fn


def candidates():
    return [(kind, n) for kind in MODEL_NAMES for n in WINDOWS]


def label(key):
    if key == NAIVE:
        return "последнее значение (naive)"
    kind, n = key
    w = "весь ряд" if n is None else f"{n} лет"
    return f"{MODEL_NAMES[kind]} ({w})"


def _walk_forward(years, values, horizon, reversion=True):
    """Walk-forward MAE по каждому кандидату. Возвращает {candidate: mae}."""
    pts = [(int(t), v) for t, v in zip(years, values) if pd.notna(v)]
    if len(pts) < 2:
        return {}
    data = dict(pts)
    ts = sorted(data)
    cands = candidates()
    err = {c: {h: [] for h in range(1, horizon + 1)} for c in cands}
    for S in ts:
        tr = [(t, data[t]) for t in ts if t <= S]
        te = [t for t in ts if S < t <= S + horizon]
        if len(tr) < 2 or not te:
            continue
        for c in cands:
            fc = build_model(*c, reversion=reversion)([x[0] for x in tr], [x[1] for x in tr], te)
            for h, ty in enumerate(te, 1):
                err[c][h].append(abs(fc[h - 1] - data[ty]))
    return {c: float(np.mean([np.mean(v) for v in hs.values() if v]))
            for c, hs in err.items() if any(hs[h] for h in hs)}


def _naive_mae(years, values, horizon):
    """Средняя |последнее значение − факт| по walk-forward (ориентир naive)."""
    pts = [(int(t), float(v)) for t, v in zip(years, values) if pd.notna(v)]
    if len(pts) < 2:
        return np.nan
    data = dict(pts)
    ts = sorted(data)
    errs = []
    for S in ts:
        tr = [t for t in ts if t <= S]
        te = [t for t in ts if S < t <= S + horizon]
        if not tr or not te:
            continue
        last = data[tr[-1]]
        errs.extend(abs(last - data[ty]) for ty in te)
    return float(np.mean(errs)) if errs else np.nan


def _sigma(years, values, horizon, key, reversion=True):
    """RMSE по горизонтам выбранной модели (для прогнозных интервалов)."""
    pts = [(int(t), v) for t, v in zip(years, values) if pd.notna(v)]
    if len(pts) < 2:
        return {}
    data = dict(pts)
    ts = sorted(data)
    resid = {h: [] for h in range(1, horizon + 1)}
    for S in ts:
        tr = [(t, data[t]) for t in ts if t <= S]
        te = [t for t in ts if S < t <= S + horizon]
        if len(tr) < 2 or not te:
            continue
        fc = build_model(*key, reversion=reversion)([x[0] for x in tr], [x[1] for x in tr], te)
        for h, ty in enumerate(te, 1):
            resid[h].append(data[ty] - fc[h - 1])
    return {h: float(np.sqrt(np.mean(np.square(r)))) for h, r in resid.items() if len(r) >= 2}


def select_model(years, values, horizon, reversion=True):
    """Выбор лучшей пары (вид, окно) по walk-forward (без ограничений).

    В возвращаемый `mae` добавляется ориентир NAIVE (для отчёта), но он
    не участвует в выборе финальной модели.
    """
    mae = _walk_forward(years, values, horizon, reversion)
    if not mae:
        return None, {}, mae
    mae[NAIVE] = _naive_mae(years, values, horizon)
    best = min((c for c in mae if c != NAIVE), key=lambda c: mae[c])
    return best, _sigma(years, values, horizon, best, reversion), mae


def _in_bounds(v, lower, upper):
    if pd.isna(v):
        return True
    if lower is not None and v < lower:
        return False
    if upper is not None and v > upper:
        return False
    return True


def forecast_series(years, values, target, horizon, lower=0.0, upper=None, reversion=True):
    """Прогноз target лет с выбором модели по walk-forward.

    Модели, чей прогноз выходит за [lower, upper] (напр. линейный тренд упирается
    в 0 или 100 %), исключаются из отбора — если есть альтернатива в границах.
    `reversion=True` включает реверсию к среднему (для медицинских показателей),
    `reversion=False` — для населения (знаменателя).
    Возвращает (значения, key, sigma, mae)."""
    mae = _walk_forward(years, values, horizon, reversion)
    if not mae:
        return [np.nan] * len(target), None, {}, mae
    mae[NAIVE] = _naive_mae(years, values, horizon)
    cands = [c for c in mae if c != NAIVE]
    fcs = {c: build_model(*c, reversion=reversion)(list(years), list(values), target) for c in cands}
    valid = [c for c in cands if all(_in_bounds(v, lower, upper) for v in fcs[c])]
    pool = valid if valid else cands
    best = min(pool, key=lambda c: mae[c])
    return fcs[best], best, _sigma(years, values, horizon, best, reversion), mae


# ================= forecast_population.py =================
# -*- coding: utf-8 -*-
"""
Прогноз населения Иркутской области до 2030 года (согласованный).

Принцип:
  - факт «на начало года» (пол × тип поселения × возраст, 24 ячейки) 2013–2024 —
    выделяется в отдельный файл-историю; исходник НЕ перезаписывается;
  - на 01.01.2025 есть подтверждённый факт только по итогам (всего/пол/тип),
    возрастного разреза нет — он оценивается и приводится (raking) к итогам;
  - прогноз «на начало года» 2025–2031 строится «сверху вниз»:
      итог (сумма 24 ячеек) × структура (24 доли),
      модель выбирается по walk-forward-проверке (прогноз будущего из прошлого);
  - среднегодовая[Y] = (на начало[Y] + на начало[Y+1]) / 2  →  знаменатели показателей.

Выход (новые файлы, исходники не меняются):
  data/prepared/population_history_2013_2024.csv      — факт (24 ячейки/год)
  data/prepared/population_2025_fact.csv              — факт 2025 (итоги)
  data/prepared/population_forecast_2030.csv          — прогноз 2025–2031 (24 ячейки + происхождение)
  data/prepared/population_avg_forecast_2030.csv      — среднегодовая 2025–2030 (знаменатели)
  data/prepared/population_forecast_validation.csv    — диагностика выбора моделей
"""
import os
import numpy as np
import pandas as pd


BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PREPARED = os.path.join(BASE, "data", "prepared")
MARTS = os.path.join(BASE, "data", "marts")
SRC = os.path.join(PREPARED, "population_2013_2025.csv")

HIST = os.path.join(PREPARED, "population_history_2013_2024.csv")
FACT25 = os.path.join(PREPARED, "population_2025_fact.csv")
FCST = os.path.join(PREPARED, "population_forecast_2030.csv")
AVG = os.path.join(PREPARED, "population_avg_forecast_2030.csv")
VAL = os.path.join(PREPARED, "population_forecast_validation.csv")

AGE_COLS = ["0–14", "15–17", "18–19", "20–39", "40–59", "60 и старше"]
ADULT = ["18–19", "20–39", "40–59", "60 и старше"]
CHILD = ["0–14", "15–17"]
SEXES = ["мужчины", "женщины"]
SETTLE = ["Городское", "Сельское"]

# Подтверждённый факт на 01.01.2025 (листы «2025ГС» и «2025 МЖ»)
FACT_2025 = {
    "total": 2322292.0,
    "мужчины": 1065241.0,
    "женщины": 1257051.0,
    "Городское": 1796340.0,
    "Сельское": 525952.0,
}

HORIZON = 6


# ---------------------------- модели итога (в forecast_models.py) ---------


# ---------------------- структура (24 доли) ---------------------------
def shares_last(shares_by_year):
    """Последние известные доли (уже нормированы, т.к. ячейка/итог)."""
    last = shares_by_year[max(shares_by_year)]
    return lambda ty: last.copy()


def shares_linear(shares_by_year):
    """Линейный тренд каждой доли + неотрицательность + нормировка к 1."""
    ys = sorted(shares_by_year)
    M = np.array([shares_by_year[y] for y in ys])  # (T, 24)
    t = np.array(ys, float) - ys[0]
    slopes = np.array([np.polyfit(t, M[:, j], 1)[0] for j in range(M.shape[1])])
    levels = M[-1]

    def fn(ty):
        h = ty - ys[-1]
        s = levels + slopes * h
        s = np.clip(s, 0.0, None)
        tot = s.sum()
        if tot > 0:
            return s / tot
        return levels / levels.sum()  # защита: если всё обнулилось — последние доли

    return fn


# ---------------------------- чтение истории --------------------------
def load_history():
    raw = pd.read_csv(SRC)
    raw.columns = ["year", "sex", "settlement"] + AGE_COLS + ["total"]
    for c in AGE_COLS + ["total"]:
        raw[c] = pd.to_numeric(raw[c], errors="coerce")
    raw["year"] = raw["year"].astype(int)
    raw = raw[raw["year"] <= 2024].copy()
    raw = raw.sort_values("year").reset_index(drop=True)
    return raw


def cells_vector(df, year):
    """24 ячейки года в фиксированном порядке: (пол, тип, возраст)."""
    sub = df[df.year == year]
    order = []
    for sex in SEXES:
        for st in SETTLE:
            row = sub[(sub.sex == sex) & (sub.settlement.astype(str).str.contains(st, na=False))]
            order.append(row[AGE_COLS].values[0])
    return np.concatenate(order)


def forecast_population():
    hist = load_history()
    years = sorted(hist.year.unique())
    totals = {y: hist[hist.year == y][AGE_COLS].sum().sum() for y in years}

    # --- 1) сохраняем факт-историю (исходник не трогаем) ---
    hist_out = hist[["year", "sex", "settlement"] + AGE_COLS + ["total"]].copy()
    hist_out["origin"] = "факт"
    hist_out.to_csv(HIST, index=False, encoding="utf-8-sig")
    fact25 = pd.DataFrame([
        {"показатель": "всего", "значение": FACT_2025["total"], "origin": "факт"},
        {"показатель": "мужчины", "значение": FACT_2025["мужчины"], "origin": "факт"},
        {"показатель": "женщины", "значение": FACT_2025["женщины"], "origin": "факт"},
        {"показатель": "Городское", "значение": FACT_2025["Городское"], "origin": "факт"},
        {"показатель": "Сельское", "значение": FACT_2025["Сельское"], "origin": "факт"},
    ])
    fact25.to_csv(FACT25, index=False, encoding="utf-8-sig")

    # --- 2) итог: walk-forward выбор модели, прогноз 2026–2031 ---
    total_years = years + [2025]
    total_vals = [totals[y] for y in years] + [FACT_2025["total"]]

    fc_total, best_total, sigma, score_total = forecast_series(
        total_years, total_vals, [2026, 2027, 2028, 2029, 2030, 2031], HORIZON, reversion=False)
    total_fc = {2025: FACT_2025["total"],
                **{ty: max(0.0, v) for ty, v in zip([2026, 2027, 2028, 2029, 2030, 2031], fc_total)}}

    # --- 3) структура: два варианта, выбор по ошибке 24 ЯЧЕЕК ---
    shares_by_year = {}
    for y in years:
        tot = totals[y]
        shares_by_year[y] = cells_vector(hist, y) / tot if tot else np.zeros(24)

    target_years = [2025, 2026, 2027, 2028, 2029, 2030, 2031]
    struct_variants = {"последние доли": shares_last, "линейные доли": shares_linear}

    val_struct = {m: [] for m in struct_variants}
    for S in range(2017, 2021):
        tr_shares = {y: shares_by_year[y] for y in years if y <= S}
        te = [t for t in total_years if S < t <= S + HORIZON and t <= 2024]
        if len(tr_shares) < 1 or not te:
            continue
        for m, build in struct_variants.items():
            fn = build(tr_shares)
            for ty in te:
                cells_fc = totals[ty] * fn(ty)
                err = np.abs(cells_fc - cells_vector(hist, ty)).mean()
                val_struct[m].append(err)

    score_struct = {m: float(np.mean(v)) if v else np.inf for m, v in val_struct.items()}
    best_struct = min(score_struct, key=score_struct.get)
    fn_struct = struct_variants[best_struct](shares_by_year)

    # --- 4) ячейки = итог × доли; 2025 приводим (raking) к факту итогов ---
    fc_rows = []
    for ty in target_years:
        shares = fn_struct(ty)
        cells = total_fc[ty] * shares
        if ty == 2025:
            M = cells.reshape(2, 2, 6)  # (пол, тип, возраст)
            for _ in range(50):
                cur_sex = M.sum(axis=(1, 2))
                M *= (np.array([FACT_2025["мужчины"], FACT_2025["женщины"]]) / cur_sex)[:, None, None]
                cur_st = M.sum(axis=(0, 2))
                M *= (np.array([FACT_2025["Городское"], FACT_2025["Сельское"]]) / cur_st)[None, :, None]
            cells = M.reshape(24)
            origin = "оценка (согласовано с фактом итогов 2025)"
        else:
            origin = "прогноз"
        k = 0
        for sex in SEXES:
            for st in SETTLE:
                rec = {"year": ty, "sex": sex, "settlement": f"{st} население — {sex}"}
                for c in AGE_COLS:
                    rec[c] = float(cells[k])
                    k += 1
                rec["total"] = float(np.sum([rec[c] for c in AGE_COLS]))
                rec["origin"] = origin
                fc_rows.append(rec)

    fcdf = pd.DataFrame(fc_rows)

    # --- 5) среднегодовая = (на начало[Y] + на начало[Y+1]) / 2 ---
    def beg(year):
        return cells_vector(fcdf, year)

    def marginals(cells):
        M = cells.reshape(2, 2, 6)
        return {"total": M.sum(), "male": M[0].sum(), "female": M[1].sum(),
                "urban": M[:, 0].sum(), "rural": M[:, 1].sum(),
                **{c: M[:, :, i].sum() for i, c in enumerate(AGE_COLS)}}

    avg_rows = []
    for Y in [2025, 2026, 2027, 2028, 2029, 2030]:
        cells = (beg(Y) + beg(Y + 1)) / 2.0
        mg = marginals(cells)
        mg["adult"] = sum(mg[c] for c in ADULT)
        mg["child"] = sum(mg[c] for c in CHILD)
        mg["year"] = Y
        mg["origin"] = "прогноз"
        h = Y - 2024  # горизонт прогноза (2025 → 1 … 2030 → 6)
        sig = sigma.get(h)
        mg["total_lo"] = mg["total"] - 1.96 * sig if sig else np.nan
        mg["total_hi"] = mg["total"] + 1.96 * sig if sig else np.nan
        avg_rows.append(mg)

    avgdf = pd.DataFrame(avg_rows)

    # --- 6) диагностика выбора моделей ---
    val_lines = [{"этап": "итог", "модель": "выбранная", "значение": label(best_total) if best_total else None, "метрика": "средняя MAE"}]
    for c, v in score_total.items():
        val_lines.append({"этап": "итог", "модель": label(c), "значение": round(v, 1), "метрика": "средняя MAE"})
    val_lines.append({"этап": "структура", "модель": "выбранная", "значение": best_struct, "метрика": "средняя MAE 24 ячейки"})
    for m in struct_variants:
        val_lines.append({"этап": "структура", "модель": m, "значение": round(score_struct[m], 1), "метрика": "средняя MAE 24 ячейки"})
    for h in range(1, HORIZON + 1):
        if h in sigma:
            val_lines.append({"этап": "интервал", "модель": f"σ горизонт {h}",
                              "значение": round(sigma[h], 1), "метрика": "абс."})
    valdf = pd.DataFrame(val_lines)

    fcdf.to_csv(FCST, index=False, encoding="utf-8-sig")
    avgdf.to_csv(AVG, index=False, encoding="utf-8-sig")
    valdf.to_csv(VAL, index=False, encoding="utf-8-sig")

    # --- консольный отчёт ---
    print("=== ПРОГНОЗ НАСЕЛЕНИЯ ===")
    print("история (факт):", years[0], "-", years[-1], "| строк:", len(hist))
    print("модель итога:", label(best_total) if best_total else "—", "| средняя MAE:",
          round(score_total.get(best_total, np.nan), 1) if best_total else "—",
          "| модели:", {label(c): round(v, 1) for c, v in score_total.items()})
    print("модель структуры:", best_struct, "| средняя MAE (24 ячейки):", round(score_struct[best_struct], 1),
          "| варианты:", {m: round(v, 1) for m, v in score_struct.items()})
    print("\nИтог «на начало года» (всего):")
    for ty in target_years:
        tag = "факт" if ty == 2025 else "прогноз"
        print(f"  {ty}: {round(total_fc[ty])}  ({tag})")
    print("\nСреднегодовая (знаменатели), 95% интервал для «всего»:")
    for _, r in avgdf.iterrows():
        lo, hi = r.get("total_lo"), r.get("total_hi")
        iv = (f"[{round(lo):,} … {round(hi):,}]".replace(",", " ")) if pd.notna(lo) else "[—]"
        print(f"  {int(r['year'])}: всего {round(r['total'],1)} {iv} | М {round(r['male'],1)} Ж {round(r['female'],1)}"
              f" | Гор {round(r['urban'],1)} Сел {round(r['rural'],1)}"
              f" | взр {round(r['adult'],1)} дети {round(r['child'],1)}")
    ok = True
    for _, r in avgdf.iterrows():
        a = round(r["total"], 3)
        if not (a == round(r["male"] + r["female"], 3) == round(r["urban"] + r["rural"], 3)
                == round(sum(r[AGE_COLS]), 3)):
            ok = False
    print("проверка сумм (всего=М+Ж=Гор+Сел=Σвозраст):", "OK" if ok else "ОШИБКА")
    m25 = marginals(beg(2025))
    print("2025 (на начало) после raking: всего", round(m25["total"]),
          "| М", round(m25["male"]), "Ж", round(m25["female"]),
          "| Гор", round(m25["urban"]), "Сел", round(m25["rural"]))
    print("файлы:", os.path.basename(HIST), os.path.basename(FACT25),
          os.path.basename(FCST), os.path.basename(AVG), os.path.basename(VAL))



# ================= forecast_indicators.py =================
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
INTERVAL_COVERAGE = os.path.join(PREPARED, "indicators_forecast_interval_coverage.csv")

FORECAST_YEARS = [2025, 2026, 2027, 2028, 2029, 2030]
HORIZON = 6

CELL_RE = re.compile(r"форма\s*(\d+)\s*,\s*табл\.\s*(\d+)\s*,\s*(?:стр\.\s*(\d+)\s*,\s*)?гр\.\s*(\d+)")
POP_RE = re.compile(r"Среднегодовая численность[^*/]*")
IND_RE = re.compile(r"[Пп]оказатель\s*([\d.]+)")
PART_MARK = re.compile(r"^[А-Я]\)")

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


# ---------------------- загрузка ячеек форм ----------------------
def load_cell_lookup():
    """Возвращает функцию чтения значения ячейки по ссылке форма/табл/стр/гр.

    Общий механизм — cells.make_cell_resolver() (единое правило для расчёта,
    прогноза и расшифровки).
    """
    from cells import make_cell_resolver
    resolve = make_cell_resolver()

    def cell(form, table, row, col, year):
        return resolve(form, table, row, col, year)["value"]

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
def forecast_indicators():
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

    # ---- цепочка преобразований (баланс + согласование + доли) для backtest ----
    K_CLIP_IO = (0.005, 0.20)
    _prim_ids = sorted(r["id"] for r in refs if r["id"].startswith("id_3."))
    _ref_ids = {r["id"] for r in refs}
    _pairs = [("id_2.1", "id_2.2")] + [
        (p, p.replace("id_3.", "id_4.")) for p in _prim_ids if p.replace("id_3.", "id_4.") in _ref_ids]
    _scale_by_id = {r["id"]: r["scale"] for r in refs}
    reconcile_sets = [
        ("id_2.1", ["id_3.1", "id_3.2"]),
        ("id_2.1", [f"id_3.{i}" for i in range(4, 10)]),
        ("id_2.1", ["id_3.11", "id_3.12"]),
        ("id_2.1", ["id_3.13", "id_3.14", "id_3.15"]),
        ("id_2.2", ["id_4.1", "id_4.2"]),
        ("id_2.2", [f"id_4.{i}" for i in range(4, 10)]),
        ("id_2.2", ["id_4.11", "id_4.12"]),
        ("id_2.2", ["id_4.13", "id_4.14", "id_4.15"]),
    ]

    def _norm_expr(expr):
        return re.sub(r"\s+", "", str(expr))

    def _balance_pairs_up_to(fact_end):
        out = []
        for prim_id, obsh_id in _pairs:
            prim_ref = next((r for r in refs if r["id"] == prim_id), None)
            obsh_ref = next((r for r in refs if r["id"] == obsh_id), None)
            if prim_ref is None or obsh_ref is None:
                continue
            if obsh_ref["den_type"] != "population" or not obsh_ref["num_expr"] or not prim_ref["num_expr"]:
                continue
            ys = [y for y in fact_years if y <= fact_end]
            pn = [eval_expr(prim_ref["num_expr"], y) for y in ys]
            on = [eval_expr(obsh_ref["num_expr"], y) for y in ys]
            ks = [pn[i] / on[i - 1] for i in range(1, len(ys))
                  if pd.notna(pn[i]) and pd.notna(on[i - 1]) and on[i - 1] > 0 and pn[i] > 0]
            if not ks or pd.isna(on[-1]):
                continue
            k = float(np.clip(np.median(ks[-5:]), *K_CLIP_IO))
            out.append((prim_id, obsh_id, k, on[-1], obsh_ref["scale"]))
        return out

    def apply_chain(fc, years, b_pairs):
        for prim_id, obsh_id, k, on_start, obsh_scale in b_pairs:
            prim_num = fc[fc.id == prim_id].set_index("year")["numerator"].to_dict()
            o = on_start
            for y in years:
                p = prim_num.get(y, np.nan)
                if pd.isna(p):
                    continue
                o = o * (1 - k) + max(0.0, p)
                mask = (fc.id == obsh_id) & (fc.year == y)
                if not mask.any():
                    continue
                den = fc.loc[mask, "denominator"].iloc[0]
                ind = o / den * obsh_scale if (pd.notna(den) and den) else np.nan
                fc.loc[mask, "numerator"] = max(0.0, o)
                fc.loc[mask, "indicator"] = ind
        for total_id, part_ids in reconcile_sets:
            for y in years:
                total = fc[(fc.id == total_id) & (fc.year == y)]
                if total.empty or pd.isna(total.numerator.iloc[0]):
                    continue
                total_num = total.numerator.iloc[0]
                parts = fc[(fc.id.isin(part_ids)) & (fc.year == y)]
                if parts.empty or parts.numerator.isna().any():
                    continue
                s = parts.numerator.sum()
                if pd.isna(s) or s <= 0:
                    continue
                f = total_num / s
                for eid in part_ids:
                    mask = (fc.id == eid) & (fc.year == y)
                    if not mask.any() or pd.isna(fc.loc[mask, "numerator"].iloc[0]):
                        continue
                    num = fc.loc[mask, "numerator"].iloc[0] * f
                    den = fc.loc[mask, "denominator"].iloc[0]
                    sc = _scale_by_id.get(eid, 1)
                    ind = num / den * sc if (pd.notna(den) and den) else np.nan
                    fc.loc[mask, "numerator"] = num
                    fc.loc[mask, "indicator"] = ind
        num_by_expr = {}
        for ref in refs:
            if ref["den_type"] == "population" and ref["num_expr"]:
                m = fc[fc.id == ref["id"]].set_index("year")["numerator"].to_dict()
                num_by_expr.setdefault(_norm_expr(ref["num_expr"]), {}).update(m)
        for ref in refs:
            if not (ref["is_proportion"] and ref["den_type"] == "cell"):
                continue
            part = num_by_expr.get(_norm_expr(ref["num_expr"]))
            whole = num_by_expr.get(_norm_expr(ref["den_expr"]))
            if not part or not whole:
                continue
            for y in years:
                pv = part.get(y, np.nan)
                wv = whole.get(y, np.nan)
                if pd.isna(pv) or pd.isna(wv) or wv == 0:
                    continue
                if ref["is_proportion"] and pv > wv:
                    pv = wv
                ind = pv / wv * ref["scale"]
                m2 = (fc.id == ref["id"]) & (fc.year == y)
                fc.loc[m2, "numerator"] = pv
                fc.loc[m2, "denominator"] = wv
                fc.loc[m2, "indicator"] = ind
        return fc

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

    # backtest полной цепочки: для каждой точки старта строим прогноз и применяем
    # баланс + согласование + доли, затем сравниваем итог с фактом (ревью п.8).
    chain_err = {ref["id"]: {"errs": [], "h": {h: [] for h in range(1, HORIZON + 1)}}
                 for ref in refs if ref["den_type"] != "indicator"}
    for S in starts:
        cells_S = cells_by_start[S]
        test_years = [y for y in range(S + 1, min(S + HORIZON, 2024) + 1)]
        b_pairs = _balance_pairs_up_to(S)
        base_rows = []
        for ref in refs:
            if ref["den_type"] == "indicator":
                continue
            for y in test_years:
                num = eval_expr_cells(ref["num_expr"], y, cells_S) if ref["num_expr"] else np.nan
                if pd.notna(num):
                    num = max(0.0, num)
                if ref["den_type"] == "population":
                    den = fact_den.get((ref["id"], y), np.nan)
                elif ref["den_type"] == "cell":
                    den = eval_expr_cells(ref["den_expr"], y, cells_S)
                else:
                    den = np.nan
                if ref["is_proportion"] and pd.notna(num) and pd.notna(den):
                    num = min(num, den)
                ind = num / den * ref["scale"] if (pd.notna(num) and pd.notna(den) and den != 0) else np.nan
                base_rows.append(dict(id=ref["id"], year=y, numerator=num, denominator=den,
                                      indicator=ind, scale=ref["scale"],
                                      is_proportion=ref["is_proportion"], den_type=ref["den_type"]))
        fc_S = apply_chain(pd.DataFrame(base_rows), test_years, b_pairs)
        for eid, st in chain_err.items():
            for y in test_years:
                if (eid, y) not in fact_ind or pd.isna(fact_ind[(eid, y)]):
                    continue
                r = fc_S[(fc_S.id == eid) & (fc_S.year == y)]
                if r.empty or pd.isna(r.indicator.iloc[0]):
                    continue
                pred = r.indicator.iloc[0]
                st["errs"].append(abs(pred - fact_ind[(eid, y)]))
                st["h"][y - S].append(fact_ind[(eid, y)] - pred)

    sigma_by_id = {}
    val_rows = []
    for ref in refs:
        if ref["den_type"] == "indicator":
            continue
        eid = ref["id"]
        st = chain_err[eid]
        errs_chain = st["errs"]
        errs_base = []
        for S in starts:
            test_years = [y for y in range(S + 1, min(S + HORIZON, 2024) + 1)]
            for y in test_years:
                if (eid, y) not in fact_ind or pd.isna(fact_ind[(eid, y)]):
                    continue
                hist_ind = [fact_ind[(eid, yy)] for yy in range(2013, S + 1)
                            if (eid, yy) in fact_ind and pd.notna(fact_ind[(eid, yy)])]
                if hist_ind:
                    errs_base.append(abs(hist_ind[-1] - fact_ind[(eid, y)]))
        sigma_by_id[eid] = {h: float(np.sqrt(np.mean(np.square(r)))) for h, r in st["h"].items() if len(r) >= 2}
        name = meta.loc[meta.id == eid, "name"]
        name = name.iloc[0] if len(name) else ""
        val_rows.append(dict(id=eid, name=name, scale=ref["scale"], den_type=ref["den_type"],
                             chain_mae=round(float(np.mean(errs_chain)), 3) if errs_chain else None,
                             baseline_mae=round(float(np.mean(errs_base)), 3) if errs_base else None,
                             n_validation=len(errs_chain)))

    valdf = pd.DataFrame(val_rows)

    # --- интервалы для «прямых» показателей (ячейки недоступны): walk-forward по самому ряду ---
    direct_ids = set(fcdf[fcdf.den_type == "direct"].id)
    direct_resid = {}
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
        direct_resid[eid] = errs_h
        sigma_by_id[eid] = {h: float(np.sqrt(np.mean(np.square(r)))) for h, r in errs_h.items() if len(r) >= 2}

    # --- покрытие 95% интервалов по горизонтам (ревью п.9) ---
    # Интервалы строятся как прогноз ± 1.96·RMSE(горизонт). Проверяем фактическое
    # покрытие на финальном итоге: доля остатков внутри ±1.96·σ, выше и ниже,
    # и медианную полуширину интервала по каждому горизонту.
    resid_src = {eid: dict(st["h"]) for eid, st in chain_err.items()}
    for eid, errs_h in direct_resid.items():
        resid_src[eid] = errs_h

    cov_rows = []
    for h in range(1, HORIZON + 1):
        inside = above = below = 0
        halfw = []
        for eid, sig_h in sigma_by_id.items():
            sig = sig_h.get(h)
            rs = resid_src.get(eid, {}).get(h, [])
            if not sig or sig <= 0 or not rs:
                continue
            for r in rs:
                if abs(r) <= 1.96 * sig:
                    inside += 1
                elif r > 0:
                    above += 1
                else:
                    below += 1
                halfw.append(1.96 * sig)
        n = inside + above + below
        cov_rows.append(dict(
            horizon=h, n=n, inside=inside, above=above, below=below,
            coverage=round(100.0 * inside / n, 1) if n else None,
            median_halfwidth=round(float(np.median(halfw)), 3) if halfw else None))
    covdf = pd.DataFrame(cov_rows)
    covdf.to_csv(INTERVAL_COVERAGE, index=False, encoding="utf-8-sig")
    print("покрытие 95% интервалов по горизонтам (финальный итог):")
    print(covdf.to_string(index=False))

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
    # Применяется к интенсивным показателям (числитель = число случаев).
    # k (доля выбытия) оценивается как медиана(впервые[t]/контингент[t-1]) за последние 5 лет.
    # Это «коэффициент обновления», а не прямое измерение выбытия: в стационарном ряду приток
    # равен оттоку, поэтому впервые/контингент = доля выбытия; при росте фактическое выбытие
    # выше на (контингент[t-1] − контингент[t])/контингент[t-1]. Рекурсия каждый год добавляет
    # приток впервые[t], поэтому тренд сохраняется; K_CLIP_IO обрезает выбросы (0.5%–20%).
    # Применимость проверяется backtest-ом полной цепочки (ревью п.8).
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

    # ---------- согласование итогов по разрезам (п.3) ----------
    # Полные непересекающиеся разрезы должны в сумме давать общий итог. После
    # балансовой модели части (пол/возраст/город-село/нозологии) расходятся с итогом,
    # т.к. прогнозировались и корректировались отдельно (ревью п.3: 70 085 vs
    # 70 168 / 69 791 / 69 987). Масштабируем части пропорционально так, чтобы
    # сумма = итогу (для первичной и общей заболеваемости).
    scale_by_id = {r["id"]: r["scale"] for r in refs}
    reconcile_sets = [
        ("id_2.1", ["id_3.1", "id_3.2"]),
        ("id_2.1", [f"id_3.{i}" for i in range(4, 10)]),
        ("id_2.1", ["id_3.11", "id_3.12"]),
        ("id_2.1", ["id_3.13", "id_3.14", "id_3.15"]),
        ("id_2.2", ["id_4.1", "id_4.2"]),
        ("id_2.2", [f"id_4.{i}" for i in range(4, 10)]),
        ("id_2.2", ["id_4.11", "id_4.12"]),
        ("id_2.2", ["id_4.13", "id_4.14", "id_4.15"]),
    ]
    n_recon = 0
    for total_id, part_ids in reconcile_sets:
        for y in FORECAST_YEARS:
            total = fcdf[(fcdf.id == total_id) & (fcdf.year == y)]
            if total.empty or pd.isna(total.numerator.iloc[0]):
                continue
            total_num = total.numerator.iloc[0]
            parts = fcdf[(fcdf.id.isin(part_ids)) & (fcdf.year == y)]
            if parts.empty or parts.numerator.isna().any():
                continue  # согласуем только при наличии всех частей
            s = parts.numerator.sum()
            if pd.isna(s) or s <= 0:
                continue
            f = total_num / s
            for eid in part_ids:
                mask = (fcdf.id == eid) & (fcdf.year == y)
                if not mask.any() or pd.isna(fcdf.loc[mask, "numerator"].iloc[0]):
                    continue
                num = fcdf.loc[mask, "numerator"].iloc[0] * f
                den = fcdf.loc[mask, "denominator"].iloc[0]
                sc = scale_by_id.get(eid, 1)
                ind = num / den * sc if (pd.notna(den) and den) else np.nan
                fcdf.loc[mask, "numerator"] = num
                fcdf.loc[mask, "indicator"] = ind
                fcdf.loc[mask, "lo"] = np.nan
                fcdf.loc[mask, "hi"] = np.nan
                fcdf.loc[mask, "forecast_model"] = "согласование (разрезы)"
                n_recon += 1
    print(f"согласование разрезов: {n_recon} правок")

    # ---------- пересчёт долей (структур) из окончательных числителей ----------
    # После балансовой модели и согласования числители «общей» заболеваемости
    # (id_2.2, id_4.*) изменились. Доли/структуры (is_proportion) считались в
    # основном цикле из сырых ячеек и теперь расходятся с итогами (ревью п.2:
    # «доля мужчин 60,1% против 41018/70085 = 58,5%»). Пересчитываем их из
    # окончательных числителей составляющих, чтобы доля воспроизводилась из итогов.
    def _norm(expr):
        return re.sub(r"\s+", "", str(expr))

    num_by_expr = {}
    for ref in refs:
        if ref["den_type"] == "population" and ref["num_expr"]:
            m = fcdf[fcdf.id == ref["id"]].set_index("year")["numerator"].to_dict()
            num_by_expr.setdefault(_norm(ref["num_expr"]), {}).update(m)

    n_recomp = 0
    for ref in refs:
        if not (ref["is_proportion"] and ref["den_type"] == "cell"):
            continue
        part = num_by_expr.get(_norm(ref["num_expr"]))
        whole = num_by_expr.get(_norm(ref["den_expr"]))
        if not part or not whole:
            continue
        for y in FORECAST_YEARS:
            pv = part.get(y, np.nan)
            wv = whole.get(y, np.nan)
            if pd.isna(pv) or pd.isna(wv) or wv == 0:
                continue
            if ref["is_proportion"] and pv > wv:
                pv = wv  # доля части в целом не превышает 100%
            ind = pv / wv * ref["scale"]
            m2 = (fcdf.id == ref["id"]) & (fcdf.year == y)
            fcdf.loc[m2, "numerator"] = pv
            fcdf.loc[m2, "denominator"] = wv
            fcdf.loc[m2, "indicator"] = ind
            fcdf.loc[m2, "lo"] = np.nan
            fcdf.loc[m2, "hi"] = np.nan
            fcdf.loc[m2, "forecast_model"] = "доля (из итогов)"
            n_recomp += 1
    print(f"пересчёт долей из окончательных числителей: {n_recomp} строк")

    # --- пустые интервалы (ревью п.9): после баланса/согласования часть lo/hi сброшена ---
    fcf = fcdf[fcdf.year.isin(FORECAST_YEARS)]
    n_empty = int(fcf.lo.isna().sum())
    empty_models = fcf[fcf.lo.isna()].forecast_model.value_counts(dropna=False).to_dict()
    print(f"пустые интервалы в прогнозе: {n_empty} из {len(fcf)} строк")
    for k, v in sorted(empty_models.items(), key=lambda x: str(x[0])):
        print(f"  {k}: {v}")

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



# ================= forecast_szz.py =================
# -*- coding: utf-8 -*-
"""
Прогноз показателей СЗЗ (Россия + регионы) до 2030 года — «согласованный».

Подход (без внешних данных о населении, без Excel-кросстабов):
  1) знаменатель «на 100 тыс» восстанавливается из пары абс/относительно
     (pop = абс / rate * 100000) — это среднегодовая численность;
  2) численность прогнозируется на 2026–2030 (2 трендовые модели по последним
     5 годам + walk-forward);
  3) показатель «на 100 тыс» прогнозируется напрямую;
  4) «абс. число» = прогноз rate × прогноз населения / 100000 (согласованность).

Выход (новые файлы, исходники не меняются):
  data/prepared/szz_population_forecast_2030.csv
  data/prepared/psychiatry_russia_forecast_2030.csv
  data/prepared/psychiatry_regions_forecast_2030.csv
  data/prepared/szz_forecast_validation.csv
"""
import os
import numpy as np
import pandas as pd


BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MARTS = os.path.join(BASE, "data", "marts")
PREPARED = os.path.join(BASE, "data", "prepared")
REGIONS_SRC = os.path.join(MARTS, "psychiatry_regions.csv")
RUSSIA_SRC = os.path.join(MARTS, "psychiatry_russia.csv")

POP_OUT = os.path.join(PREPARED, "szz_population_forecast_2030.csv")
RUSSIA_OUT = os.path.join(PREPARED, "psychiatry_russia_forecast_2030.csv")
REGIONS_OUT = os.path.join(PREPARED, "psychiatry_regions_forecast_2030.csv")
VALIDATION_SZZ = os.path.join(PREPARED, "szz_forecast_validation.csv")
COMPARE = os.path.join(PREPARED, "szz_forecast_compare.csv")

FORECAST_YEARS_SZZ = [2026, 2027, 2028, 2029, 2030]
HORIZON_SZZ = 5

ABS = "абс. число"
RATE = "на 100 тыс."

# Коэффициент выбытия для балансового прогноза общей заболеваемости
K_CLIP = (0.005, 0.08)  # k: 0.5% — минимум (гарантирует сходимость), 8% — потолок
K_YEARS = 5             # медиана k по последним N годам


def measure(name):
    """Мера (после « — ») из названия строки: «всего», «психозы…» и т.п."""
    return str(name).split(" — ")[-1].strip()


# ---------------------------------------------------------------------------
# Модели и выбор (walk-forward, адаптивное окно) — в forecast_models.py
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Восстановление численности (знаменателя) из пары абс/rate
# ---------------------------------------------------------------------------
def recover_population(rg, ru):
    """[territory, territory_type, year, pop] — среднегодовая численность (оценка)."""
    out = []
    # регионы: 4.3 и 4.6, мера «всего пациентов»
    regs = []
    for t in ["4.3", "4.6"]:
        s = rg[(rg["table"] == t) & (rg["name"].apply(measure) == "всего пациентов")]
        piv = s.pivot_table(index=["region", "year"], columns="measure_type",
                            values="value", aggfunc="first").reset_index()
        if ABS in piv and RATE in piv:
            piv["pop"] = piv[ABS] / piv[RATE] * 100000
            regs.append(piv[["region", "year", "pop"]])
    reg = pd.concat(regs).groupby(["region", "year"])["pop"].mean().reset_index()
    reg["territory"] = reg["region"]
    reg["territory_type"] = "region"
    out.append(reg[["territory", "territory_type", "year", "pop"]])

    # Россия: 4.1, 4.2 (обе меры) + 4.4(абс)+4.5(rate), мера «всего»
    rus = []
    for t in ["4.1", "4.2"]:
        s = ru[(ru["table"] == t) & (ru["name"].apply(measure) == "всего")]
        piv = s.pivot_table(index="year", columns="measure_type",
                            values="value", aggfunc="first").reset_index()
        if ABS in piv and RATE in piv:
            piv["pop"] = piv[ABS] / piv[RATE] * 100000
            rus.append(piv[["year", "pop"]])
    a44 = ru[(ru["table"] == "4.4") & (ru["name"].apply(measure) == "всего")][["year", "value"]].rename(columns={"value": "abs"})
    a45 = ru[(ru["table"] == "4.5") & (ru["name"].apply(measure) == "всего")][["year", "value"]].rename(columns={"value": "rate"})
    if len(a44) and len(a45):
        j = a44.merge(a45, on="year")
        j["pop"] = j["abs"] / j["rate"] * 100000
        rus.append(j[["year", "pop"]])
    ru_df = pd.concat(rus).groupby("year")["pop"].mean().reset_index()
    ru_df["territory"] = "Россия"
    ru_df["territory_type"] = "russia"
    out.append(ru_df[["territory", "territory_type", "year", "pop"]])

    return pd.concat(out, ignore_index=True)


# ---------------------------------------------------------------------------
# Прогноз численности по территориям
# ---------------------------------------------------------------------------
def _szz_population(pop_df):
    """Факт (оценка) + прогноз 2026–2030. Регионы — независимый тренд;
    Россия — top-up (сумма регионов), т.к. общий тренд идёт от регионов."""
    fc_rows, val = [], []
    # 1) регионы — независимый трендовый прогноз
    for (tt, terr), g in pop_df.groupby(["territory_type", "territory"]):
        if tt != "region":
            continue
        g = g.sort_values("year")
        years = g["year"].astype(int).tolist()
        vals = g["pop"].tolist()
        fc, best, sigma, mae = forecast_series(years, vals, FORECAST_YEARS_SZZ, HORIZON_SZZ, reversion=False)
        for i, ty in enumerate(FORECAST_YEARS_SZZ):
            h = i + 1
            v = max(0.0, fc[i]) if pd.notna(fc[i]) else np.nan
            lo = v - 1.96 * sigma[h] if (h in sigma and pd.notna(v)) else np.nan
            hi = v + 1.96 * sigma[h] if (h in sigma and pd.notna(v)) else np.nan
            fc_rows.append({"territory_type": tt, "territory": terr, "year": ty,
                            "pop": v, "lo": lo, "hi": hi, "origin": "прогноз"})
        val.append({"kind": "население", "territory": terr, "model": label(best) if best else None,
                    "n_obs": len(years),
                    "mae": round(mae.get(best, np.nan), 1) if best else np.nan})
    fc_df = pd.DataFrame(fc_rows)
    # 2) Россия — top-up: сумма прогнозов регионов
    ru_fc = fc_df.groupby("year", as_index=False).agg(
        pop=("pop", "sum"), lo=("lo", "sum"), hi=("hi", "sum"))
    ru_fc["territory_type"] = "russia"
    ru_fc["territory"] = "Россия"
    ru_fc["origin"] = "прогноз"
    val.append({"kind": "население", "territory": "Россия",
                "model": "top-up (сумма регионов)", "n_obs": 0, "mae": np.nan})
    fc_df = pd.concat([fc_df, ru_fc[fc_df.columns]], ignore_index=True)

    fact = pop_df.copy()
    fact["lo"] = np.nan
    fact["hi"] = np.nan
    fact["origin"] = "оценка (из абс/rate)"
    cols = ["territory_type", "territory", "year", "pop", "lo", "hi", "origin"]
    pop_out = pd.concat([fact[cols], fc_df[cols]], ignore_index=True)
    return pop_out, fc_df, val


# ---------------------------------------------------------------------------
# Прогноз показателей регионов и России
# ---------------------------------------------------------------------------
def pop_lookup(pop_fc):
    """territory -> Series(year -> pop)."""
    return {t: g.set_index("year")["pop"] for t, g in pop_fc.groupby("territory")}


def _append_series(rows, fc, sigma, pop, ty, key, name, table, rate_table, origin="прогноз", model=None):
    """Добавляет строку rate (с интервалом) и абс (выводной) для одного года."""
    h = ty - 2025  # горизонт прогноза
    if pd.isna(fc[h - 1]):
        return
    rate = max(0.0, fc[h - 1])  # ставка неотрицательна
    lo = max(0.0, rate - 1.96 * sigma[h]) if h in sigma else np.nan
    hi = max(0.0, rate + 1.96 * sigma[h]) if h in sigma else np.nan
    abs_v = rate * pop / 100000 if pd.notna(pop) else np.nan
    rows.append({"year": ty, "table": table, "name": name,
                 "measure_type": RATE, "value": rate, "lo": lo, "hi": hi,
                 "origin": origin, "forecast_model": model, **key})
    rows.append({"year": ty, "table": rate_table, "name": name,
                 "measure_type": ABS, "value": abs_v, "lo": np.nan, "hi": np.nan,
                 "origin": origin, "forecast_model": model, **key})


# --- Нозологии и согласование (reconciliation) ---
REGION_TOTAL = "всего пациентов"
REGION_PARTS = ["психозы и состояния слабоумия",
                "психические расстройства непсихотического характера",
                "умственная отсталость"]
RUSSIA_TOTAL = "всего"
RUSSIA_PARTS = ["психозы и состояния слабоумия",
                "психические расстройства непсихотического характера",
                "умственная отсталость"]
RUSSIA_SCHIZ = "в том числе шизофрения"


def _k_of(prim_fact, obsh_fact):
    """Стационарный k = медиана(Первичная[t]/Общая[t-1]) по последним K_YEARS."""
    ks = [prim_fact[y] / obsh_fact[y - 1]
          for y in sorted(obsh_fact)
          if (y - 1) in obsh_fact and y in prim_fact
          and obsh_fact[y - 1] > 0 and prim_fact[y] > 0]
    return float(np.clip(np.median(ks[-K_YEARS:]), *K_CLIP)) if ks else None


def _balance(prim_fact, obsh_fact, prim_abs_fc, prim_sigma_abs):
    """Баланс одной меры: Общая[t] = Общая[t-1]·(1-k) + Первичная[t] (+ интервалы).

    Интервал — пропагация неопределённости прогноза первичной через рекурсию
    (k считается детерминированным). Возвращает (out, lo, hi, k) или (None,...).
    """
    k = _k_of(prim_fact, obsh_fact)
    if k is None or not obsh_fact:
        return None, None, None, None
    o = float(obsh_fact[max(obsh_fact)])
    var = 0.0
    out, lo, hi = {}, {}, {}
    for ty in FORECAST_YEARS_SZZ:
        p = prim_abs_fc.get(ty, 0.0) or 0.0
        o = o * (1 - k) + p
        var = var * (1 - k) ** 2 + (prim_sigma_abs.get(ty, 0.0) or 0.0) ** 2
        s = float(np.sqrt(var))
        out[ty] = max(0.0, o)
        lo[ty] = max(0.0, o - 1.96 * s)
        hi[ty] = o + 1.96 * s
    return out, lo, hi, k


def _reconcile(series, lo=None, hi=None, total_key=REGION_TOTAL, parts=REGION_PARTS):
    """Пропорционально масштабирует составляющие так, чтобы их сумма = итогу."""
    for ty in FORECAST_YEARS_SZZ:
        total = series.get(total_key, {}).get(ty)
        if not total:
            continue
        s = sum(series.get(m, {}).get(ty, 0.0) for m in parts)
        if s > 0:
            f = total / s
            for m in parts:
                if m in series and ty in series[m]:
                    series[m][ty] *= f
                    if lo is not None and m in lo and ty in lo[m]:
                        lo[m][ty] *= f
                    if hi is not None and m in hi and ty in hi[m]:
                        hi[m][ty] *= f


def reconcile_russia_bottomup(ru_fc, reg_fc, pop_fc):
    """Bottom-up согласование: РФ = сумма регионов (для общих мер).

    Для мер «всего» + 3 нозологии перезаписываем прогноз РФ суммой региональных
    прогнозов (абс); rate = абс / население РФ × 100000. Шизофрения сохраняет
    свою долю в психозах (из исходного прогноза РФ). КЛП (4.2) — только РФ,
    не согласуется. Гарантирует согласованность РФ ≈ Σ регионов.
    """
    if reg_fc is None or reg_fc.empty:
        return ru_fc
    pop = pop_lookup(pop_fc)
    p = pop.get("Россия")
    reg = reg_fc.copy()
    reg["m"] = reg["name"].apply(measure)
    reg_abs = reg[(reg["measure_type"] == ABS) & (reg["year"].isin(FORECAST_YEARS_SZZ))]
    sums = reg_abs.groupby(["table", "m", "year"])["value"].sum()

    ru = ru_fc.copy()
    ru["m"] = ru["name"].apply(measure)
    meas_map = {REGION_TOTAL: RUSSIA_TOTAL}
    for part in REGION_PARTS:
        meas_map[part] = part

    # доля шизофрении в психозах (до согласования) — сохраняем структуру
    schiz_ratio = {}
    for tbl in ["4.1", "4.4"]:
        for ty in FORECAST_YEARS_SZZ:
            sch = ru[(ru["table"] == tbl) & (ru["m"] == RUSSIA_SCHIZ)
                     & (ru["year"] == ty) & (ru["measure_type"] == ABS)]["value"].sum()
            psz = ru[(ru["table"] == tbl) & (ru["m"] == RUSSIA_PARTS[0])
                     & (ru["year"] == ty) & (ru["measure_type"] == ABS)]["value"].sum()
            schiz_ratio[(tbl, ty)] = (sch / psz) if psz else np.nan

    for t_reg, t_ru_abs, t_ru_rate in [("4.3", "4.1", "4.1"), ("4.6", "4.4", "4.5")]:
        for m_reg, m_ru in meas_map.items():
            for ty in FORECAST_YEARS_SZZ:
                bottom = sums.get((t_reg, m_reg, ty), np.nan)
                if pd.isna(bottom):
                    continue
                pp = p.get(ty) if p is not None else None
                rate = bottom / pp * 100000 if (pp and pp > 0) else np.nan
                for tbl, mt, val in [(t_ru_abs, ABS, bottom), (t_ru_rate, RATE, rate)]:
                    mask = ((ru["table"] == tbl) & (ru["m"] == m_ru) & (ru["year"] == ty)
                            & (ru["measure_type"] == mt))
                    if mask.any():
                        ru.loc[mask, "value"] = max(0.0, val)
                        if mt == RATE:
                            ru.loc[mask, "lo"] = np.nan
                            ru.loc[mask, "hi"] = np.nan
                        ru.loc[mask, "forecast_model"] = "bottom-up (регионы)"

    # шизофрения: сохраняем долю в психозах (пересчёт под новый уровень психозов)
    for t_ru_abs, t_ru_rate in [("4.1", "4.1"), ("4.4", "4.5")]:
        for ty in FORECAST_YEARS_SZZ:
            r = schiz_ratio.get((t_ru_abs, ty))
            if pd.isna(r):
                continue
            psz = ru[(ru["table"] == t_ru_abs) & (ru["m"] == RUSSIA_PARTS[0])
                     & (ru["year"] == ty) & (ru["measure_type"] == ABS)]["value"].sum()
            if not psz:
                continue
            sch_abs = r * psz
            pp = p.get(ty) if p is not None else None
            sch_rate = sch_abs / pp * 100000 if (pp and pp > 0) else np.nan
            for tbl, mt, val in [(t_ru_abs, ABS, sch_abs), (t_ru_rate, RATE, sch_rate)]:
                mask = ((ru["table"] == tbl) & (ru["m"] == RUSSIA_SCHIZ)
                        & (ru["year"] == ty) & (ru["measure_type"] == mt))
                if mask.any():
                    ru.loc[mask, "value"] = max(0.0, val)
                    if mt == RATE:
                        ru.loc[mask, "lo"] = np.nan
                        ru.loc[mask, "hi"] = np.nan
                    ru.loc[mask, "forecast_model"] = "bottom-up (регионы)"
    return ru.drop(columns=["m"])


def reconcile_regions_mint_wls(ru_fc, reg_fc, rg, pop_fc):
    """MinT-WLS (диагональная ковариация): регионы поправляются к итогу РФ
    обратно пропорционально своей надёжности.

    Разрыв `e = РФ(мера) − Σ регионов(мера)` распределяется по регионам аддитивно
    с весами `var_i / Σ var_j`, где `var_i` — дисперсия годовых изменений региона
    (прокси надёжности прогноза). Надёжные регионы (низкая дисперсия) сохраняют
    свой тренд, шумные — подтягиваются к итогу. Лучше наивного масштабирования,
    которое трогает всех одинаково и искажает локальную динамику.
    """
    if reg_fc is None or reg_fc.empty:
        return reg_fc
    ru = ru_fc.copy()
    ru["m"] = ru["name"].apply(measure)
    reg = reg_fc.copy()
    reg["m"] = reg["name"].apply(measure)
    pop = pop_lookup(pop_fc)
    # прокси надёжности: дисперсия годовых изменений «всего пациентов» (rate) по факту,
    # отдельно для первичной (4.3) и общей (4.6)
    fact = rg.copy()
    fact["m"] = fact["name"].apply(measure)
    vols = {}
    for (region, tbl), g in fact[fact["m"] == REGION_TOTAL].groupby(["region", "table"]):
        d = g.sort_values("year")["value"].diff().dropna()
        vols[(region, str(tbl))] = float(d.var()) if len(d) >= 2 else 0.0
    meas_map = {REGION_TOTAL: RUSSIA_TOTAL}
    for part in REGION_PARTS:
        meas_map[part] = part
    for t_reg, t_ru in [("4.3", "4.1"), ("4.6", "4.4")]:
        regs = list(reg[reg["table"] == t_reg]["region"].unique())
        w = {r: vols.get((r, t_reg), 0.0) + 1e-9 for r in regs}
        wsum = sum(w.values())
        for ty in FORECAST_YEARS_SZZ:
            for m_reg, m_ru in meas_map.items():
                top = ru[(ru["table"] == t_ru) & (ru["m"] == m_ru) & (ru["year"] == ty)
                         & (ru["measure_type"] == ABS)]["value"].sum()
                bottom = reg[(reg["table"] == t_reg) & (reg["m"] == m_reg) & (reg["year"] == ty)
                             & (reg["measure_type"] == ABS)]["value"].sum()
                if pd.isna(top) or not bottom:
                    continue
                e = top - bottom
                for r in regs:
                    adj = e * (w[r] / wsum)
                    abs_m = ((reg["region"] == r) & (reg["table"] == t_reg)
                             & (reg["m"] == m_reg) & (reg["year"] == ty)
                             & (reg["measure_type"] == ABS))
                    if not abs_m.any():
                        continue
                    new_abs = max(0.0, float(reg.loc[abs_m, "value"].iloc[0]) + adj)
                    reg.loc[abs_m, "value"] = new_abs
                    reg.loc[abs_m, "forecast_model"] = "minT-WLS (согласование)"
                    rate_m = ((reg["region"] == r) & (reg["table"] == t_reg)
                              & (reg["m"] == m_reg) & (reg["year"] == ty)
                              & (reg["measure_type"] == RATE))
                    pp = pop.get(r)
                    pop_y = pp.get(ty) if pp is not None else None
                    if rate_m.any() and pop_y:
                        reg.loc[rate_m, "value"] = max(0.0, new_abs / pop_y * 100000)
                        reg.loc[rate_m, "lo"] = np.nan
                        reg.loc[rate_m, "hi"] = np.nan
                        reg.loc[rate_m, "forecast_model"] = "minT-WLS (согласование)"
    return reg.drop(columns=["m"])


def forecast_region_file(rg, pop_fc):
    """Прогноз регионов.

    Первичная (4.3) — трендовый прогноз всех мер + согласование (сумма частей = всего).
    Общая (4.6) — балансовый прогноз всех мер из первичной + согласование + интервалы.
    forecast_model: имя трендовой модели или «баланс (k=…)».
    Возвращает (rows, val, cmp) — cmp: сравнение старого/нового прогноза «всего».
    """
    rg = rg.copy()
    rg["m"] = rg["name"].apply(measure)
    dist = rg.drop_duplicates("region").set_index("region")["district"].to_dict()
    pop = pop_lookup(pop_fc)
    all_meas = [REGION_TOTAL] + REGION_PARTS
    rows, val, cmp_rows = [], [], []
    for region, grp in rg.groupby("region"):
        p = pop.get(region)
        if p is None:
            continue
        name43_of = {measure(n): n for n in grp[grp["table"] == "4.3"].name.unique()}
        name46_of = {measure(n): n for n in grp[grp["table"] == "4.6"].name.unique()}
        # --- первичная 4.3: трендовый прогноз каждой меры ---
        prim_rate, prim_sigma, prim_model = {}, {}, {}
        sub43 = grp[grp["table"] == "4.3"]
        for name, s in sub43.groupby("name"):
            sr = s[s["measure_type"] == RATE].sort_values("year")
            if sr.empty:
                continue
            fc, best, sigma, mae = forecast_series(sr["year"].astype(int).tolist(),
                                                   sr["value"].tolist(), FORECAST_YEARS_SZZ, HORIZON_SZZ,
                                                   reversion=False)
            m = measure(name)
            prim_rate[m] = {ty: max(0.0, fc[i]) for i, ty in enumerate(FORECAST_YEARS_SZZ) if pd.notna(fc[i])}
            prim_sigma[m] = sigma
            prim_model[m] = label(best) if best else None
            val.append({"kind": "показатель", "territory": region, "table": "4.3",
                        "name": name, "model": prim_model[m], "n_obs": len(sr),
                        "mae": round(mae.get(best, np.nan), 2) if best else np.nan})
        # согласование первичной: психозы + ПРНХ + УО = всего
        _reconcile(prim_rate, total_key=REGION_TOTAL, parts=REGION_PARTS)
        # запись первичной (rate + абс), с интервалами
        for m in all_meas:
            if m not in prim_rate:
                continue
            for ty in FORECAST_YEARS_SZZ:
                rate = prim_rate[m].get(ty)
                if rate is None:
                    continue
                h = ty - 2025
                sig = prim_sigma[m].get(h)
                lo = max(0.0, rate - 1.96 * sig) if sig is not None else np.nan
                hi = rate + 1.96 * sig if sig is not None else np.nan
                abs_v = rate * p.get(ty) / 100000 if p.get(ty) else np.nan
                rows.append({"year": ty, "table": "4.3", "name": name43_of[m],
                             "measure_type": RATE, "value": rate, "lo": lo, "hi": hi,
                             "origin": "прогноз", "forecast_model": prim_model[m],
                             "region": region, "district": dist.get(region, "")})
                rows.append({"year": ty, "table": "4.3", "name": name43_of[m],
                             "measure_type": ABS, "value": abs_v, "lo": np.nan, "hi": np.nan,
                             "origin": "прогноз", "forecast_model": prim_model[m],
                             "region": region, "district": dist.get(region, "")})
        # --- факт-абс (для k и старта баланса) ---
        prim_fact = {m: {int(y): v for y, v in grp[(grp["table"] == "4.3") & (grp["m"] == m)
                         & (grp["measure_type"] == ABS)].groupby("year")["value"].agg("first").items()}
                     for m in all_meas}
        obsh_fact = {m: {int(y): v for y, v in grp[(grp["table"] == "4.6") & (grp["m"] == m)
                         & (grp["measure_type"] == ABS)].groupby("year")["value"].agg("first").items()}
                     for m in all_meas}
        # --- общая 4.6: трендовый прогноз каждой меры (сохраняет динамику) ---
        obsh_rate, obsh_sigma, obsh_model = {}, {}, {}
        sub46 = grp[grp["table"] == "4.6"]
        for name, s in sub46.groupby("name"):
            sr = s[s["measure_type"] == RATE].sort_values("year")
            if sr.empty:
                continue
            fc, best, sigma, mae = forecast_series(sr["year"].astype(int).tolist(),
                                                   sr["value"].tolist(), FORECAST_YEARS_SZZ, HORIZON_SZZ,
                                                   reversion=False)
            m = measure(name)
            obsh_rate[m] = {ty: max(0.0, fc[i]) for i, ty in enumerate(FORECAST_YEARS_SZZ) if pd.notna(fc[i])}
            obsh_sigma[m] = sigma
            obsh_model[m] = label(best) if best else None
            val.append({"kind": "показатель", "territory": region, "table": "4.6",
                        "name": name, "model": obsh_model[m], "n_obs": len(sr),
                        "mae": round(mae.get(best, np.nan), 2) if best else np.nan})
        _reconcile(obsh_rate, total_key=REGION_TOTAL, parts=REGION_PARTS)
        # запись общей
        for m in all_meas:
            if m not in obsh_rate:
                continue
            for ty in FORECAST_YEARS_SZZ:
                rate = obsh_rate[m].get(ty)
                if rate is None:
                    continue
                h = ty - 2025
                sig = obsh_sigma[m].get(h)
                lo = max(0.0, rate - 1.96 * sig) if sig is not None else np.nan
                hi = rate + 1.96 * sig if sig is not None else np.nan
                abs_v = rate * p.get(ty) / 100000 if p.get(ty) else np.nan
                rows.append({"year": ty, "table": "4.6", "name": name46_of[m],
                             "measure_type": RATE, "value": rate, "lo": lo, "hi": hi,
                             "origin": "прогноз", "forecast_model": obsh_model[m],
                             "region": region, "district": dist.get(region, "")})
                rows.append({"year": ty, "table": "4.6", "name": name46_of[m],
                             "measure_type": ABS, "value": abs_v, "lo": np.nan, "hi": np.nan,
                             "origin": "прогноз", "forecast_model": obsh_model[m],
                             "region": region, "district": dist.get(region, "")})
        # --- сравнение «всего»: итоговый тренд (для отчёта) ---
        sr_all = grp[(grp["table"] == "4.6") & (grp["m"] == REGION_TOTAL)
                     & (grp["measure_type"] == RATE)].sort_values("year")
        if not sr_all.empty and REGION_TOTAL in obsh_rate:
            for ty in FORECAST_YEARS_SZZ:
                new_rate = obsh_rate[REGION_TOTAL].get(ty, np.nan)
                cmp_rows.append({"region": region, "year": ty,
                                 "old_rate": np.nan, "new_rate": new_rate,
                                 "old_abs": np.nan,
                                 "new_abs": new_rate * p.get(ty) / 100000
                                 if (p.get(ty) and pd.notna(new_rate)) else np.nan,
                                 "diff_pct": np.nan, "k": np.nan})
    return pd.DataFrame(rows), pd.DataFrame(val), pd.DataFrame(cmp_rows)


def forecast_russia_file(ru, pop_fc):
    """Прогноз России: первичная (4.1+4.2) — тренд; общая (4.4/4.5) — баланс с согласованием и интервалами."""
    pop = pop_lookup(pop_fc)
    p = pop.get("Россия")
    ru = ru.copy()
    ru["m"] = ru["name"].apply(measure)
    all_meas = [RUSSIA_TOTAL] + RUSSIA_PARTS + [RUSSIA_SCHIZ]
    rows, val = [], []
    prim_rate, prim_sigma, prim_model = {}, {}, {}
    name_of = {t: {measure(n): n for n in ru[ru["table"] == t].name.unique()} for t in ["4.1", "4.2"]}
    for table in ["4.1", "4.2"]:
        prim_rate[table], prim_sigma[table], prim_model[table] = {}, {}, {}
        sub = ru[ru["table"] == table]
        for name, s in sub.groupby("name"):
            sr = s[s["measure_type"] == RATE].sort_values("year")
            if sr.empty:
                continue
            fc, best, sigma, mae = forecast_series(sr["year"].astype(int).tolist(),
                                                   sr["value"].tolist(), FORECAST_YEARS_SZZ, HORIZON_SZZ,
                                                   reversion=False)
            m = measure(name)
            prim_rate[table][m] = {ty: max(0.0, fc[i]) for i, ty in enumerate(FORECAST_YEARS_SZZ) if pd.notna(fc[i])}
            prim_sigma[table][m] = sigma
            prim_model[table][m] = label(best) if best else None
            val.append({"kind": "показатель", "territory": "Россия", "table": table,
                        "name": name, "model": prim_model[table][m], "n_obs": len(sr),
                        "mae": round(mae.get(best, np.nan), 2) if best else np.nan})
    # согласование первичной + запись (после согласования, с интервалами)
    for table in ["4.1", "4.2"]:
        _reconcile(prim_rate[table], total_key=RUSSIA_TOTAL, parts=RUSSIA_PARTS)
        for m in [RUSSIA_TOTAL] + RUSSIA_PARTS + [RUSSIA_SCHIZ]:
            if m not in prim_rate[table]:
                continue
            name = name_of[table][m]
            for ty in FORECAST_YEARS_SZZ:
                rate = prim_rate[table][m].get(ty)
                if rate is None:
                    continue
                h = ty - 2025
                sig = prim_sigma[table][m].get(h)
                lo = max(0.0, rate - 1.96 * sig) if sig is not None else np.nan
                hi = rate + 1.96 * sig if sig is not None else np.nan
                abs_v = rate * p.get(ty) / 100000 if p.get(ty) else np.nan
                rows.append({"year": ty, "table": table, "name": name,
                             "measure_type": RATE, "value": rate, "lo": lo, "hi": hi,
                             "origin": "прогноз", "forecast_model": prim_model[table][m]})
                rows.append({"year": ty, "table": table, "name": name,
                             "measure_type": ABS, "value": abs_v, "lo": np.nan, "hi": np.nan,
                             "origin": "прогноз", "forecast_model": prim_model[table][m]})
    name45_of = {measure(n): n for n in ru[ru["table"] == "4.5"].name.unique()}
    name44_of = {measure(n): n for n in ru[ru["table"] == "4.4"].name.unique()}
    prim_fact, obsh_fact = {}, {}
    for m in all_meas:
        dn = ru[(ru["table"] == "4.1") & (ru["m"] == m) & (ru["measure_type"] == ABS)].groupby("year")["value"].agg("first")
        prim_fact[m] = {int(y): (dn.get(y, 0) or 0) for y in dn.index}
        obsh_fact[m] = {int(y): v for y, v in ru[(ru["table"] == "4.4") & (ru["m"] == m)
                        & (ru["measure_type"] == ABS)].groupby("year")["value"].agg("first").items()}
    obsh, obsh_lo, obsh_hi, ks = {}, {}, {}, {}
    for m in all_meas:
        if not obsh_fact.get(m):
            continue
        prim_abs_fc, prim_sigma_abs = {}, {}
        for ty in FORECAST_YEARS_SZZ:
            r = (prim_rate["4.1"].get(m, {}).get(ty, 0) or 0)
            pp = p.get(ty)
            if not pp:
                continue
            prim_abs_fc[ty] = r * pp / 100000
            s1 = prim_sigma["4.1"].get(m, {}).get(ty - 2025)
            if s1 is not None:
                prim_sigma_abs[ty] = s1 * pp / 100000
        o, lo, hi, k = _balance(prim_fact.get(m, {}), obsh_fact.get(m, {}), prim_abs_fc, prim_sigma_abs)
        if o is None:
            continue
        obsh[m], obsh_lo[m], obsh_hi[m], ks[m] = o, lo, hi, k
    _reconcile(obsh, obsh_lo, obsh_hi, total_key=RUSSIA_TOTAL, parts=RUSSIA_PARTS)
    if RUSSIA_SCHIZ in obsh and RUSSIA_PARTS[0] in obsh:
        for ty in FORECAST_YEARS_SZZ:
            if obsh[RUSSIA_SCHIZ][ty] > obsh[RUSSIA_PARTS[0]][ty]:
                obsh[RUSSIA_SCHIZ][ty] = obsh[RUSSIA_PARTS[0]][ty]
                obsh_lo[RUSSIA_SCHIZ][ty] = min(obsh_lo[RUSSIA_SCHIZ][ty], obsh[RUSSIA_PARTS[0]][ty])
                obsh_hi[RUSSIA_SCHIZ][ty] = min(obsh_hi[RUSSIA_SCHIZ][ty], obsh[RUSSIA_PARTS[0]][ty])
    for m in obsh:
        model = f"баланс (k={ks[m]:.1%})"
        for ty in FORECAST_YEARS_SZZ:
            abs_v = obsh[m][ty]
            pp = p.get(ty)
            rate_v = abs_v / pp * 100000 if pp else np.nan
            lo_v = obsh_lo[m][ty] / pp * 100000 if pp else np.nan
            hi_v = obsh_hi[m][ty] / pp * 100000 if pp else np.nan
            rows.append({"year": ty, "table": "4.5", "name": name45_of[m],
                         "measure_type": RATE, "value": rate_v, "lo": lo_v, "hi": hi_v,
                         "origin": "прогноз", "forecast_model": model})
            rows.append({"year": ty, "table": "4.4", "name": name44_of[m],
                         "measure_type": ABS, "value": abs_v, "lo": np.nan, "hi": np.nan,
                         "origin": "прогноз", "forecast_model": model})
        val.append({"kind": "показатель", "territory": "Россия", "table": "4.5",
                    "name": name45_of[m], "model": model, "n_obs": len(obsh_fact.get(m, {})),
                    "mae": np.nan})
    return pd.DataFrame(rows), pd.DataFrame(val)


# ---------------------------------------------------------------------------
# Оркестрация
# ---------------------------------------------------------------------------
def forecast_szz():
    rg = pd.read_csv(REGIONS_SRC)
    ru = pd.read_csv(RUSSIA_SRC)
    # нормализация значения меры (старое «на 100 000 населения» -> «на 100 тыс.»)
    for _df in (rg, ru):
        _df["measure_type"] = _df["measure_type"].astype(str).replace(
            "на 100 000 населения", "на 100 тыс.", regex=False)
    rg = rg[["year", "table", "region", "district", "name", "measure_type", "value"]].copy()
    ru = ru[["year", "table", "name", "measure_type", "value"]].copy()
    rg["table"] = rg["table"].astype(str)
    ru["table"] = ru["table"].astype(str)
    # только факт (защита: если витрины уже объединены с прогнозом)
    rg = rg[rg["year"] <= 2025]
    ru = ru[ru["year"] <= 2025]

    # 1) численность (восстановление + прогноз)
    pop_df = recover_population(rg, ru)
    pop_out, pop_fc, val_pop = _szz_population(pop_df)

    # 2) прогноз показателей
    reg_fc, val_reg, cmp_reg = forecast_region_file(rg, pop_fc)
    ru_fc, val_ru = forecast_russia_file(ru, pop_fc)

    # Bottom-up (top-up): РФ = сумма регионов — общий тренд идёт от регионов к России
    ru_fc = reconcile_russia_bottomup(ru_fc, reg_fc, pop_fc)

    # 3) запись
    pop_out.to_csv(POP_OUT, index=False, encoding="utf-8-sig")
    reg_fc.to_csv(REGIONS_OUT, index=False, encoding="utf-8-sig")
    ru_fc.to_csv(RUSSIA_OUT, index=False, encoding="utf-8-sig")
    cmp_reg.to_csv(COMPARE, index=False, encoding="utf-8-sig")
    val = pd.concat([pd.DataFrame(val_pop), pd.DataFrame(val_reg),
                     pd.DataFrame(val_ru)], ignore_index=True)
    val.to_csv(VALIDATION_SZZ, index=False, encoding="utf-8-sig")

    # 4) отчёт
    n_terr = int(pop_df["territory"].nunique())
    ind = val[val["kind"] == "показатель"]
    n_reg = int(ind[ind["territory"] != "Россия"].shape[0])
    n_ru = int(ind[ind["territory"] == "Россия"].shape[0])
    print("=== ПРОГНОЗ СЗЗ (Россия + регионы) до 2030 ===")
    print(f"численность: {n_terr} территорий (Россия + {n_terr - 1} регионов), "
          f"факт {int(pop_df['year'].min())}–{int(pop_df['year'].max())}")
    print(f"показатели: {len(ind)} рядов «на 100 тыс» (регионы {n_reg} + Россия {n_ru})")
    print("выбранные модели (показатели):")
    for m, c in ind["model"].value_counts().items():
        print(f"  {m}: {c}")
    print("выбранные модели (население):")
    for m, c in pd.DataFrame(val_pop)["model"].value_counts().items():
        print(f"  {m}: {c}")

    # пример: население Иркутской области
    irk = pop_out[(pop_out["territory"].astype(str).str.contains("Иркут", na=False))
                  & (pop_out["origin"] == "прогноз")].sort_values("year")
    if len(irk):
        print("\nНаселение Иркутской области (прогноз):")
        for _, r in irk.iterrows():
            print(f"  {int(r['year'])}: {round(r['pop']):,}".replace(",", " "))

    # пример: Россия, зарегистрировано всего (rate и абс)
    ex = ru_fc[(ru_fc["table"] == "4.5") & (ru_fc["name"].apply(measure) == "всего")].sort_values("year")
    ex_abs = ru_fc[(ru_fc["table"] == "4.4") & (ru_fc["name"].apply(measure) == "всего")].sort_values("year")
    if len(ex):
        print("\nРоссия, «зарегистрировано всего» (прогноз):")
        for _, r in ex.iterrows():
            a = ex_abs[ex_abs["year"] == r["year"]]["value"]
            av = round(a.iloc[0]) if len(a) else float("nan")
            print(f"  {int(r['year'])}: на 100 тыс {round(r['value'], 1)} | абс {av:,.0f}".replace(",", " "))

    if len(cmp_reg):
        ks = cmp_reg.drop_duplicates("region")["k"]
        print(f"\nбаланс «всего» (общая 4.6): {cmp_reg['region'].nunique()} регионов, "
              f"медиана k = {ks.median():.1%}")

    print("\nфайлы:")
    print(" ", os.path.basename(POP_OUT))
    print(" ", os.path.basename(REGIONS_OUT))
    print(" ", os.path.basename(RUSSIA_OUT))
    print(" ", os.path.basename(VALIDATION_SZZ))
    print(" ", os.path.basename(COMPARE))






def main() -> None:
    """Прогноз: население (знаменатели) -> показатели ИО -> СЗЗ.

    `python forecast.py population` — только прогноз населения. Он нужен ДО расчёта
    факта (знаменатели 2024 берутся из прогнозной возрастной структуры), поэтому в
    конвейере вызывается отдельным этапом 0 (ревью п.11).
    """
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "population":
        forecast_population()
        return
    forecast_population()
    forecast_indicators()
    forecast_szz()


if __name__ == "__main__":
    main()
