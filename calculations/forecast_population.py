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

from forecast_models import forecast_series, label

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


def main():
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


if __name__ == "__main__":
    main()