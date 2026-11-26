# -*- coding: utf-8 -*-
"""Бенчмаркинг: сравнение Иркутской области с СФО и РФ.

Строит единую плоскую витрину data/marts/benchmark_mart.csv для Tableau.

Источник: региональные данные СЗЗ (psychiatry_regions.csv, таблицы 4.3 «Первичная»
и 4.6 «Общая») — одинаковый источник для всех трёх уровней, чтобы сравнение было
«яблоки с яблоками».

Корректная агрегация (без «средней температуры по больнице»):
  - абсолютные значения: СУММА по регионам;
  - интенсивные (на 100 тыс.): СУММА(случаев) / СУММА(населения) * 100000.

Уровни: «Иркутская область» (данные региона), «Среднее по СФО» (Сибирский ФО),
«Среднее по РФ» (все 85 регионов).
"""
import os
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MARTS = os.path.join(BASE, "data", "marts")
PREPARED = os.path.join(BASE, "data", "prepared")
OUT = os.path.join(MARTS, "benchmark_mart.csv")

TARGET_REGION = "Иркутская область"
TARGET_DISTRICT = "Сибирский федеральный округ"

# Разрезы: «Все» + основные нозологии (короткие имена для дашборда)
NOSOLOGY_MAP = {
    "Все": "Все",
    "Психозы и состояния слабоумия": "ПИСС",
    "Непсихотические расстройства": "ПРНХ",
    "Умственная отсталость": "УО",
}

KEY_COLS = ["year", "morbidity_type", "nosology", "origin"]


def build_level(abs_rows: pd.DataFrame, pop_rows: pd.DataFrame, territory: str) -> pd.DataFrame:
    """Абсолютные значения (сумма) + интенсивные (SUM/SUM*100000) для одного уровня."""
    # 1) абсолютные значения — сумма по регионам
    abs_agg = (
        abs_rows.groupby(KEY_COLS, as_index=False)["value"].sum()
        .rename(columns={"value": "abs"})
    )
    # 2) население — сумма по году
    pop_year = pop_rows.groupby("year", as_index=False)["pop"].sum()
    # 3) интенсивный показатель = SUM(случаев) / SUM(населения) * 100000
    m = abs_agg.merge(pop_year, on="year", how="left")
    m["rate"] = m["abs"] / m["pop"] * 100000

    # 4) длинный формат: «абс. число» + «на 100 тыс.»
    abs_out = m[KEY_COLS + ["abs"]].rename(columns={"abs": "value"})
    abs_out["measure_type"] = "абс. число"
    rate_out = m[KEY_COLS + ["rate"]].rename(columns={"rate": "value"})
    rate_out["measure_type"] = "на 100 тыс."

    out = pd.concat([abs_out, rate_out], ignore_index=True)
    out["territory"] = territory
    return out


def population_rows(pop_rows: pd.DataFrame, territory: str) -> pd.DataFrame:
    """Численность населения строками: morbidity_type='Население', nosology='Все',
    measure_type='абс. число'. Не добавляем колонку — чтобы не ломать схему Tableau."""
    pop_rows = pop_rows.copy()
    pop_rows["origin"] = pop_rows["origin"].replace({"оценка (из абс/rate)": "факт"})
    p = pop_rows.groupby(["year", "origin"], as_index=False)["pop"].sum().rename(columns={"pop": "value"})
    p["value"] = p["value"].round().astype("int64")
    p["morbidity_type"] = "Население"
    p["nosology"] = "Все"
    p["measure_type"] = "абс. число"
    p["territory"] = territory
    return p


def main() -> None:
    reg = pd.read_csv(os.path.join(MARTS, "psychiatry_regions.csv"))
    pop = pd.read_csv(os.path.join(PREPARED, "szz_population_forecast_2030.csv"))

    # только нужные нозологии + короткие имена
    reg = reg[reg["nosology"].isin(NOSOLOGY_MAP)].copy()
    reg["nosology"] = reg["nosology"].map(NOSOLOGY_MAP)
    # тип заболеваемости — из metric_domain (entity_type в СЗЗ откачен)
    reg["morbidity_type"] = reg["metric_domain"].map({
        "Заболеваемость первичная": "Первичная",
        "Заболеваемость общая": "Общая",
    })

    pop_reg = pop[pop["territory_type"] == "region"].copy()

    abs_all = reg[reg["measure_type"] == "абс. число"].copy()

    # --- три территориальных уровня ---
    irk_mask = abs_all["region"] == TARGET_REGION
    sfo_mask = abs_all["district"] == TARGET_DISTRICT
    sfo_regions = abs_all.loc[sfo_mask, "region"].unique()

    levels = [
        build_level(
            abs_all[irk_mask],
            pop_reg[pop_reg["territory"] == TARGET_REGION],
            TARGET_REGION,
        ),
        build_level(
            abs_all[sfo_mask],
            pop_reg[pop_reg["territory"].isin(sfo_regions)],
            "Среднее по СФО",
        ),
        build_level(abs_all, pop_reg, "Среднее по РФ"),
    ]
    # численность населения — строками (не колонкой, чтобы не менять структуру витрины)
    levels.append(population_rows(pop_reg[pop_reg["territory"] == TARGET_REGION], TARGET_REGION))
    levels.append(population_rows(pop_reg[pop_reg["territory"].isin(sfo_regions)], "Среднее по СФО"))
    levels.append(population_rows(pop_reg, "Среднее по РФ"))
    out = pd.concat(levels, ignore_index=True)

    # округление: абсолютные — до целых, интенсивные — до 1 знака
    abs_mask = out["measure_type"] == "абс. число"
    out.loc[abs_mask, "value"] = out.loc[abs_mask, "value"].round().astype("int64")
    out.loc[~abs_mask, "value"] = out.loc[~abs_mask, "value"].round(1)

    # поле value_type (как в indicators): абс. число / отн. ед. — в конец
    out["value_type"] = out["measure_type"].map(
        lambda v: "абс. число" if v == "абс. число" else "отн. ед.")
    cols = ["territory", "year", "morbidity_type", "nosology", "measure_type",
            "value", "origin", "value_type"]
    out = out[cols].sort_values(["territory", "year", "morbidity_type", "nosology", "measure_type", "origin"])

    out.to_csv(OUT, index=False, encoding="utf-8-sig")
    print(f"benchmark_mart.csv: {len(out)} строк -> {OUT}")
    print(out.groupby("territory").size().to_string())
    print("годы:", int(out["year"].min()), "-", int(out["year"].max()),
          "| origin:", sorted(out["origin"].unique()))


if __name__ == "__main__":
    main()
