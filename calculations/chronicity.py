# -*- coding: utf-8 -*-
"""Хронизация (коэффициент хронизации) для витрин России и Иркутской области.

Хронизация = общая заболеваемость / первичная заболеваемость.

- Россия (``psychiatry_russia.csv``): общая (табл. 4.4) / первичная (4.1 + 4.2),
  новые строки ``metric_domain = "Хронизация"``, id = ``id_0.1.4.{1..5}``.
- Иркутская область (``indicators.csv``): общая (id_4.*) / первичная (id_3.*)
  в одном разрезе («яблоки с яблоками»), новый блок ``id_11.x``; устаревший
  ``id_7.7`` удаляется.

Идемпотентно: перед добавлением убираются ранее добавленные строки хронизации.
"""
import os

import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MARTS = os.path.join(BASE, "data", "marts")
RUSSIA = os.path.join(MARTS, "psychiatry_russia.csv")
INDICATORS = os.path.join(MARTS, "indicators.csv")

RUSSIA_SUB = {
    "Все": 1,
    "Шизофрения": 2,
    "Непсихотические расстройства": 3,
    "Психозы и состояния слабоумия": 4,
    "Умственная отсталость": 5,
}

RUSSIA_NAME_SUFFIX = {
    "Все": "всего",
    "Шизофрения": "в том числе шизофрения",
    "Непсихотические расстройства": "психические расстройства непсихотического характера",
    "Психозы и состояния слабоумия": "психозы и состояния слабоумия",
    "Умственная отсталость": "умственная отсталость",
}

IO_NOSO = {
    "Психозы и состояния слабоумия": "психозы и состояния слабоумия",
    "Непсихотические расстройства": "психические расстройства непсихотического характера",
    "Умственная отсталость": "умственная отсталость",
    "Шизофрения": "шизофрения",
}
IO_GENDER = {"Мужчины": "мужское население", "Женщины": "женское население"}
IO_AGE = {"0-14": "0-14 лет", "15-17": "15-17 лет", "18-19": "18-19 лет",
          "20-39": "20-39 лет", "40-59": "40-59 лет", "60 и старше": "60 лет и старше"}
IO_SETTLE = {"Городское": "городское население", "Сельское": "сельское население"}
IO_PERS = {"ДН": "диспансерное наблюдение", "КЛП": "консультативная помощь"}


def _io_name(nosology, gender, age_group, settlement_type, personnel_category):
    """Полное имя показателя хронизации ИО с указанием разреза."""
    parts = []
    if nosology in IO_NOSO:
        parts.append(IO_NOSO[nosology])
    if gender in IO_GENDER:
        parts.append(IO_GENDER[gender])
    if age_group in IO_AGE:
        parts.append(IO_AGE[age_group])
    if settlement_type in IO_SETTLE:
        parts.append(IO_SETTLE[settlement_type])
    if personnel_category in IO_PERS:
        parts.append(IO_PERS[personnel_category])
    razrez = ", ".join(parts) if parts else "всего"
    return f"Коэффициент хронизации (отношение общей заболеваемости к первичной заболеваемости) — {razrez}"


def add_russia_chronicity(df: pd.DataFrame) -> pd.DataFrame:
    """Добавляет строки хронизации (id_0.1.4.x) в psychiatry_russia.csv."""
    # Удаляем и «новую» (metric_domain=Хронизация), и «старую» (пустой id/домен —
    # merge_marts сбрасывает id для строк хронизации) хронизацию — по имени.
    df = df[~df["name"].astype(str).str.startswith("Коэффициент хронизации")].copy()

    hier = df.drop_duplicates("nosology")[["nosology", "hierarchy_level"]]

    pr = df[(df["table"].isin(["4.1", "4.2"])) & (df["measure_type"] == "абс. число")].copy()
    pr["v"] = pd.to_numeric(pr["value"], errors="coerce")
    pr_sum = (pr.groupby(["year", "origin", "nosology"], as_index=False)["v"].sum()
              .rename(columns={"v": "pr"}))

    ob = df[(df["table"] == "4.4") & (df["measure_type"] == "абс. число")].copy()
    ob["v"] = pd.to_numeric(ob["value"], errors="coerce")
    ob_val = ob[["year", "origin", "nosology", "v"]].rename(columns={"v": "ob"})

    m = pr_sum.merge(ob_val, on=["year", "origin", "nosology"], how="inner")
    m = m.merge(hier, on="nosology", how="left")
    m = m[(m["pr"] > 0) & (m["ob"].notna())].copy()
    m["value"] = (m["ob"] / m["pr"]).round(2)

    rows = []
    for _, r in m.iterrows():
        rows.append({
            "year": r["year"],
            "origin": r["origin"],
            "id": f"id_0.1.4.{RUSSIA_SUB[r['nosology']]}",
            "table": "",
            "name": (f"Коэффициент хронизации (отношение общей заболеваемости к первичной "
                     f"заболеваемости) — {RUSSIA_NAME_SUFFIX[r['nosology']]}"),
            "measure_type": "коэффициент",
            "value": f"{r['value']:.2f}",
            "lo": "",
            "hi": "",
            "forecast_model": "" if r["origin"] == "факт" else "производный",
            "metric_domain": "Хронизация",
            "nosology": r["nosology"],
            "hierarchy_level": r["hierarchy_level"],
            "observation_context": "Все",
            "resource_type": "Не применимо",
            "calculation_type": "отн. ед.",
        })

    new = pd.DataFrame(rows, columns=df.columns)
    return pd.concat([df, new], ignore_index=True)[df.columns]


def add_io_chronicity(df: pd.DataFrame) -> pd.DataFrame:
    """Удаляет id_7.7 и добавляет строки хронизации (id_11.x) в indicators.csv."""
    df = df[df["id"] != "id_7.7"].copy()
    df = df[~df["id"].str.startswith("id_11.", na=False)].copy()

    keys = ["year", "origin", "nosology", "gender", "age_group",
            "settlement_type", "personnel_category", "hierarchy_level"]
    prim = df[(df["entity_type"] == "Первичная") & (df["metric_domain"] == "Заболеваемость")
              & (df["value_type"] == "отн. ед.")]
    obs = df[(df["entity_type"] == "Общая") & (df["metric_domain"] == "Заболеваемость")
             & (df["value_type"] == "отн. ед.")]

    m = prim.merge(obs, on=keys, suffixes=("_p", "_o"))
    m["np"] = pd.to_numeric(m["numerator_p"], errors="coerce")
    m["no"] = pd.to_numeric(m["numerator_o"], errors="coerce")
    m = m[(m["np"] > 0) & (m["no"].notna())].copy()
    m["ratio"] = (m["no"] / m["np"]).round(2)

    rows = []
    for _, r in m.iterrows():
        pid = r["id_p"]
        oid = r["id_o"]
        nid = "id_11.0" if pid == "id_2.1" else "id_11." + pid.split(".", 1)[1]
        rows.append({
            "id": nid,
            "name": _io_name(r["nosology"], r["gender"], r["age_group"],
                             r["settlement_type"], r["personnel_category"]),
            "short_name": "КХ",
            "year": r["year"],
            "origin": r["origin"],
            "indicator": f"{r['ratio']:.2f}",
            "numerator": r["numerator_o"],
            "denominator": r["numerator_p"],
            "scale": "1",
            "flag": "",
            "source": "производный",
            "formula": f"Показатель {oid}/показатель {pid}",
            "name_1": "", "source_1": "", "value_1": "",
            "name_2": "", "source_2": "", "value_2": "",
            "row_values": "",
            "is_proportion": "False",
            "den_type": "",
            "pop_group": "",
            "forecast_model": "" if r["origin"] == "факт" else "производный",
            "lo": "",
            "hi": "",
            "value_type": "отн. ед.",
            "entity_type": "Хронизация",
            "metric_domain": "Заболеваемость",
            "nosology": r["nosology"],
            "hierarchy_level": r["hierarchy_level"],
            "gender": r["gender"],
            "age_group": r["age_group"],
            "settlement_type": r["settlement_type"],
            "observation_context": r["observation_context_p"],
            "resource_type": r["resource_type_p"],
            "personnel_category": r["personnel_category"],
            "calculation_type": "Коэффициент",
            "measure_type": "коэффициент",
        })

    new = pd.DataFrame(rows, columns=df.columns)
    out = pd.concat([df, new], ignore_index=True)

    # коэффициент масштабно-инвариантен: значение кладём и в числитель (для параметра абс/отн)
    mask = out["id"].str.startswith("id_11.", na=False)
    out.loc[mask, "numerator"] = out.loc[mask, "indicator"]
    out.loc[mask, "denominator"] = "1.0"

    return out[df.columns]


def main() -> None:
    """Применяет хронизацию к России и Иркутской области."""
    ru = pd.read_csv(RUSSIA, dtype=str, keep_default_na=False)
    ru = add_russia_chronicity(ru)
    ru.to_csv(RUSSIA, index=False, encoding="utf-8-sig")
    print("Россия: строк хронизации =", int((ru["metric_domain"] == "Хронизация").sum()))

    ind = pd.read_csv(INDICATORS, dtype=str, keep_default_na=False)
    ind = add_io_chronicity(ind)
    ind.to_csv(INDICATORS, index=False, encoding="utf-8-sig")
    print("ИО: строк хронизации =", int(ind["id"].str.startswith("id_11.", na=False).sum()))


if __name__ == "__main__":
    main()

