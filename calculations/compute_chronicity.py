# -*- coding: utf-8 -*-
"""Добавляет «показатель хронизации» (= общая / первичная) в psychiatry_russia.csv.

Не меняет колонки витрины — только добавляет строки (metric_domain = «Хронизация»).
Идемпотентно: сперва убирает ранее добавленные строки хронизации.
"""
import os
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MARTS = os.path.join(BASE, "data", "marts")
F = os.path.join(MARTS, "psychiatry_russia.csv")

SUB = {
    "Все": 1,
    "Шизофрения": 2,
    "Непсихотические расстройства": 3,
    "Психозы и состояния слабоумия": 4,
    "Умственная отсталость": 5,
}

# Разрез в поле name (как в остальных показателях СЗЗ)
NAME_SUFFIX = {
    "Все": "всего",
    "Шизофрения": "в том числе шизофрения",
    "Непсихотические расстройства": "психические расстройства непсихотического характера",
    "Психозы и состояния слабоумия": "психозы и состояния слабоумия",
    "Умственная отсталость": "умственная отсталость",
}

def main():
    df = pd.read_csv(F, dtype=str, keep_default_na=False)

    df = df[df["metric_domain"] != "Хронизация"].copy()

    hier = df.drop_duplicates("nosology")[["nosology", "hierarchy_level"]]

    pr = df[(df["table"].isin(["4.1", "4.2"])) & (df["measure_type"] == "абс. число")].copy()
    pr["v"] = pd.to_numeric(pr["value"], errors="coerce")
    pr_sum = pr.groupby(["year", "origin", "nosology"], as_index=False)["v"].sum().rename(columns={"v": "pr"})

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
            "id": f"id_0.1.4.{SUB[r['nosology']]}",
            "table": "",
            "name": f"Коэффициент хронизации (отношение общей заболеваемости к первичной заболеваемости) — {NAME_SUFFIX[r['nosology']]}",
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
    out = pd.concat([df, new], ignore_index=True)
    out = out[df.columns]
    out.to_csv(F, index=False, encoding="utf-8-sig")

    print("строк хронизации:", len(new))
    print("итого строк:", len(out))
    print()
    print("--- проверка (год 2020, факт) ---")
    for nos in ["Все", "Шизофрения", "Непсихотические расстройства", "Психозы и состояния слабоумия", "Умственная отсталость"]:
        s = new[(new["year"] == "2020") & (new["nosology"] == nos)]
        if len(s):
            print("  ", nos, "->", s.iloc[0]["value"])

if __name__ == "__main__":
    main()
