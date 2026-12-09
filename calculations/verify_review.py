# -*- coding: utf-8 -*-
"""Автоматические проверки (ревью-замечания → проверки готовности).

Каждая проверка ловит конкретное замечание ревьюера (см. ПЛАН ДЕЙСТВИЙ, раздел 6).
Запуск из calculations/:
    python verify_review.py
Выход: 0 = все проверки пройдены, 1 = есть провалы.
"""
import os
import re
import sys

import numpy as np
import pandas as pd

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        try:
            _s.reconfigure(encoding="utf-8")
        except Exception:
            pass

BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(BASE)
PREPARED = os.path.join(ROOT, "data", "prepared")
MARTS = os.path.join(ROOT, "data", "marts")

FAILED = []


def check(name, ok, detail=""):
    print(f"[{'OK' if ok else 'FAIL'}] {name}" + (f"  — {detail}" if detail else ""))
    if not ok:
        FAILED.append(name)


def read_prepared(name):
    return pd.read_csv(os.path.join(PREPARED, name), encoding="utf-8-sig")


def read_mart(name):
    return pd.read_csv(os.path.join(MARTS, name), encoding="utf-8-sig")


def src_of(module):
    with open(os.path.join(BASE, module), encoding="utf-8") as f:
        return f.read()


# ============ 1. расчёт и расшифровка читают одну ячейку (п.1) ============
def check_single_resolver():
    bat = src_of("build_all_tables.py")
    acd = src_of("add_component_details.py")
    static_ok = ("from cells import make_cell_resolver" in bat
                 and "from cells import make_cell_resolver" in acd)
    func_ok, n_bad = True, 0
    try:
        ind = read_mart("indicators.csv")
        kadr = ind[ind["id"].astype(str).str.startswith("id_10.", na=False)]
        n_bad = int(kadr["name_1"].astype(str).str.contains("профпатолог", na=False, case=False).sum())
        func_ok = n_bad == 0
    except Exception:
        func_ok = False
    check("расчёт и расшифровка читают одну ячейку (п.1)",
          static_ok and func_ok,
          f"единый resolver: {static_ok}; профпатологи в name_1: {n_bad}")


# ============ 2. итог = сумме полного разреза (п.3) ============
RECONCILE_SETS = [
    ("id_2.1", ["id_3.1", "id_3.2"]),
    ("id_2.1", [f"id_3.{i}" for i in range(4, 10)]),
    ("id_2.1", ["id_3.11", "id_3.12"]),
    ("id_2.1", ["id_3.13", "id_3.14", "id_3.15"]),
    ("id_2.2", ["id_4.1", "id_4.2"]),
    ("id_2.2", [f"id_4.{i}" for i in range(4, 10)]),
    ("id_2.2", ["id_4.11", "id_4.12"]),
    ("id_2.2", ["id_4.13", "id_4.14", "id_4.15"]),
]


def check_reconciliation():
    try:
        fc = read_prepared("indicators_forecast_2030.csv")
        fc["num"] = pd.to_numeric(fc["numerator"], errors="coerce")
    except Exception as e:
        check("итог = сумме полного разреза (п.3)", False, f"ошибка чтения: {e}")
        return
    bad = 0
    for total_id, parts in RECONCILE_SETS:
        for y in sorted(fc["year"].unique()):
            t = fc[(fc["id"] == total_id) & (fc["year"] == y)]["num"]
            p = fc[(fc["id"].isin(parts)) & (fc["year"] == y)]["num"]
            if t.empty or p.empty or t.isna().any() or p.isna().any():
                continue
            if not np.isclose(float(t.iloc[0]), float(p.sum()), rtol=1e-3, atol=1.0):
                bad += 1
    check("итог = сумме полного разреза (п.3)", bad == 0, f"расхождений: {bad}")


# ============ 3. производный показатель из окончательных входов (п.2) ============
def check_derived():
    try:
        ind = read_mart("indicators.csv")
        ind["num"] = pd.to_numeric(ind["numerator"], errors="coerce")
        ind["den"] = pd.to_numeric(ind["denominator"], errors="coerce")
        ind["val"] = pd.to_numeric(ind["indicator"], errors="coerce")
    except Exception as e:
        check("производный показатель из окончательных входов (п.2)", False, f"ошибка чтения: {e}")
        return
    d77 = ind[ind["id"] == "id_7.7"]
    d73 = ind[ind["id"] == "id_7.3"]
    bad = 0
    for y in sorted(d77["year"].unique()):
        r7 = d77[d77["year"] == y]
        r3 = d73[d73["year"] == y]
        if r7.empty or r3.empty:
            continue
        exp_num = r3["den"].iloc[0]  # контингент (запас)
        exp_den = r3["num"].iloc[0]  # снятые (выбытие)
        if not (np.isclose(r7["num"].iloc[0], exp_num, rtol=1e-3)
                and np.isclose(r7["den"].iloc[0], exp_den, rtol=1e-3)):
            bad += 1
        if pd.notna(r7["den"].iloc[0]) and r7["den"].iloc[0] != 0 \
                and not np.isclose(r7["val"].iloc[0], r7["num"].iloc[0] / r7["den"].iloc[0], rtol=1e-3):
            bad += 1
    check("производный показатель из окончательных входов (п.2)", bad == 0, f"расхождений: {bad}")


# ============ 4. точка и интервал в одних единицах (п.4) ============
def check_interval_units():
    try:
        ind = read_mart("indicators.csv")
        vt = set(ind["value_type"].astype(str).unique())
        ok_vt = vt == {"отн. ед."}
        ind["lo_v"] = pd.to_numeric(ind["lo"], errors="coerce")
        ind["hi_v"] = pd.to_numeric(ind["hi"], errors="coerce")
        f = ind[ind["lo_v"].notna() & ind["hi_v"].notna()]
        bad = int((f["lo_v"] > f["hi_v"]).sum())
    except Exception as e:
        check("точка и интервал в одних единицах (п.4)", False, f"ошибка чтения: {e}")
        return
    check("точка и интервал в одних единицах (п.4)", ok_vt and bad == 0,
          f"value_type={sorted(vt)}; интервалов lo>hi: {bad}")


# ============ 5. расчёт воспроизводится из компонентов (п.6) ============
def check_reproducible():
    try:
        fact = read_prepared("indicators_2013_2024.csv")
        fact["num"] = pd.to_numeric(fact["numerator"], errors="coerce")
        fact["den"] = pd.to_numeric(fact["denominator"], errors="coerce")
        fact["sc"] = pd.to_numeric(fact["scale"], errors="coerce")
        fact["val"] = pd.to_numeric(fact["indicator"], errors="coerce")
    except Exception as e:
        check("расчёт воспроизводится из компонентов (п.6)", False, f"ошибка чтения: {e}")
        return
    f = fact[fact["num"].notna() & fact["den"].notna() & (fact["den"] != 0)
             & fact["sc"].notna() & fact["val"].notna()]
    ok = np.isclose(f["val"], f["num"] / f["den"] * f["sc"], rtol=1e-3, atol=1e-3)
    bad = int((~ok).sum())
    check("расчёт воспроизводится из компонентов (п.6)", bad == 0, f"не сходятся: {bad}")


# ============ 6. исправление факта обновляет прогноз (п.11) ============
def check_fact_reruns_forecast():
    src = src_of("main.py")
    m = re.search(r"STAGES = \[(.*?)\]", src, re.S)
    forecast_idx = None
    if m:
        lines = [ln for ln in m.group(1).splitlines() if ln.strip().startswith('("')]
        for i, ln in enumerate(lines):
            if '"forecast"' in ln:
                forecast_idx = i
                break
    ok = forecast_idx is not None
    detail = f"этап forecast: {forecast_idx}"
    if forecast_idx is not None:
        for label in ("fact", "row_values"):
            mm = re.search(rf'"{label}":\s*\[[^\]]*\]', src)
            if mm and str(forecast_idx) not in mm.group(0):
                ok = False
                detail += f"; {label} не включает forecast"
    check("исправление факта обновляет прогноз (п.11)", ok, detail)


# ============ 7. чистая и повторная сборка одинаковы (п.11) ============
def check_deterministic_denominators():
    src = src_of("build_all_tables.py")
    ok = "if os.path.exists(FC_MODEL)" not in src and "pd.read_csv(FC_MODEL)" in src
    check("чистая и повторная сборка одинаковы (п.11)", ok,
          "знаменатели 2024 читаются безусловно" if ok else "найден условный if os.path.exists(FC_MODEL)")


# ============ 8. проверка прогноза повторяет финальные преобразования (п.8) ============
def check_backtest_full_chain():
    src = src_of("forecast.py")
    ok = "def apply_chain" in src and "apply_chain(pd.DataFrame(base_rows)" in src
    check("проверка прогноза повторяет финальные преобразования (п.8)", ok,
          "backtest применяет apply_chain (баланс+согласование+доли)" if ok else "apply_chain не используется в backtest")


def main():
    print("=== verify_review — автоматические проверки ===\n")
    check_single_resolver()
    check_reconciliation()
    check_derived()
    check_interval_units()
    check_reproducible()
    check_fact_reruns_forecast()
    check_deterministic_denominators()
    check_backtest_full_chain()
    print()
    if FAILED:
        print(f"ПРОВАЛЕНО проверок: {len(FAILED)}")
        for f in FAILED:
            print("  -", f)
        sys.exit(1)
    print("Все проверки пройдены.")


if __name__ == "__main__":
    main()

