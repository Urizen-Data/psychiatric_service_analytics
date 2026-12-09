# -*- coding: utf-8 -*-
"""Единая точка входа расчётного пайплайна.

Запуск (из calculations/):
    python main.py [режим]

Режимы:
    view       ПРОСМОТР опубликованных витрин (без пересчёта) — работает из коробки.
    full       полная пересборка из источников (проверяет наличие входов перед стартом).
    fact       пересчёт факта + прогноз + витрины (изменение факта тянет прогноз).
    forecast   пересчёт прогноза + витрины + доля ПЗ (без факта).
    marts      сборка витрин + доля ПЗ (из готовых факт+прогноз).
    semantic   семантическая разметка + бенчмарк + доля ПЗ.
    row_values пересчёт из row_values + прогноз + витрины + доля ПЗ.
    list       показать этапы без запуска.
"""
import os
import subprocess
import sys

# Windows-консоль (cp1251) не умеет кодировать «→» из UTF-8-описаний этапов —
# переключаем stdout/stderr на UTF-8 (дочерние этапы работают через PYTHONIOENCODING).
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8")
        except Exception:
            pass

BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(BASE)

STAGES = [
    ("population", "прогноз населения (знаменатели) — ДО факта, для знаменателей 2024"),
    ("build_all_tables", "факт-таблица 153 показателей 2013–2024"),
    ("analyze_time_series", "заполнение пропусков (NaN) значениями эталона"),
    ("add_component_details", "source/formula/компоненты + ручные правки → fact CSV"),
    ("forecast", "прогноз: население + показатели ИО + СЗЗ (РФ/регионы)"),
    ("merge_marts", "слияние факт+прогноз → витрины data/marts"),
    ("semantic", "семантическая разметка (12 атрибутов) + округление"),
    ("benchmark", "бенчмарк ИО vs СФО vs РФ → benchmark_mart.csv"),
    ("chronicity", "доля впервые выявленных (первичная/общая) → витрины России и ИО"),
]

# Вспомогательный шаг (не входит в основной порядок): пересчёт из row_values.
RECALC = ("recalc_from_row_values", "пересчёт indicator из row_values (ручные сырые значения)")

# Обязательные входы ПОЛНОЙ пересборки (проверяются до старта full/fact/row_values).
REQUIRED_INPUTS = [
    "data/prepared/population_2013_2025.csv",
    "data/raw/etalon/Показатели психиатрии  —  2014–2024 (all_tables).xlsx",
    "data/raw/reference/formulas.json",
    "data/raw/reference/manual_corrections.json",
    "data/raw/reference/szz_id_map.json",
    "data/processed/psychiatry_all_long.csv",
    "data/raw/population/Среднегодовая численность Иркутской обл 2014-2024.xlsx",
]

# режим -> список шагов (индексы стадий; "recalc" — вспомогательный шаг).
# «факт» и «row_values» теперь включают forecast: изменение факта должно тянуть
# зависимый прогноз (ревью п.11), а не оставлять прогноз от старых данных.
MODES = {
    "full": list(range(len(STAGES))),
    "fact": [1, 2, 3, 4, 5, 6, 7, 8],
    "forecast": [4, 5, 6, 7, 8],
    "marts": [5, 6, 7, 8],
    "semantic": [6, 7, 8],
    "row_values": ["recalc", 3, 4, 5, 6, 7, 8],
}


def view_marts() -> None:
    """Просмотр опубликованных витрин без пересчёта (работает из свежего клона)."""
    import pandas as pd
    marts = os.path.join(ROOT, "data", "marts")
    files = ["indicators.csv", "psychiatry_regions.csv", "psychiatry_russia.csv", "benchmark_mart.csv"]
    missing = [f for f in files if not os.path.exists(os.path.join(marts, f))]
    if missing:
        print("ОТСУТСТВУЮТ витрины:", ", ".join(missing))
        print("Запустите `python main.py full` для полной пересборки.")
        sys.exit(1)
    print("=== ВИТРИНЫ (data/marts) — просмотр без пересчёта ===")
    for f in files:
        df = pd.read_csv(os.path.join(marts, f))
        line = f"  {f}: {len(df)} строк"
        if "year" in df.columns:
            line += f", годы {int(df['year'].min())}–{int(df['year'].max())}"
        if "origin" in df.columns:
            nf = int((df["origin"] == "факт").sum())
            np_ = int((df["origin"] == "прогноз").sum())
            line += f" ({nf} факт + {np_} прогноз)"
        print(line)


def check_inputs() -> None:
    """Проверка наличия обязательных входов полной пересборки (ревью п.10)."""
    missing = [f for f in REQUIRED_INPUTS if not os.path.exists(os.path.join(ROOT, f))]
    if missing:
        print("ОШИБКА: отсутствуют обязательные входы полной пересборки:")
        for f in missing:
            print("  -", f)
        print("Слои данных должны быть в репозитории (см. .gitignore, MANIFEST.md).")
        sys.exit(1)


def run_mode(mode: str) -> None:
    steps = MODES[mode]
    print(f"=== РЕЖИМ «{mode}»: {len(steps)} этапов ===")
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    for s in steps:
        if s == "recalc":
            name, desc = RECALC
        else:
            name, desc = STAGES[s]
        print(f"\n* {name}.py — {desc}")
        # «population» — это `forecast.py population` (отдельный режим внутри forecast.py)
        if name == "population":
            cmd = [sys.executable, os.path.join(BASE, "forecast.py"), "population"]
        else:
            cmd = [sys.executable, os.path.join(BASE, name + ".py")]
        r = subprocess.run(cmd, cwd=BASE, env=env)
        if r.returncode != 0:
            print(f"\nОШИБКА в {name}.py (exit={r.returncode}). Пайплайн остановлен.")
            sys.exit(r.returncode)
    print("\nГОТОВО: витрины в data/marts обновлены.")


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "view"
    if mode == "list":
        for i, (name, desc) in enumerate(STAGES, 1):
            print(f"{i}. {name}.py — {desc}")
        print(f"  (вспомогательный) {RECALC[0]}.py — {RECALC[1]}")
        return
    if mode == "view":
        view_marts()
        return
    if mode not in MODES:
        print(f"Неизвестный режим «{mode}». Доступно: view, {', '.join(MODES)}")
        sys.exit(2)
    # полная пересборка (и режимы, читающие сырые входы) — проверить наличие входов
    if mode in ("full", "fact", "row_values"):
        check_inputs()
    run_mode(mode)


if __name__ == "__main__":
    main()
