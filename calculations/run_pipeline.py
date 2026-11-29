# -*- coding: utf-8 -*-
"""Единая точка входа расчётного пайплайна с режимами.

Позволяет после правки на любом этапе (формулы, ручные коррекции, алгоритм
прогноза, семантическая разметка/округление) довести изменения до витрин,
пересчитав только зависимую часть пайплайна.

Запуск (из calculations/):
    python run_pipeline.py [режим]

Режимы:
    full       весь пайплайн (по умолчанию)
    fact       пересчёт факта (стадии 1–3) + витрины (7–9)
    forecast   пересчёт прогноза (стадии 4–6) + витрины (7–9)
    marts      только сборка витрин из готовых факт+прогноз (7–9)
    semantic   семантическая разметка и округление + бенчмарк (8–9)
    row_values пересчёт из row_values + факт-CSV + витрины (recalc + 3 + 7–9)
    list       показать стадии без запуска
"""
import os
import subprocess
import sys

# Windows-консоль (cp1251) не умеет кодировать «→» из UTF-8-описаний стадий —
# переключаем stdout/stderr на UTF-8 (дочерние стадии уже работают через PYTHONIOENCODING).
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8")
        except Exception:
            pass

BASE = os.path.dirname(os.path.abspath(__file__))

STAGES = [
    ("build_all_tables", "факт-таблица 153 показателей 2013–2024"),
    ("analyze_time_series", "заполнение пропусков (NaN) значениями эталона"),
    ("add_component_details", "source/formula/компоненты + ручные правки → fact CSV"),
    ("forecast_population", "прогноз населения (знаменатели)"),
    ("forecast_indicators", "прогноз 153 показателей → forecast CSV"),
    ("forecast_szz", "прогноз СЗЗ (РФ/регионы) → forecast CSV"),
    ("merge_marts", "слияние факт+прогноз → витрины data/marts"),
    ("semantic", "семантическая разметка (12 атрибутов) + округление"),
    ("benchmark", "бенчмарк ИО vs СФО vs РФ → benchmark_mart.csv"),
]

# Вспомогательный шаг (не входит в основной порядок 1–8): пересчёт из row_values.
RECALC = ("recalc_from_row_values", "пересчёт indicator из row_values (ручные сырые значения)")

# режим -> список шагов (индексы стадий; "recalc" — вспомогательный шаг)
MODES = {
    "full": list(range(9)),
    "fact": [0, 1, 2, 6, 7, 8],
    "forecast": [3, 4, 5, 6, 7, 8],
    "marts": [6, 7, 8],
    "semantic": [7, 8],
    "row_values": ["recalc", 2, 6, 7, 8],
}


def run_mode(mode: str) -> None:
    steps = MODES[mode]
    print(f"=== РЕЖИМ «{mode}»: {len(steps)} шагов ===")
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    for s in steps:
        if s == "recalc":
            name, desc = RECALC
        else:
            name, desc = STAGES[s]
        print(f"\n* {name}.py — {desc}")
        r = subprocess.run([sys.executable, os.path.join(BASE, name + ".py")],
                           cwd=BASE, env=env)
        if r.returncode != 0:
            print(f"\nОШИБКА в {name}.py (exit={r.returncode}). Пайплайн остановлен.")
            sys.exit(r.returncode)
    print("\nГОТОВО: витрины в data/marts обновлены.")


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "full"
    if mode == "list":
        for i, (name, desc) in enumerate(STAGES, 1):
            print(f"{i}. {name}.py — {desc}")
        print(f"  (вспомогательный) {RECALC[0]}.py — {RECALC[1]}")
        return
    if mode not in MODES:
        print(f"Неизвестный режим «{mode}». Доступно: {', '.join(MODES)}")
        sys.exit(2)
    run_mode(mode)


if __name__ == "__main__":
    main()
