# -*- coding: utf-8 -*-
"""Единая точка входа расчётного пайплайна.

Запуск (из calculations/):
    python main.py [режим]

Режимы:
    full       весь пайплайн (факт → прогноз → витрины → хронизация)
    fact       пересчёт факта + витрины + хронизация (без прогноза)
    forecast   пересчёт прогноза + витрины + хронизация (без факта)
    marts      сборка витрин + хронизация (из готовых факт+прогноз)
    semantic   семантическая разметка + бенчмарк + хронизация
    row_values пересчёт из row_values + факт-CSV + витрины + хронизация
    list       показать этапы без запуска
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

STAGES = [
    ("build_all_tables", "факт-таблица 153 показателей 2013–2024"),
    ("analyze_time_series", "заполнение пропусков (NaN) значениями эталона"),
    ("add_component_details", "source/formula/компоненты + ручные правки → fact CSV"),
    ("forecast", "прогноз: население + показатели ИО + СЗЗ (РФ/регионы)"),
    ("merge_marts", "слияние факт+прогноз → витрины data/marts"),
    ("semantic", "семантическая разметка (12 атрибутов) + округление"),
    ("benchmark", "бенчмарк ИО vs СФО vs РФ → benchmark_mart.csv"),
    ("chronicity", "хронизация (общая/первичная) → витрины России и ИО"),
]

# Вспомогательный шаг (не входит в основной порядок 1–8): пересчёт из row_values.
RECALC = ("recalc_from_row_values", "пересчёт indicator из row_values (ручные сырые значения)")

# режим -> список шагов (индексы стадий; "recalc" — вспомогательный шаг)
MODES = {
    "full": list(range(8)),
    "fact": [0, 1, 2, 4, 5, 6, 7],
    "forecast": [3, 4, 5, 6, 7],
    "marts": [4, 5, 6, 7],
    "semantic": [5, 6, 7],
    "row_values": ["recalc", 2, 4, 5, 6, 7],
}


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
