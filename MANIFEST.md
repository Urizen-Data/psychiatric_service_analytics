# Манифест конвейера

Краткий справочник по слоям данных, владельцам витрин и порядку запуска.
Подробности — в `README.md`.

## Слои данных

| Слой | Путь | Что хранит |
|---|---|---|
| raw | `data/raw/` | неизменяемые источники (формы 10/36/30, сборники СЗЗ, население, эталон, справочники) |
| processed | `data/processed/` | выход парсеров в длинном формате (`psychiatry_all_long.csv`, `form_30_long/*.xlsx`) |
| prepared | `data/prepared/` | промежуточные и служебные CSV/XLSX конвейера (факт-таблица, прогнозы, справочники, валидация) |
| marts | `data/marts/` | **только 4 витрины**, которые читает Tableau |

## Витрины и их владельцы

| Витрина (`data/marts/`) | Скрипт-владелец | Входы |
|---|---|---|
| `indicators.csv` | `merge_marts.py` + `semantic.py` + `chronicity.py` | `prepared/indicators_2013_2024.csv` + `prepared/indicators_forecast_2030.csv` |
| `psychiatry_regions.csv` | `merge_marts.py` + `semantic.py` | факт `marts/psychiatry_regions.csv` (парсер) + `prepared/psychiatry_regions_forecast_2030.csv` |
| `psychiatry_russia.csv` | `merge_marts.py` + `semantic.py` + `chronicity.py` | факт `marts/psychiatry_russia.csv` (парсер) + `prepared/psychiatry_russia_forecast_2030.csv` |
| `benchmark_mart.csv` | `benchmark.py` | `marts/psychiatry_regions.csv` + `prepared/szz_population_forecast_2030.csv` |

## Порядок запуска

```bash
pip install -r requirements.txt

# 0. Просмотр опубликованных витрин (без пересчёта) — работает из свежего клона
cd calculations
python main.py view

# 1. Парсеры — только при изменении исходных документов (результат уже выгружен в processed/)
cd ../parsers/parser_10_36
python parser.py ../../data/raw/forms_10_36 -o ../../data/processed/reparsed_long.csv
cd ../parser_szz
python parser.py

# 2. Расчётный конвейер (9 стадий, порядок обязателен)
cd ../../calculations
python main.py full      # полная пересборка (проверяет наличие входов перед стартом)
python main.py list      # показать стадии
```

Все слои данных (`data/raw`, `data/processed`, `data/prepared`) трекаются в git
(≈180 МБ, отдельных файлов >100 МБ нет), поэтому `full` запускается из свежего клона
без падения на отсутствии файлов. Приватными остаются только `/ТЗ/` и `/_archive/`.

## Стадии `full` (порядок обязателен)

0. `forecast.py population` — прогноз населения (знаменатели) — ДО факта, для знаменателей 2024
1. `build_all_tables.py` — факт-таблица 153 показателей 2013–2024
2. `analyze_time_series.py` — заполнение пропусков из эталона
3. `add_component_details.py` — source/formula/компоненты + ручные правки → fact CSV
4. `forecast.py` — прогноз: население + 153 показателя ИО + СЗЗ (РФ/регионы)
5. `merge_marts.py` — слияние факт+прогноз → витрины
6. `semantic.py` — семантическая разметка (12 атрибутов) + округление
7. `benchmark.py` — бенчмарк ИО vs СФО vs РФ → `benchmark_mart.csv`
8. `chronicity.py` — доля впервые выявленных (первичная/общая) → витрины России и ИО

Режимы: `view` / `full` / `fact` / `forecast` / `marts` / `semantic` / `row_values` / `list`.

## Ключевые зависимости между стадиями

- Этап 0 (`forecast.py population`) строит `population_forecast_2030.csv` (возрастная структура 2025) ДО расчёта факта.
- `build_all_tables.py` (1) БЕЗУСЛОВНО читает `population_forecast_2030.csv` для возрастных знаменателей 2024 — результат детерминирован (ревью п.11).
- `forecast.py` (4) внутри выполняет три этапа по порядку: `forecast_population()` → `forecast_indicators()` → `forecast_szz()`.
- `forecast_indicators()` читает `population_avg_forecast_2030.csv` от `forecast_population()`.
- `forecast_szz()` читает факт `psychiatry_regions.csv`/`psychiatry_russia.csv` (выход парсера) из `marts/`.
- `merge_marts.py` (5) читает факт+прогноз; `semantic.py` (6) размечает 3 витрины; `benchmark.py` (7) читает размеченный `psychiatry_regions.csv` и `szz_population_forecast_2030.csv`; `chronicity.py` (8) добавляет производные «доля ПЗ»/«длительность ДН».

## Идемпотентность

Конвейер детерминированный (без случайности). Знаменатели факта 2024 не зависят
от наличия/отсутствия старых промежуточных файлов: прогноз населения строится
этапом 0 ДО расчёта факта, и `build_all_tables.py` читает его безусловно (ревью п.11).
Режимы `fact`/`row_values`, меняющие факт, пересчитывают и прогноз, поэтому не
оставляют витрины со смешанной версией данных.

## Примечание

В `data/marts/` лежат только 4 витрины; все промежуточные и прогнозные файлы —
в `data/prepared/`. Резервные копии витрин (`baseline/`, `output_new/`,
`data/marts/_backup_*`) удалены при наведении порядка в репозитории.

Регламент сопровождения (добавление года, правки, контроль) — в `README.md`, раздел «Запуск и воспроизведение».
