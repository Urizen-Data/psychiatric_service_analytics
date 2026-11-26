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

## Витрины и их владельцы (1 витрина = 1 скрипт)

| Витрина (`data/marts/`) | Скрипт-владелец | Входы |
|---|---|---|
| `indicators.csv` | `merge_marts.py` (+ `semantic.py`) | `prepared/indicators_2013_2024.csv` + `prepared/indicators_forecast_2030.csv` |
| `psychiatry_regions.csv` | `merge_marts.py` (+ `semantic.py`) | факт `marts/psychiatry_regions.csv` (парсер) + `prepared/psychiatry_regions_forecast_2030.csv` |
| `psychiatry_russia.csv` | `merge_marts.py` (+ `semantic.py`) | факт `marts/psychiatry_russia.csv` (парсер) + `prepared/psychiatry_russia_forecast_2030.csv` |
| `benchmark_mart.csv` | `benchmark.py` | `marts/psychiatry_regions.csv` + `prepared/szz_population_forecast_2030.csv` |

## Порядок запуска

```bash
pip install -r requirements.txt

# 1. Парсеры — только при изменении исходных документов (результат уже выгружен в processed/)
cd parsers/parser_10_36
python parser.py ../../data/raw/forms_10_36 -o ../../data/processed/reparsed_long.csv
cd ../parser_szz
python parser.py

# 2. Расчётный конвейер (9 стадий, порядок обязателен)
cd ../../calculations
python run_pipeline.py full      # весь пайплайн (по умолчанию)
python run_pipeline.py list      # показать стадии
```

## Стадии `full` (порядок обязателен)

1. `build_all_tables.py` — факт-таблица 153 показателей 2013–2024
2. `analyze_time_series.py` — заполнение пропусков из эталона
3. `add_component_details.py` — source/formula/компоненты + ручные правки → fact CSV
4. `forecast_population.py` — прогноз населения (знаменатели)
5. `forecast_indicators.py` — прогноз 153 показателей → forecast CSV
6. `forecast_szz.py` — прогноз СЗЗ (РФ/регионы) → forecast CSV
7. `merge_marts.py` — слияние факт+прогноз → витрины
8. `semantic.py` — семантическая разметка (12 атрибутов) + округление
9. `benchmark.py` — бенчмарк ИО vs СФО vs РФ → `benchmark_mart.csv`

Режимы: `full` / `fact` / `forecast` / `marts` / `semantic` / `row_values` / `list`.

## Ключевые зависимости между стадиями

- `forecast_indicators.py` (5) читает `population_avg_forecast_2030.csv` от `forecast_population.py` (4).
- `build_all_tables.py` (1) опционально читает `population_forecast_2030.csv` (возрастная структура 2024) — на чистом дереве файла нет, структура берётся из вкладки «Среднегодовая»; после первого `full` файл появляется в `prepared/`.
- `forecast_szz.py` (6) читает факт `psychiatry_regions.csv`/`psychiatry_russia.csv` (выход парсера) из `marts/`.
- `merge_marts.py` (7) читает факт+прогноз; `semantic.py` (8) размечает 3 витрины; `benchmark.py` (9) читает размеченный `psychiatry_regions.csv` и `szz_population_forecast_2030.csv`.

## Идемпотентность

Конвейер детерминированный: повторный `full` даёт байт-в-байт те же 4 витрины
(проверено SHA-256, хэши идентичны). В `data/marts/` не создаётся промежуточных
файлов — все они пишутся в `data/prepared/`.

## Архив

Неиспользуемое перемещено в `_archive/2026-11-25/` (см. `_archive/2026-11-25/README.md`)
— ничего не удалено.
