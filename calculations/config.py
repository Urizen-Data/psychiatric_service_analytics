# -*- coding: utf-8 -*-
"""Константы и пути проекта."""
import os

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data")
RAW = os.path.join(DATA, "raw")
PROCESSED = os.path.join(DATA, "processed")
PREPARED = os.path.join(DATA, "prepared")
MARTS = os.path.join(DATA, "marts")

ETALON = os.path.join(RAW, "etalon", "Показатели психиатрии  —  2014–2024 (all_tables).xlsx")
FORMULAS = os.path.join(RAW, "reference", "formulas.json")
MANUAL = os.path.join(RAW, "reference", "manual_corrections.json")
SZZ_ID_MAP = os.path.join(RAW, "reference", "szz_id_map.json")
FORMS_1036 = os.path.join(PROCESSED, "psychiatry_all_long.csv")
FORM30_DIR = os.path.join(PROCESSED, "form_30_long")

FACT_XLSX = os.path.join(PREPARED, "indicators_fact_2013_2024.xlsx")
POP_SRC = os.path.join(PREPARED, "population_2013_2025.csv")
POP_HIST = os.path.join(PREPARED, "population_history_2013_2024.csv")
POP_FACT25 = os.path.join(PREPARED, "population_2025_fact.csv")
POP_FCST = os.path.join(PREPARED, "population_forecast_2030.csv")
POP_AVG = os.path.join(PREPARED, "population_avg_forecast_2030.csv")
POP_VAL = os.path.join(PREPARED, "population_forecast_validation.csv")

IND_FACT_CSV = os.path.join(PREPARED, "indicators_2013_2024.csv")
IND_REFERENCE = os.path.join(PREPARED, "indicator_reference.csv")
IND_FORECAST = os.path.join(PREPARED, "indicators_forecast_2030.csv")
IND_VAL = os.path.join(PREPARED, "indicators_forecast_validation.csv")
IND_COVERAGE = os.path.join(PREPARED, "indicators_forecast_interval_coverage.csv")
IND_CELLS = os.path.join(PREPARED, "indicators_cell_models.csv")

SZZ_POP = os.path.join(PREPARED, "szz_population_forecast_2030.csv")
RUSSIA_FCST = os.path.join(PREPARED, "psychiatry_russia_forecast_2030.csv")
REGIONS_FCST = os.path.join(PREPARED, "psychiatry_regions_forecast_2030.csv")
SZZ_VAL = os.path.join(PREPARED, "szz_forecast_validation.csv")
SZZ_COMPARE = os.path.join(PREPARED, "szz_forecast_compare.csv")

RUSSIA_MART = os.path.join(MARTS, "psychiatry_russia.csv")
REGIONS_MART = os.path.join(MARTS, "psychiatry_regions.csv")
INDICATORS_MART = os.path.join(MARTS, "indicators.csv")
BENCHMARK_MART = os.path.join(MARTS, "benchmark_mart.csv")
