# -*- coding: utf-8 -*-
"""
Объединение факта и прогноза в единые витрины (колонка origin = факт/прогноз).

Запускается после прогнозных скриптов и до семантической разметки:
  indicators_2013_2024.csv + indicators_forecast_2030.csv        -> indicators.csv
  psychiatry_regions.csv + psychiatry_regions_forecast_2030.csv  -> psychiatry_regions.csv
  psychiatry_russia.csv  + psychiatry_russia_forecast_2030.csv   -> psychiatry_russia.csv

Правила:
  - колонка `origin` = «факт» / «прогноз» (флаг, по нему фильтруется дашборд);
  - `val_prev` дропается (производная колонка);
  - семантические колонки (если уже были) дропаются — разметка накладывается
    заново скриптом semantic.py;
  - факт читается с фильтром year <= fact_end, поэтому повторный запуск
    идемпотентен даже если факт-файл уже был объединён с прогнозом.
"""
import os
import json
import sys
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MARTS = os.path.join(BASE, "data", "marts")
PREPARED = os.path.join(BASE, "data", "prepared")
SZZ_ID_MAP = os.path.join(BASE, "data", "raw", "reference", "szz_id_map.json")

# Семантические атрибуты (дропаем — разметка будет заново в semantic.py)
ATTRS = ["entity_type", "metric_domain", "nosology", "hierarchy_level", "gender", "age_group",
         "settlement_type", "observation_context", "resource_type",
         "personnel_category", "calculation_type", "measurement_unit", "value_type"]


def add_szz_id(df):
    """Добавляет колонку id по справочнику СЗЗ (id_0.{территория}.{показатель}.{подпоказатель})."""
    with open(SZZ_ID_MAP, encoding="utf-8") as f:
        m = json.load(f)
    t2b = m["таблица_к_блоку"]
    m2n = m["мера_к_подпоказателю"]

    def derive(table, name):
        b = t2b.get(str(table).strip())
        n = m2n.get(str(name).split(" — ")[-1].strip())
        if b is None or n is None:
            return None
        return f"id_0.{b['территория']}.{b['показатель']}.{n}"

    df = df.copy()
    # переименование меры «из них с шизофренией» → «в том числе шизофрения»
    df["name"] = df["name"].astype(str).str.replace(
        "из них с шизофренией", "в том числе шизофрения", regex=False)
    df["id"] = [derive(t, n) for t, n in zip(df["table"], df["name"])]
    cols = list(df.columns)
    cols.remove("id")
    cols.insert(cols.index("origin") + 1, "id")
    return df[cols]


# Английские названия субъектов РФ для встроенного геокодера Tableau (роль State/Province)
EN_REGION = {
    "Алтайский край": "Altay",
    "Амурская область": "Amur",
    "Архангельская область": "Arkhangel'sk",
    "Астраханская область": "Astrakhan'",
    "Белгородская область": "Belgorod",
    "Брянская область": "Bryansk",
    "Владимирская область": "Vladimir",
    "Волгоградская область": "Volgograd",
    "Вологодская область": "Vologda",
    "Воронежская область": "Voronezh",
    "Еврейская автономная область": "Yevrey",
    "Забайкальский край": "Zabaykal'ye",
    "Ивановская область": "Ivanovo",
    "Иркутская область": "Irkutsk",
    "Калининградская область": "Kaliningrad",
    "Калужская область": "Kaluga",
    "Камчатский край": "Kamchatka",
    "Кемеровская область": "Kemerovo",
    "Кировская область": "Kirov",
    "Костромская область": "Kostroma",
    "Краснодарский край": "Krasnodar",
    "Красноярский край": "Krasnoyarsk",
    "Курганская область": "Kurgan",
    "Курская область": "Kursk",
    "Ленинградская область": "Leningrad",
    "Липецкая область": "Lipetsk",
    "Магаданская область": "Magadan",
    "Москва": "Moscow",
    "Московская область": "Moskva",
    "Мурманская область": "Murmansk",
    "Ненецкий автономный округ": "Nenets",
    "Нижегородская область": "Nizhegorod",
    "Новгородская область": "Novgorod",
    "Новосибирская область": "Novosibirsk",
    "Омская область": "Omsk",
    "Оренбургская область": "Orenburg",
    "Орловская область": "Orel",
    "Пензенская область": "Penza",
    "Пермский край": "Perm",
    "Приморский край": "Primor'ye",
    "Псковская область": "Pskov",
    "Республика Адыгея": "Adygey",
    "Республика Алтай": "Gorno-Altay",
    "Республика Башкортостан": "Bashkortostan",
    "Республика Бурятия": "Buryat",
    "Республика Дагестан": "Dagestan",
    "Республика Ингушетия": "Ingush",
    "Республика Кабардино-Балкария": "Kabardino-Balkar",
    "Республика Калмыкия": "Kalmyk",
    "Республика Карачаево-Черкесия": "Karachay-Cherkess",
    "Республика Карелия": "Karelia",
    "Республика Коми": "Komi",
    "Республика Крым": "Crimea",
    "Республика Марий Эл": "Mariy El",
    "Республика Мордовия": "Mordoviya",
    "Республика Саха (Якутия)": "Sakha",
    "Республика Северная Осетия - Алания": "Severnaya Osetiya",
    "Республика Татарстан": "Tatarstan",
    "Республика Тыва": "Tyva",
    "Республика Удмуртия": "Udmurt",
    "Республика Хакасия": "Khakass",
    "Республика Чечня": "Chechnya",
    "Республика Чувашия": "Chuvash",
    "Ростовская область": "Rostov",
    "Рязанская область": "Ryazan",
    "Самарская область": "Samara",
    "Санкт-Петербург": "Saint Petersburg",
    "Саратовская область": "Saratov",
    "Сахалинская область": "Sakhalin",
    "Свердловская область": "Sverdlovsk",
    "Севастополь": "Sevastopol",
    "Смоленская область": "Smolensk",
    "Ставропольский край": "Stavropol",
    "Тамбовская область": "Tambov",
    "Тверская область": "Tver",
    "Томская область": "Tomsk",
    "Тульская область": "Tula",
    "Тюменская область": "Tyumen",
    "Ульяновская область": "Ul'yanovsk",
    "Хабаровский край": "Khabarovsk",
    "Ханты-Мансийский АО": "Khanty-Mansiy",
    "Челябинская область": "Chelyabinsk",
    "Чукотский автономный округ": "Chukot",
    "Ямало-Ненецкий АО": "Yamal-Nenets",
    "Ярославская область": "Yaroslavl'",
}


def add_region_en(df):
    """Добавляет колонку region_en (англ. название субъекта) для карты Tableau."""
    if "region" not in df.columns:
        return df
    df = df.copy()
    df["region_en"] = df["region"].map(EN_REGION)
    return df


def merge_pair(fact_path, forecast_path, out_path, fact_end, szz=False):
    """Сливает факт (year <= fact_end) и прогноз в один файл с origin."""
    fact = pd.read_csv(fact_path)
    fc = pd.read_csv(forecast_path)
    for df in (fact, fc):
        for c in list(df.columns):
            if c in ATTRS or c == "val_prev":
                df.drop(columns=[c], inplace=True)
    # только факт-строки (если файл уже объединяли ранее)
    fact = fact[fact["year"] <= fact_end].copy()
    fact["origin"] = "факт"
    fc["origin"] = "прогноз"
    merged = pd.concat([fact, fc], ignore_index=True, sort=False)
    # origin ставим сразу после year
    cols = list(merged.columns)
    cols.remove("origin")
    cols.insert(cols.index("year") + 1, "origin")
    merged = merged[cols]
    if szz:
        merged = add_szz_id(merged)
        merged = add_region_en(merged)
        # единое значение меры: «на 100 тыс.» (вместо «на 100 000 населения»)
        if "measure_type" in merged.columns:
            merged["measure_type"] = merged["measure_type"].astype(str).replace(
                "на 100 000 населения", "на 100 тыс.", regex=False)
    merged.to_csv(out_path, index=False, encoding="utf-8-sig")
    return merged


def main():
    # (факт, прогноз, выход, конец факта, szz-флаг).
    # Промежуточные файлы НЕ удаляются — они нужны для инкрементального перезапуска
    # (режимы fact/forecast/marts в main.py).
    pairs = [
        (os.path.join(PREPARED, "indicators_2013_2024.csv"),
         os.path.join(PREPARED, "indicators_forecast_2030.csv"),
         os.path.join(MARTS, "indicators.csv"), 2024, False),
        (os.path.join(MARTS, "psychiatry_regions.csv"),
         os.path.join(PREPARED, "psychiatry_regions_forecast_2030.csv"),
         os.path.join(MARTS, "psychiatry_regions.csv"), 2025, True),
        (os.path.join(MARTS, "psychiatry_russia.csv"),
         os.path.join(PREPARED, "psychiatry_russia_forecast_2030.csv"),
         os.path.join(MARTS, "psychiatry_russia.csv"), 2025, True),
    ]
    print("=== СЛИЯНИЕ ФАКТ + ПРОГНОЗ ===")
    missing = []
    for fp, cp, out, fact_end, szz in pairs:
        if not (os.path.exists(fp) and os.path.exists(cp)):
            missing.append(f"{out}: нет исходников ({fp} / {cp})")
            continue
        merge_pair(fp, cp, out, fact_end=fact_end, szz=szz)
    if missing:
        # отсутствие исходников — ошибка, а не молчаливый пропуск (ревью п.12)
        print("ОШИБКА: отсутствуют обязательные исходники слияния:")
        for m in missing:
            print("  -", m)
        sys.exit(1)

    for f in ["indicators.csv", "psychiatry_regions.csv", "psychiatry_russia.csv"]:
        p = os.path.join(MARTS, f)
        if not os.path.exists(p):
            continue
        df = pd.read_csv(p)
        n_f = int((df["origin"] == "факт").sum())
        n_p = int((df["origin"] == "прогноз").sum())
        yrs = f"{int(df['year'].min())}–{int(df['year'].max())}"
        print(f"  {f}: {len(df)} строк ({n_f} факт + {n_p} прогноз), годы {yrs}")


if __name__ == "__main__":
    main()
