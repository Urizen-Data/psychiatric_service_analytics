# -*- coding: utf-8 -*-
"""
Семантическая разметка показателей: центральный справочник + обогащение + валидация.

Один и тот же показатель в любом датасете получает одинаковую иерархическую
разметку из 12 атрибутов. Разметка строится из структуры id + формул + short_name,
а не из парсинга длинного `name`. Ручные правки — через OVERRIDES / mapping.csv.

Артефакты:
  data/prepared/indicator_semantic_map.csv — справочник (источник истины)
  data/marts/*.csv                         — обогащённые витрины (перезапись)
"""
import os
import sys
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MARTS = os.path.join(BASE, "data", "marts")
PREPARED = os.path.join(BASE, "data", "prepared")
MAP_PATH = os.path.join(PREPARED, "indicator_semantic_map.csv")

# Порядок атрибутов одинаков во всех датасетах
ATTRS = ["entity_type", "metric_domain", "nosology", "hierarchy_level", "gender", "age_group",
         "settlement_type", "observation_context", "resource_type",
         "personnel_category", "calculation_type", "measurement_unit"]

# Сущности ресурсного типа (стационар + кадры): у них нет пола/поселения/контекста пациентов
RESOURCE_ENTITIES = {
    "Койки", "Занятость", "Длительность (нозологии)",
    "Длительность (возраст)", "Оборот", "Летальность",
    "Обеспеченность", "Укомплектованность (должности)",
    "Укомплектованность (физлица)", "Совместительство",
}

ENUMS = {
    "entity_type": [
        "Patient",
        "Первичная", "Общая",
        "Попытки", "Завершенные", "Частота (на 1000)",
        "Взятие под ДН", "Снятие с ДН",
        "Доля умерших", "Длительность ДН",
        "По нозологиям", "Госпитализация", "По возрасту",
        "Койки", "Занятость", "Длительность (нозологии)",
        "Длительность (возраст)", "Оборот", "Летальность",
        "Обеспеченность", "Укомплектованность (должности)",
        "Укомплектованность (физлица)", "Совместительство",
        "Доля ПЗ",
    ],
    "metric_domain": ["Заболеваемость", "Структура", "Заболеваемость_Первичная",
                      "Заболеваемость_Общая", "Госпитализация", "Инвалидность",
                      "Суициды", "Диспансеризация", "Стационар", "Кадры"],
    "nosology": ["ПИСС", "ПРНХ", "УО", "Шизофрения", "Все", "not_applicable"],
    "hierarchy_level": [0, 1, 2],
    "gender": ["Мужчины", "Женщины", "Все", "not_applicable"],
    "age_group": ["0-14", "15-17", "18-19", "20-39", "40-59", "60+",
                  "Взрослые", "Дети 0-17", "Все", "not_applicable"],
    "settlement_type": ["Городское", "Сельское", "Все", "not_applicable"],
    "observation_context": ["Диспансерные", "Консультативные", "Все", "not_applicable"],
    "resource_type": ["not_applicable"],
    "personnel_category": ["Психиатры", "Участковые", "Всего",
                           "Впервые в жизни", "Выздоровление", "Смерть",
                           "ДН", "КЛП", "ДН + КЛП", "По нозологиям", "По полу", "По возрасту",
                           "not_applicable"],
    "calculation_type": ["Absolute", "Rate", "Structure", "Average", "Coefficient", "абс. число", "отн. ед."],
    "measurement_unit": ["на 100 тыс.", "на 10 тыс.", "на 1000", "на 100", "%",
                         "дни", "коэффициент", "абс. число"],
}

# ---------------------------------------------------------------------------
# Человекочитаемые значения для дашборда (внутренние → выводимые)
# ---------------------------------------------------------------------------
HUMAN = {
    # entity_type (СЗЗ)
    "Patient": "Пациенты",
    # metric_domain (СЗЗ)
    "Заболеваемость_Первичная": "Заболеваемость первичная",
    "Заболеваемость_Общая": "Заболеваемость общая",
    # nosology
    "ПИСС": "Психозы и состояния слабоумия",
    "ПРНХ": "Непсихотические расстройства",
    "УО": "Умственная отсталость",
    # age_group
    "60+": "60 и старше",
    # observation_context (СЗЗ)
    "Диспансерные": "Диспансерное наблюдение",
    "Консультативные": "Консультативно-лечебная помощь",
    # calculation_type
    "Absolute": "Абсолютное число",
    "Rate": "Интенсивный показатель",
    "Structure": "Структура",
    "Average": "Среднее значение",
    "Coefficient": "Коэффициент",
    # прочее
    "not_applicable": "Не применимо",
}

# Enum-наборы человекочитаемых значений (для валидации обогащённых витрин)
HUMAN_ENUMS = {a: [HUMAN.get(v, v) for v in vals] for a, vals in ENUMS.items()}


def humanize_attrs(df: pd.DataFrame) -> pd.DataFrame:
    """Заменяет внутренние значения атрибутов на человекочитаемые."""
    for a in ATTRS:
        if a in df.columns:
            df[a] = df[a].map(lambda v: HUMAN.get(v, v))
    return df


# ---------------------------------------------------------------------------
# Вывод атрибутов для показателей-индикаторов (ключ = id)
# ---------------------------------------------------------------------------
def _main_prefix(iid: str) -> str:
    """id_2 / id_3 / ... (основной раздел)."""
    return iid.split(".")[0]


def domain_of(iid: str, short_name: str) -> str:
    p = _main_prefix(iid)
    s = str(short_name).lower()
    # структурные показатели (удельные веса «УВ»/«Удельный вес» в id_3/id_4
    # и структура ГЗ id_8.5.x) → единый домен «Структура»
    if (p in ("id_3", "id_4") and (s.startswith("ув ") or "удельн" in s)) or iid.startswith("id_8.5"):
        return "Структура"
    if iid in ("id_2.1", "id_2.2") or p in ("id_3", "id_4", "id_11"):
        return "Заболеваемость"
    return {
        "id_5": "Суициды",
        "id_6": "Инвалидность",
        "id_7": "Диспансеризация",
        "id_8": "Госпитализация",
        "id_9": "Стационар",
        "id_10": "Кадры",
    }.get(p, "not_applicable")


def entity_of(iid: str, short_name: str) -> str:
    """Сущность — детальный «что измеряется» (следующий уровень после раздела).

    Для заболеваемости — только «Первичная»/«Общая»; итог и разрезы различаются
    ниже по дереву (персонализация → нозология → пол → возраст → город/село).
    «Первичная/Общая» используются также у инвалидности (id_6) и структуры (УВ).
    """
    p = _main_prefix(iid)
    s = str(short_name).lower()
    # структурные показатели (УВ/«Удельный вес») — раздел «Структура», сущность не меняем
    if p in ("id_3", "id_4") and (s.startswith("ув ") or "удельн" in s):
        return "Первичная" if p == "id_3" else "Общая"
    # заболеваемость: единая сущность
    if iid == "id_2.1" or p == "id_3":
        return "Первичная"
    if iid == "id_2.2" or p == "id_4":
        return "Общая"
    if p == "id_5":
        return "Завершенные" if "спз" in s else "Попытки"
    if iid == "id_7.8":
        return "Частота (на 1000)"
    if p == "id_6":
        return "Первичная" if iid == "id_6.1" else "Общая"
    if iid in ("id_7.1", "id_7.2"):
        return "Взятие под ДН"
    if iid in ("id_7.3", "id_7.4", "id_7.5"):
        return "Снятие с ДН"
    if iid == "id_7.6":
        return "Доля умерших"
    if iid in ("id_8.1", "id_8.2", "id_8.3", "id_8.4"):
        return "По нозологиям"
    if iid.startswith("id_8.5"):
        return "Госпитализация"
    if iid in ("id_8.6", "id_8.7"):
        return "По возрасту"
    if iid in ("id_9.1", "id_9.2"):
        return "Койки"
    if iid in ("id_9.3", "id_9.4"):
        return "Занятость"
    if iid in ("id_9.5", "id_9.6", "id_9.7", "id_9.8"):
        return "Длительность (нозологии)"
    if iid in ("id_9.9", "id_9.10"):
        return "Длительность (возраст)"
    if iid in ("id_9.11", "id_9.12"):
        return "Оборот"
    if iid in ("id_9.13", "id_9.14"):
        return "Летальность"
    if iid in ("id_10.1", "id_10.5"):
        return "Обеспеченность"
    if iid in ("id_10.2", "id_10.6"):
        return "Укомплектованность (должности)"
    if iid in ("id_10.3", "id_10.7"):
        return "Укомплектованность (физлица)"
    if iid in ("id_10.4", "id_10.8"):
        return "Совместительство"
    if p == "id_11":
        return "Доля ПЗ"
    return "Первичная"


def nosology_of(short_name: str, entity: str) -> str:
    s = str(short_name).lower()
    if "писс" in s or "психоз" in s:
        return "ПИСС"
    if "прнх" in s or "непсихотич" in s:
        return "ПРНХ"
    if "уо" in s or "умствен" in s:
        return "УО"
    if " ш" in s or "шизофрен" in s:
        return "Шизофрения"
    if entity in RESOURCE_ENTITIES:
        # пребывание (ДГ/длит/зан/ОК) — агрегат по всем нозологиям → «Все»
        if any(k in s for k in ("дг", "длит", "зан", "ок")):
            return "Все"
        return "not_applicable"
    return "Все"


def hierarchy_of(nosology: str):
    """Уровень иерархии нозологий: 0 — итог, 1 — основная группа, 2 — вложенная подгруппа."""
    if nosology == "Все":
        return 0
    if nosology in ("ПИСС", "ПРНХ", "УО"):
        return 1
    if nosology == "Шизофрения":
        return 2
    return None  # not_applicable — иерархия не применима


def gender_of(short_name: str, entity: str) -> str:
    s = str(short_name).lower()
    if entity in RESOURCE_ENTITIES:
        return "not_applicable"
    if "муж" in s or " м" in s:
        return "Мужчины"
    if "жен" in s or " ж" in s:
        return "Женщины"
    return "Все"


def age_of(short_name: str, entity: str) -> str:
    s = str(short_name).lower()
    if entity in RESOURCE_ENTITIES:
        if "взр" in s:
            return "Взрослые"
        if "дет" in s:
            return "Дети 0-17"
        return "not_applicable"
    for a in ("0-14", "15-17", "18-19", "20-39", "40-59", "60"):
        if a in s:
            return "60+" if a == "60" else a
    if "взр" in s:
        return "Взрослые"
    if "дет" in s:
        return "Дети 0-17"
    return "Все"


def settlement_of(short_name: str, entity: str) -> str:
    s = str(short_name).lower()
    if entity in RESOURCE_ENTITIES:
        return "not_applicable"
    if "гор" in s:
        return "Городское"
    if "сельс" in s:
        return "Сельское"
    return "Все"


def context_of(iid: str, short_name: str, entity: str) -> str:
    return "not_applicable"  # заглушка: категории ДН/КЛП перенесены в сущность


def resource_of(short_name: str, entity: str) -> str:
    return "not_applicable"  # заглушка: тип ресурса разнесён в сущность


def personnel_of(iid: str, short_name: str, entity: str) -> str:
    """Персонализация — детализация сущности (третий уровень).

    Для заболеваемости (ПЗ/ОЗ, в т.ч. структура УВ Д/К) и суицидов (СП/СПЗ) —
    разбивка на ДН/КЛП по short_name.
    """
    s = str(short_name).lower()
    if iid in ("id_10.1", "id_10.2", "id_10.3", "id_10.4"):
        return "Психиатры"
    if iid in ("id_10.5", "id_10.6", "id_10.7", "id_10.8"):
        return "Участковые"
    # диспансеризация (взятие/снятие с ДН) — своя детализация, не ДН/КЛП
    if iid == "id_7.1":
        return "Всего"
    if iid == "id_7.2":
        return "Впервые в жизни"
    if iid == "id_7.3":
        return "Всего"
    if iid == "id_7.4":
        return "Выздоровление"
    if iid == "id_7.5":
        return "Смерть"
    # частота суицидов среди состоящих под ДН (маркера «дн» в short_name нет)
    if iid == "id_7.8":
        return "ДН"
    # структура госпитализированной заболеваемости (id_8.5.x) — по нозологиям
    if iid.startswith("id_8.5"):
        return "По нозологиям"
    # структурные показатели (удельные веса «УВ»/«Удельный вес»): тип разреза
    if s.startswith("ув ") or "удельн" in s:
        if any(k in s for k in ("писс", "прнх", "уо")):
            return "По нозологиям"
        if s.endswith(" м") or s.endswith(" ж"):
            return "По полу"
        if any(k in s for k in ("0-14", "15-17", "18-19", "20-39", "40-59", "60")):
            return "По возрасту"
        # «УВ Д»/«УВ К» обрабатываются ниже (ДН/КЛП)
    # ДН/КЛП: «дн»/« д» в short_name → ДН; « к» на конце → КЛП
    if "дн" in s or s.endswith(" д"):
        return "ДН"
    if s.endswith(" к"):
        return "КЛП"
    # заболеваемость (id_2/id_3/id_4, не-структура): итоговые и разрезы без ДН/КЛП → «ДН + КЛП»
    if _main_prefix(iid) in ("id_2", "id_3", "id_4"):
        return "ДН + КЛП"
    return "not_applicable"


def calc_type_unit(short_name: str, scale) -> tuple:
    """(calculation_type, measurement_unit) из short_name + scale."""
    s = str(short_name).lower()
    scale = int(scale)
    # Structure: удельный вес, доля, укомплектованность (УК/УФ), летальность
    if any(k in s for k in ("ув", "удельн", "доля", "ук ", "уф ", "лет")):
        return "Structure", "%"
    # Структура госпитализированных (ГЗ с scale=100) — доля по нозологии
    if s.startswith("гз") and scale == 100:
        return "Structure", "%"
    # Coefficient: коэффициент совместительства (КС)
    if "кс" in s:
        return "Coefficient", "коэффициент"
    # Average → дни: длительность госпитализации (ДГ), длит-ть, занятость
    if any(k in s for k in ("дг", "длит", "зан")):
        return "Average", "дни"
    # Оборот койки (ОК) → кратность (коэффициент)
    if "ок" in s:
        return "Coefficient", "коэффициент"
    # Rate по масштабу знаменателя
    if scale == 100000:
        return "Rate", "на 100 тыс."
    if scale == 10000:
        return "Rate", "на 10 тыс."
    if scale == 1000:
        return "Rate", "на 1000"
    if scale == 100:
        return "Rate", "на 100"
    return "Absolute", "абс. число"


def derive_indicator(iid: str, short_name: str, scale) -> dict:
    entity = entity_of(iid, short_name)
    nos = nosology_of(short_name, entity)
    ct, unit = calc_type_unit(short_name, scale)
    return {
        "entity_type": entity,
        "metric_domain": domain_of(iid, short_name),
        "nosology": nos,
        "hierarchy_level": hierarchy_of(nos),
        "gender": gender_of(short_name, entity),
        "age_group": age_of(short_name, entity),
        "settlement_type": settlement_of(short_name, entity),
        "observation_context": context_of(iid, short_name, entity),
        "resource_type": resource_of(short_name, entity),
        "personnel_category": personnel_of(iid, short_name, entity),
        "calculation_type": ct,
        "measurement_unit": unit,
    }


# ---------------------------------------------------------------------------
# Ручные правки (спорные показатели). Ключ = id. Только изменяемые поля.
# ---------------------------------------------------------------------------
OVERRIDES = {
    # Частота суицидов среди состоящих под ДН → домен «Суициды» (не «Диспансеризация»)
    "id_7.8": {"metric_domain": "Суициды"},
}

MANUAL_COMMENTS = {
    "id_7.8": "Частота суицидов среди состоящих под ДН → домен Суициды",
}


# ---------------------------------------------------------------------------
# Вывод атрибутов для СЗЗ (ключ = table|name)
# ---------------------------------------------------------------------------
def derive_szz(table, name: str, measure_type: str) -> dict:
    table = str(table).strip()  # в CSV «4.1» читается как float 4.1 — нормализуем
    measure = name.split(" — ")[-1]
    if "психозы" in measure or "слабоумия" in measure:
        nosology = "ПИСС"
    elif "шизофрени" in measure:
        nosology = "Шизофрения"
    elif "непсихотического" in measure:
        nosology = "ПРНХ"
    elif "умственная" in measure:
        nosology = "УО"
    else:
        nosology = "Все"

    # исходная разметка СЗЗ (правки сущности/наблюдения относились только к indicators.csv)
    if table in ("4.1", "4.2", "4.3"):
        domain = "Заболеваемость_Первичная"
    else:
        domain = "Заболеваемость_Общая"

    if table in ("4.1", "4.3", "4.6"):
        context = "Диспансерные"
    elif table == "4.2":
        context = "Консультативные"
    else:
        context = "Все"

    if str(measure_type).strip().lower().startswith("абс"):
        ct, unit = "абс. число", "абс. число"
    else:
        ct, unit = "отн. ед.", "на 100 тыс."

    return {
        "entity_type": "Patient",
        "metric_domain": domain,
        "nosology": nosology,
        "hierarchy_level": hierarchy_of(nosology),
        "gender": "Все",
        "age_group": "Все",
        "settlement_type": "Все",
        "observation_context": context,
        "resource_type": "not_applicable",
        "personnel_category": "not_applicable",
        "calculation_type": ct,
        "measurement_unit": unit,
    }


# ---------------------------------------------------------------------------
# Сборка справочника
# ---------------------------------------------------------------------------
def build_mapping() -> pd.DataFrame:
    """Справочник разметки: 153 id (из id+short_name) + СЗЗ (table|name)."""
    os.makedirs(PREPARED, exist_ok=True)
    rows = []

    ind = pd.read_csv(os.path.join(MARTS, "indicators.csv"))
    for iid, short_name, scale in ind.drop_duplicates("id")[["id", "short_name", "scale"]].itertuples(index=False):
        d = derive_indicator(iid, short_name, scale)
        manual = iid in OVERRIDES
        d.update(OVERRIDES.get(iid, {}))
        rows.append({
            "key_type": "id", "key": iid, **d,
            "manual_flag": int(manual),
            "comment": MANUAL_COMMENTS.get(iid, ""),
        })

    pr = pd.read_csv(os.path.join(MARTS, "psychiatry_regions.csv"))
    ru = pd.read_csv(os.path.join(MARTS, "psychiatry_russia.csv"))
    szz = (pd.concat([pr[["table", "name", "measure_type"]],
                      ru[["table", "name", "measure_type"]]])
           .drop_duplicates().sort_values(["table", "name"]))
    for table, name, mt in szz.itertuples(index=False):
        d = derive_szz(table, name, mt)
        rows.append({
            "key_type": "szz", "key": f"{table} | {name} | {mt}", **d,
            "manual_flag": 0, "comment": "",
        })

    df = pd.DataFrame(rows)
    df = humanize_attrs(df)
    # hierarchy_level — целое число (0/1/2, пусто = не применимо)
    if "hierarchy_level" in df.columns:
        df["hierarchy_level"] = df["hierarchy_level"].astype("Int64")
    df.to_csv(MAP_PATH, index=False, encoding="utf-8-sig")
    return df


def _load_map() -> pd.DataFrame:
    return pd.read_csv(MAP_PATH, dtype={"key": str, "hierarchy_level": "Int64"})


# ---------------------------------------------------------------------------
# Обогащение
# ---------------------------------------------------------------------------
def enrich(df: pd.DataFrame, key_type: str) -> pd.DataFrame:
    """Добавляет 11 атрибутов из справочника (left-join по ключу)."""
    m = _load_map()
    m = m[m.key_type == key_type].set_index("key")[ATTRS]
    df = df.copy()
    # идемпотентность: убрать ранее добавленные атрибуты перед повторным обогащением
    for a in ATTRS:
        if a in df.columns:
            df = df.drop(columns=[a])
    if key_type == "id":
        key = df["id"].astype(str)
    else:  # szz
        key = (df["table"].astype(str) + " | " + df["name"].astype(str)
               + " | " + df["measure_type"].astype(str))
    df["_key"] = key.values
    out = df.merge(m, left_on="_key", right_index=True, how="left")
    out = out.drop(columns=["_key"])
    return out


# ---------------------------------------------------------------------------
# Валидация
# ---------------------------------------------------------------------------
def validate(df: pd.DataFrame, key_type: str) -> list:
    """Возвращает список нарушений (пусто = ОК). Проверяет человекочитаемые значения."""
    issues = []
    na = HUMAN["not_applicable"]
    # 1. полнота (hierarchy_level пропускаем: NaN = «не применимо» для ресурсных сущностей)
    for a in ATTRS:
        if a == "hierarchy_level":
            continue
        missing = int(df[a].isna().sum())
        if missing:
            issues.append(f"[полнота] {a}: {missing} строк без значения")
    # 2. enum
    for a in ATTRS:
        bad = [v for v in df[a].dropna().unique() if v not in HUMAN_ENUMS[a]]
        if bad:
            issues.append(f"[enum] {a}: недопустимые значения {bad}")
    # 3. логическая согласованность
    res = df[df["entity_type"].isin(RESOURCE_ENTITIES)]
    for a in ("gender", "settlement_type", "observation_context"):
        bad = res[res[a] != na]
        if len(bad):
            issues.append(f"[логика] ресурсные сущности → {a} должно быть «{na}», "
                          f"{len(bad)} строк нарушают")
    nonres = df[~df["entity_type"].isin(RESOURCE_ENTITIES)]
    bad = nonres[nonres["resource_type"].notna() & (nonres["resource_type"] != na)]
    if len(bad):
        issues.append(f"[логика] не-ресурсные → resource_type заполнен у {len(bad)} строк")
    # 4. масштаб ↔ единица измерения (для id)
    if key_type == "id" and "scale" in df.columns:
        unit_scale = {100000: "на 100 тыс.", 10000: "на 10 тыс.",
                      1000: "на 1000", 100: ("на 100", "%"),
                      1: ("дни", "коэффициент", "абс. число")}
        for scale, allowed in unit_scale.items():
            ok = set(allowed) if isinstance(allowed, tuple) else {allowed}
            bad = df[(df["scale"] == scale) & (~df["measurement_unit"].isin(ok))]
            if len(bad):
                issues.append(f"[масштаб] scale={scale} не соответствует единице: "
                              f"{len(bad)} строк")
    return issues


# ---------------------------------------------------------------------------
# Отбор атрибутов
# ---------------------------------------------------------------------------
def drop_constant_attrs(df: pd.DataFrame) -> tuple:
    """Убирает семантические атрибуты, одинаковые для всех строк витрины:
    на дашборде они не дают фильтра и только раздувают файл.
    `metric_domain` сохраняем всегда (это раздел/страница, а не фильтр —
    у СЗЗ он константно «Заболеваемость»); `resource_type` и `observation_context` —
    заглушки, их тоже сохраняем (не ломать структуру витрины)."""
    keep = {"metric_domain", "resource_type", "observation_context"}
    dropped = [a for a in ATTRS if a in df.columns and a not in keep and df[a].nunique(dropna=False) <= 1]
    return df.drop(columns=dropped), dropped


# ---------------------------------------------------------------------------
# Оркестрация
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Округление значений для читаемости на дашборде (по единице измерения)
# ---------------------------------------------------------------------------
ROUND_DECIMALS = {
    "абс. число": 0,    # целые
    "%": 1,             # проценты
    "на 100 тыс.": 1,   # интенсивные показатели (крупные)
    "на 10 тыс.": 2,    # обеспеченность
    "на 100": 2,        # частоты на 100
    "на 1000": 3,       # суицидальные попытки на 1000 (мелкие значения)
    "дни": 1,           # средняя длительность/занятость
    "коэффициент": 2,   # коэффициенты (КС, оборот койки)
}


def round_values(df: pd.DataFrame) -> pd.DataFrame:
    """Округляет только отображаемые значения (indicator/value/lo/hi) по единице.

    Компоненты (numerator/denominator/value_1/value_2) храним с полной точностью,
    чтобы расчёт воспроизводился из сохранённых полей (ревью п.6); формат для
    показа задаётся в Tableau.
    """
    df = df.copy()
    if "measurement_unit" in df.columns:
        dec = df["measurement_unit"].astype(str).map(ROUND_DECIMALS).fillna(2).astype(int)

        def _rnd(x, d):
            if pd.isna(x):
                return x
            if d == 0:
                return int(round(x))
            return round(x, d)

        for col in ["indicator", "value", "lo", "hi"]:
            if col in df.columns:
                df[col] = [_rnd(x, d) for x, d in zip(df[col], dec)]
    return df


def finalize_units(df: pd.DataFrame, key_type: str) -> pd.DataFrame:
    """Единое поле measure_type вместо measurement_unit.

    - СЗЗ: единица — поле парсера measure_type («абс. число» / «на 100 тыс.»),
      дублирующее measurement_unit удаляется;
    - индикаторы (id): measurement_unit переименовывается в measure_type
      (возможный остаток measure_type от прошлого прогона удаляется).
    """
    df = df.copy()
    if key_type == "szz":
        if "measure_type" in df.columns:
            df["measure_type"] = df["measure_type"].astype(str).replace(
                "на 100 000 населения", "на 100 тыс.", regex=False)
        if "measurement_unit" in df.columns:
            df = df.drop(columns=["measurement_unit"])
    else:
        if "measure_type" in df.columns:
            df = df.drop(columns=["measure_type"])
        if "measurement_unit" in df.columns:
            df = df.rename(columns={"measurement_unit": "measure_type"})
    return df


# ВАЖНО: переключение «отн. ед. / абс. число» реализуется БЕЗ дублирования строк:
# для показателей ИО value_type всегда «отн. ед.», а абсолютное значение лежит в
# колонке numerator (в Tableau — параметр [p_Value_Type] + вычисляемое поле «значение»).


def main() -> None:
    # 1. справочник
    mapping = build_mapping()
    n_id = int((mapping.key_type == "id").sum())
    n_szz = int((mapping.key_type == "szz").sum())
    print(f"Справочник: {len(mapping)} записей ({n_id} id + {n_szz} СЗЗ) -> {MAP_PATH}")
    print(f"  ручных правок: {int(mapping.manual_flag.sum())}")

    # 2. обогащение и валидация
    files = [
        ("indicators.csv", "id"),
        ("psychiatry_regions.csv", "szz"),
        ("psychiatry_russia.csv", "szz"),
    ]
    report, unmapped_rows = [], []
    all_errors = []
    for fname, key_type in files:
        path = os.path.join(MARTS, fname)
        df = pd.read_csv(path)
        # идемпотентность value_type-дублирования: отбрасываем прошлые строки «абс. число»
        if key_type == "id" and "value_type" in df.columns:
            df = df[df["value_type"] != "абс. число"]
        enriched = enrich(df, key_type)
        unmapped = enriched[enriched["entity_type"].isna()]
        issues = validate(enriched, key_type)
        # ошибки vs предупреждения (ревью п.12): [полнота] (не размечено, напр. население)
        # — предупреждение; enum/логика/масштаб (неизвестная единица, конфликт, несогласованный
        # итог, несовместимый интервал) — ошибка, останавливает выпуск.
        errors = [i for i in issues if not i.startswith("[полнота]")]
        warnings = [i for i in issues if i.startswith("[полнота]")]
        all_errors.extend(f"{fname}: {i}" for i in errors)
        enriched, dropped = drop_constant_attrs(enriched)
        enriched = round_values(enriched)
        enriched = finalize_units(enriched, key_type)
        # бинарная категория величины «абс. число»/«отн. ед.» — только для indicators
        if key_type == "id":
            enriched["value_type"] = enriched["calculation_type"].map(
                lambda v: "абс. число" if v == "Абсолютное число" else "отн. ед.")
        # зафиксировать порядок колонок: данные → value_type → семантические атрибуты.
        # value_type ДОЛЖЕН идти до семантических атрибутов, иначе меняется порядок
        # полей в Tableau-соединении с CSV и графики пустеют.
        sem_cols = [a for a in ATTRS if a in enriched.columns]
        # для id-витрин measurement_unit уже переименован в measure_type — он тоже семантический
        if key_type == "id" and "measure_type" in enriched.columns:
            sem_cols.append("measure_type")
        non_sem = [c for c in enriched.columns if c not in sem_cols]
        if key_type == "id":
            non_sem = [c for c in non_sem if c != "value_type"]
            enriched = enriched[non_sem + ["value_type"] + sem_cols]
        else:
            enriched = enriched[non_sem + sem_cols]
        # hierarchy_level — целое (0/1/2, пусто = не применимо)
        if "hierarchy_level" in enriched.columns:
            enriched["hierarchy_level"] = enriched["hierarchy_level"].astype("Int64")
        # переключение «абс/отн» без дублей: value_type = «отн. ед.», абсолют — в numerator
        enriched.to_csv(path, index=False, encoding="utf-8-sig")
        print(f"\n{fname}: {len(enriched)} строк | не размечено {len(unmapped)} | "
              f"ошибок {len(errors)} | предупреждений {len(warnings)} | удалено констант {len(dropped)}"
              + (f": {', '.join(dropped)}" if dropped else ""))
        for i in errors:
            print("   ОШИБКА:", i)
        for i in warnings:
            print("   предупреждение:", i)
        report.append({
            "dataset": fname, "key_type": key_type, "rows": len(enriched),
            "unmapped": int(len(unmapped)), "errors_count": len(errors),
            "warnings_count": len(warnings),
            "issues": " ; ".join(issues),
            "dropped_attrs": " ; ".join(dropped),
        })
        for _, r in unmapped.iterrows():
            k = (r.get("id") if key_type == "id"
                 else f"{r.get('table')} | {r.get('name')} | {r.get('measure_type')}")
            unmapped_rows.append({"dataset": fname, "key_type": key_type, "key": k})

    # 3. проверки — обязательное условие публикации (ревью п.12): ошибки роняют сборку
    if all_errors:
        print(f"\nОШИБКА: {len(all_errors)} нарушений — публикация витрин остановлена:")
        for e in all_errors:
            print("  -", e)
        sys.exit(1)

    # 4. отчёты
    pd.DataFrame(report).to_csv(os.path.join(PREPARED, "validation_report.csv"),
                                index=False, encoding="utf-8-sig")
    if unmapped_rows:
        pd.DataFrame(unmapped_rows).to_csv(os.path.join(PREPARED, "unmapped.csv"),
                                           index=False, encoding="utf-8-sig")
    print(f"\nОтчёты: {os.path.join(PREPARED, 'validation_report.csv')}"
          f", {os.path.join(PREPARED, 'unmapped.csv')}")


if __name__ == "__main__":
    main()

