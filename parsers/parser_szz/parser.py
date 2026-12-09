# -*- coding: utf-8 -*-
"""
Парсер сборников «Социально значимые заболевания населения России»
(раздел 4 — Психические расстройства) — данные по России и субъектам РФ.

Извлекает таблицы 4.1–4.6 (2012–2025) в длинный формат для карт и дашборда
(Tableau). Это ФАКТ-данные СЗЗ; прогноз добавляется расчётным слоем
(calculations/forecast.py → forecast_szz) и сливается в витрины (merge_marts.py).

Выход (data/marts):
  psychiatry_russia.csv    — Россия в целом (временные ряды)
  psychiatry_regions.csv   — по субъектам РФ (+ колонка district — федеральный округ)
  regions_polygons.csv     — полигоны регионов (копия из data/raw/regions_polygons)

Меры (поле name), извлекаемые по каждой таблице:
  всего, психозы и состояния слабоумия, в том числе шизофрения,
  психические расстройства непсихотического характера, умственная отсталость.
Каждая мера — в двух разрезах measure_type: «абс. число» и «на 100 тыс.».
«в том числе шизофрения» — ВЛОЖЕННАЯ подгруппа «психозов и состояний слабоумия»
(не складывается с основными группами при расчёте структуры; в семантике это
hierarchy_level = 2).

Федеральные округа: округ хранится как АТРИБУТ региона (колонка district), а не
как отдельные строки-тоталы. Тотал по округу считается в Tableau агрегацией
SUM(value) по district. В данных 80 регионов (не все 85 субъектов РФ).

Дальше по пайплайну (calculations/):
  - merge_marts.py добавляет колонку region_en (англ. названия субъектов для роли
    State/Province в Tableau) и сквозной id (id_0.{территория}.{показатель}.{мера});
  - semantic.py добавляет hierarchy_level (0=итог, 1=группа, 2=подгруппа).

Формат строки на выходе парсера (сырой факт):
  Россия:    year, table, name, measure_type, value, val_prev
  Регионы:   year, table, region, district, name, measure_type, value, val_prev
"""
import os, re, glob, subprocess, tempfile
import numpy as np
import pandas as pd
import pdfplumber

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC_DIR = os.path.join(BASE, "data", "raw", "Сборники социально значимых заболеваний")
POLY = os.path.join(BASE, "data", "raw", "regions_polygons", "polygons_clean.csv")
OUT_DIR = os.path.join(BASE, "data", "marts")

# ---------------------------------------------------------------------------
# Маппинг регионов (имя в таблице -> имя в полигонах)
# ---------------------------------------------------------------------------
REGION_OVERRIDES = {
    "Удмуртская Республика": "Республика Удмуртия",
    "Чувашская Республика": "Республика Чувашия",
    "Чеченская Республика": "Республика Чечня",
    "Ямало-Hенецкий АО": "Ямало-Ненецкий АО",
    "Ямало-Ненецкий АО": "Ямало-Ненецкий АО",
    "Тюменская область без автономного округа": "Тюменская область",
    "Ханты-Мансийский АО": "Ханты-Мансийский АО",
    "Ханты-Мансийский АО - Югра": "Ханты-Мансийский АО",
    # 2013–2014: сокращённые названия регионов в сборниках СЗЗ
    "Архангельская обл. без АО": "Архангельская область",
    "Тюменская область без АО": "Тюменская область",
    "Ханты-Мансийский авт. округ - Югра": "Ханты-Мансийский АО",
    "Ямало-Ненецкий авт. округ": "Ямало-Ненецкий АО",
    "Еврейская авт.область": "Еврейская автономная область",
    # Кавказские республики: в сборниках пишутся как прилагательное
    "Кабардино-Балкарская Республика": "Республика Кабардино-Балкария",
    "Кабардино-Балкарская Респ.": "Республика Кабардино-Балкария",
    "Карачаево-Черкесская Республика": "Республика Карачаево-Черкесия",
    "Карачаево-Черкесская Респ.": "Республика Карачаево-Черкесия",
    # Города федерального значения: в сборниках пишутся «город …»
    "город Москва": "Москва",
    "Город Москва": "Москва",
    "город Санкт - Петербург": "Санкт-Петербург",
    "город Санкт – Петербург": "Санкт-Петербург",
    "Город Санкт - Петербург": "Санкт-Петербург",
    "город Севастополь": "Севастополь",
    "Город Севастополь": "Севастополь",
}

FED_DISTRICTS = {
    "Центральный": "Центральный федеральный округ",
    "Северо-Западный": "Северо-Западный федеральный округ",
    "Южный": "Южный федеральный округ",
    "Северо-Кавказский": "Северо-Кавказский федеральный округ",
    "Приволжский": "Приволжский федеральный округ",
    "Уральский": "Уральский федеральный округ",
    "Сибирский": "Сибирский федеральный округ",
    "Дальневосточный": "Дальневосточный федеральный округ",
}

# Статический маппинг регион (имя в полигонах) -> федеральный округ
REGION_TO_DISTRICT = {
    "Центральный федеральный округ": ["Белгородская область", "Брянская область", "Владимирская область",
        "Воронежская область", "Ивановская область", "Калужская область", "Костромская область",
        "Курская область", "Липецкая область", "Москва", "Московская область", "Орловская область",
        "Рязанская область", "Смоленская область", "Тамбовская область", "Тверская область",
        "Тульская область", "Ярославская область"],
    "Северо-Западный федеральный округ": ["Архангельская область", "Вологодская область",
        "Калининградская область", "Ленинградская область", "Мурманская область", "Новгородская область",
        "Псковская область", "Республика Карелия", "Республика Коми", "Ненецкий автономный округ",
        "Санкт-Петербург"],
    "Южный федеральный округ": ["Астраханская область", "Волгоградская область", "Краснодарский край",
        "Республика Адыгея", "Республика Калмыкия", "Республика Крым", "Ростовская область", "Севастополь"],
    "Северо-Кавказский федеральный округ": ["Республика Дагестан", "Республика Ингушетия",
        "Республика Кабардино-Балкария", "Республика Карачаево-Черкесия",
        "Республика Северная Осетия - Алания", "Республика Чечня", "Ставропольский край"],
    "Приволжский федеральный округ": ["Кировская область", "Нижегородская область", "Оренбургская область",
        "Пензенская область", "Пермский край", "Республика Башкортостан", "Республика Марий Эл",
        "Республика Мордовия", "Республика Татарстан", "Республика Удмуртия", "Республика Чувашия",
        "Самарская область", "Саратовская область", "Ульяновская область"],
    "Уральский федеральный округ": ["Курганская область", "Свердловская область", "Тюменская область",
        "Ханты-Мансийский АО", "Челябинская область", "Ямало-Ненецкий АО"],
    "Сибирский федеральный округ": ["Алтайский край", "Иркутская область", "Кемеровская область",
        "Красноярский край", "Новосибирская область", "Омская область", "Республика Алтай",
        "Республика Тыва", "Республика Хакасия", "Томская область"],
    "Дальневосточный федеральный округ": ["Амурская область", "Еврейская автономная область",
        "Забайкальский край", "Камчатский край", "Магаданская область", "Приморский край",
        "Республика Бурятия", "Республика Саха (Якутия)", "Сахалинская область", "Хабаровский край",
        "Чукотский автономный округ"],
}
REGION_DISTRICT = {r: d for d, rs in REGION_TO_DISTRICT.items() for r in rs}


def load_polygon_regions():
    pc = pd.read_csv(POLY)
    return set(pc.region.dropna().astype(str).str.strip())


POLY_REGIONS = load_polygon_regions()


def normalize_region(name):
    """Привести имя региона из таблицы к имени в полигонах (или None)."""
    n = re.sub(r"\s+", " ", str(name)).strip()
    # нормализуем тире: en-dash/em-dash/minus/дефис → обычный «-»
    for d in ("\u2013", "\u2014", "\u2212", "\u2010"):
        n = n.replace(d, "-")
    n = n.replace("Ямало-Hенецкий", "Ямало-Ненецкий")  # латинская H
    n = n.replace("Тюменская область без автономного округа", "Тюменская область")
    if n in REGION_OVERRIDES:
        return REGION_OVERRIDES[n]
    if n in POLY_REGIONS:
        return n
    # отбросить уточняющие суффиксы
    for suf in [" без автономного округа", " - Югра"]:
        if n.endswith(suf) and n[: -len(suf)] in POLY_REGIONS:
            return n[: -len(suf)]
    return None


def district_of(region_row):
    for k, v in FED_DISTRICTS.items():
        if region_row.startswith(k) and "федеральный округ" in region_row:
            return v
    return None


def clean_num(x):
    if x is None:
        return None
    s = str(x).replace("\u00a0", " ").replace(" ", "").replace(",", ".").strip()
    if s in ("", "-", "—", "…", "н.д.", "нет", "Нет"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def pages_with(pdf, keyword):
    return [i for i, pg in enumerate(pdf.pages) if keyword in (pg.extract_text() or "")]


def year_from_filename(fn):
    m = re.search(r"(20\d{2})", os.path.basename(fn))
    return int(m.group(1)) if m else None


# -------------------- Россия в целом: временной ряд --------------------
def parse_russia(pdf, page_idx, name, measures, table):
    text = pdf.pages[page_idx].extract_text() or ""
    rows, cur = [], None
    for line in text.split("\n"):
        line = line.strip()
        low = line.lower()
        if "бсолютн" in low:  # «Абсолютное/абсолютные число/числа»
            cur = "абс. число"
            continue
        if "на 100" in low:  # «на 100 000» / «на 100000»
            cur = "на 100 тыс."
            continue
        m = re.match(r"^(\d{4})\s+(.+)$", line)
        if m and cur:
            year = int(m.group(1))
            if year < 1990:
                continue
            toks = m.group(2).split()
            for i, meas in enumerate(measures):
                v = clean_num(toks[i]) if i < len(toks) else None
                if v is not None:
                    t = table.get(cur) if isinstance(table, dict) else table
                    rows.append(dict(year=year, table=t, name=f"{name} — {meas}",
                                     measure_type=cur, value=v))
    return rows


# -------------------- По субъектам: 9-колоночная сетка --------------------
def parse_regional(pdf, page_indices, name, m1, m2, table):
    rows = []
    for pi in page_indices:
        for tb in pdf.pages[pi].extract_tables():
            if not tb:
                continue
            # ищем строку-заголовок с годами (в колонках 1 и 2), год в диапазоне 2000–2100
            y1 = y2 = None
            for r in tb:
                c1 = (r[1] or "").strip() if len(r) > 1 else ""
                c2 = (r[2] or "").strip() if len(r) > 2 else ""
                if re.match(r"^\d{4}$", c1) and re.match(r"^\d{4}$", c2) \
                        and 2000 <= int(c1) <= 2100 and 2000 <= int(c2) <= 2100:
                    y1, y2 = int(c1), int(c2)
                    break
            if y1 is None:
                continue
            spec = [(m1, "абс. число", [1, 2]),
                    (m1, "на 100 тыс.", [3, 4]),
                    (m2, "абс. число", [5, 6]),
                    (m2, "на 100 тыс.", [7, 8])]
            cur_district = None
            for r in tb:
                c0 = (r[0] or "").strip()
                if not c0:
                    continue
                if "федеральный округ" in c0:
                    cur_district = district_of(c0)
                    continue
                reg = normalize_region(c0)
                if reg is None:
                    continue
                for mname, mtype, ci in spec:
                    for k, yr in enumerate([y1, y2]):
                        v = clean_num(r[ci[k]]) if len(r) > ci[k] else None
                        if v is not None:
                            rows.append(dict(year=yr, table=table, region=reg, district=cur_district,
                                             name=f"{name} — {mname}", measure_type=mtype, value=v))
    return rows


def _is_value_tok(t):
    """Токен-значение: число или «-» (нет данных)."""
    if t == "-":
        return True
    return bool(re.match(r"^\d[\d.,]*$", t))


def _regional_is_packed(pdf, page_indices):
    """True, если региональные таблицы «сжаты» (числа потоком в одной ячейке)."""
    for pi in page_indices:
        for tb in pdf.pages[pi].extract_tables():
            for r in tb:
                for c in r:
                    toks = (c or "").replace("\n", " ").split()
                    if len(toks) >= 4 and all(_is_value_tok(t) for t in toks):
                        return True
    return False


# -------------------- По субъектам: «сжатая» раскладка (2013–2014) --------------------
# В сборниках 2013–2014 региональные таблицы 4.3/4.6 свёрнуты: extract_tables()
# отдаёт все регионы одной строкой, числа идут потоком по 8 на регион. Зато в
# extract_text() каждый регион лежит на своей строке «Имя n1 n2 … n8» (имя может
# переноситься). Названия округов переносятся нестандартно: «Центральный» / числа /
# «федеральный округ». Парсим текст, а не таблицу.
def parse_regional_text(pdf, page_indices, name, m1, m2, table):
    rows = []
    for pi in page_indices:
        y1 = y2 = None
        frag = []            # накопленные фрагменты имени (перенос строк)
        skip_suffix = False  # пропустить хвост «федеральный округ» после строки чисел округа
        for ln in (pdf.pages[pi].extract_text() or "").split("\n"):
            s = re.sub(r"\s+", " ", ln).strip()
            if not s:
                continue
            # строка-заголовок годов: «2012 2013 2012 2013 …»
            ym = re.match(r"^(\d{4})\s+(\d{4})(?:\s+\d{4})+$", s)
            if ym:
                y1, y2 = int(ym.group(1)), int(ym.group(2))
                frag = []
                continue
            if y1 is None:
                continue
            toks = s.split()
            # сколько подряд числовых токенов в конце строки
            k = 0
            for t in reversed(toks):
                if _is_value_tok(t):
                    k += 1
                else:
                    break
            if k == 8 and len(toks) == 8:
                # строка из 8 чисел без имени — итог округа (имя разорвано вокруг чисел)
                frag = []
                skip_suffix = True
                continue
            if k == 8 and len(toks) > 8:
                c0 = " ".join(frag + toks[:-8]).strip()
                frag = []
                skip_suffix = False
            else:
                # фрагмент имени (или хвост «федеральный округ»/«округ» после чисел округа)
                if skip_suffix and "округ" in s:
                    skip_suffix = False
                    continue
                if "федеральный" in s:
                    # строка-заголовок округа («Сибирский федеральный» в 2014, «федеральный округ»)
                    frag = []
                    continue
                frag += toks
                continue
            if "федеральный округ" in c0:
                continue
            reg = normalize_region(c0)
            if reg is None:
                continue
            # порядок чисел: m1[абс(y1,y2), rate(y1,y2)], m2[абс(y1,y2), rate(y1,y2)]
            spec = [(m1, "абс. число", [0, 1]),
                    (m1, "на 100 тыс.", [2, 3]),
                    (m2, "абс. число", [4, 5]),
                    (m2, "на 100 тыс.", [6, 7])]
            vals = toks[-8:]
            for mname, mtype, ci in spec:
                for kk, yr in enumerate([y1, y2]):
                    v = clean_num(vals[ci[kk]])
                    if v is not None:
                        rows.append(dict(year=yr, table=table, region=reg, district=None,
                                         name=f"{name} — {mname}", measure_type=mtype, value=v))
    return rows


def process_pdf(pdf):
    russia_rows, regional_rows = [], []

    def p(*kws):
        for i, pg in enumerate(pdf.pages):
            t = re.sub(r"\s+", " ", pg.extract_text() or "")
            if all(re.sub(r"\s+", " ", k) in t for k in kws):
                return i
        return None

    # Меры (колонки) таблиц 4.1–4.6. «в том числе шизофрения» — вложенная
    # подгруппа «психозов и состояний слабоумия», а не отдельная группа.
    MEAS = ["всего", "психозы и состояния слабоумия", "в том числе шизофрения",
            "психические расстройства непсихотического характера", "умственная отсталость"]

    def txt(i):
        return re.sub(r"\s+", " ", pdf.pages[i].extract_text() or "")

    # --- Россия в целом ---
    pi = p("Психические расстройства в Российской Федерации", "Годы")
    if pi is not None:
        russia_rows += parse_russia(pdf, pi, "Взято под диспансерное наблюдение (впервые)", MEAS, "4.1")
    pi = p("обратившихся за консультативно-лечебной помощью", "Годы")
    if pi is not None:
        russia_rows += parse_russia(pdf, pi, "Обратились за консультативно-лечебной помощью (впервые)", MEAS, "4.2")

    # 4.4/4.5 (Россия): «Зарегистрировано пациентов в течение года» (2017+) или
    # «обратившихся в психоневрологические организации» (2015–2016)
    p_44_45 = []
    for i in range(4, len(pdf.pages)):  # пропустить оглавление
        t = txt(i)
        if "Годы" in t and not re.search(r"субъекты", t, re.IGNORECASE) and (
                "Зарегистрировано пациентов в течение года" in t
                or "обратившихся в психоневрологические организации" in t):
            p_44_45.append(i)
    for pi in p_44_45:
        russia_rows += parse_russia(pdf, pi, "Зарегистрировано пациентов в течение года, всего", MEAS,
                                    {"абс. число": "4.4", "на 100 тыс.": "4.5"})
    p44_page = min(p_44_45) if p_44_45 else None

    # --- по субъектам (раздел 4: 4.3 — до 4.4/4.5, 4.6 — после) ---

    subj = [i for i in range(len(pdf.pages)) if re.search(r"субъекты", txt(i), re.IGNORECASE)]
    # только психиатрия (раздел 4) — по терминам «психозы» / «умственная отсталость»
    psy = [i for i in subj if "психозы" in txt(i) or "умственная отсталость" in txt(i)]
    # граница раздела 5 (Наркология) — чтобы не захватить его региональные таблицы
    p_narco = None
    for i, pg in enumerate(pdf.pages):
        if i < 4:
            continue
        t = re.sub(r"\s+", " ", pg.extract_text() or "")
        # в 2013–2014 раздел озаглавлен «5. Наркология» (с точкой), в 2015+ — «5 Наркология»
        if t.startswith("5 Наркология") or t.startswith("5. Наркология"):
            p_narco = i
            break
    if p_narco is not None:
        psy = [i for i in psy if i < p_narco]
    if p44_page is not None:
        p43 = [i for i in psy if i < p44_page]
        p46 = [i for i in psy if i >= p44_page]
    else:
        p43, p46 = psy, []

    def split_ab(pages):
        # Часть A (всего + психозы) определяем по мере «психозы» — она стабильна во всех
        # сборниках. По «всего пациентов» нельзя: в 2013–2014 колонка называется «всего».
        a = [i for i in pages if "психозы" in txt(i)]
        return a, [i for i in pages if i not in a]

    p43_A, p43_B = split_ab(p43)
    p46_A, p46_B = split_ab(p46)

    # 2013–2014: региональные таблицы «сжаты» (числа потоком) — нужен text-парсер.
    reg_parser = parse_regional_text if _regional_is_packed(pdf, p43 + p46) else parse_regional
    regional_rows += reg_parser(pdf, p43_A, "Взято под диспансерное наблюдение (впервые)",
                                "всего пациентов", "психозы и состояния слабоумия", "4.3")
    regional_rows += reg_parser(pdf, p43_B, "Взято под диспансерное наблюдение (впервые)",
                                "психические расстройства непсихотического характера", "умственная отсталость", "4.3")
    regional_rows += reg_parser(pdf, p46_A, "Зарегистрировано в психоневрологических организациях",
                                "всего пациентов", "психозы и состояния слабоумия", "4.6")
    regional_rows += reg_parser(pdf, p46_B, "Зарегистрировано в психоневрологических организациях",
                                "психические расстройства непсихотического характера", "умственная отсталость", "4.6")
    return russia_rows, regional_rows


def convert_doc_to_pdf(fn):
    """Конвертация .doc/.docx в PDF через LibreOffice (если доступен)."""
    import shutil
    soffice = (shutil.which("soffice") or shutil.which("libreoffice")
               or r"C:\Program Files\LibreOffice\program\soffice.exe")
    if not soffice or not os.path.exists(soffice):
        return None
    tmp = tempfile.mkdtemp()
    subprocess.run([soffice, "--headless", "--convert-to", "pdf", "--outdir", tmp, fn],
                   capture_output=True, timeout=180)
    pdfs = glob.glob(os.path.join(tmp, "*.pdf"))
    return pdfs[0] if pdfs else None


def build_and_save(russia_all, regional_all):
    df_r = pd.DataFrame(russia_all).drop_duplicates()
    df_g = pd.DataFrame(regional_all).drop_duplicates()
    # округ — из статического маппинга (надёжнее табличной привязки)
    df_g["district"] = df_g["region"].map(REGION_DISTRICT).fillna(df_g["district"])

    def add_prev(df, keys):
        df = df.sort_values(keys + ["year"]).reset_index(drop=True)
        df["val_prev"] = df.groupby(keys)["value"].shift(1)
        return df

    df_r = add_prev(df_r, ["table", "name", "measure_type"])
    df_g = add_prev(df_g, ["table", "region", "name", "measure_type"])

    os.makedirs(OUT_DIR, exist_ok=True)
    # полигоны для джойна по региону (region -> coords)
    import shutil
    shutil.copy(POLY, os.path.join(OUT_DIR, "regions_polygons.csv"))

    cols_r = ["year", "table", "name", "measure_type", "value", "val_prev"]
    cols_g = ["year", "table", "region", "district", "name", "measure_type", "value"]
    df_r[cols_r].to_csv(os.path.join(OUT_DIR, "psychiatry_russia.csv"),
                        index=False, encoding="utf-8-sig")
    df_g[cols_g + ["val_prev"]].to_csv(os.path.join(OUT_DIR, "psychiatry_regions.csv"),
                                       index=False, encoding="utf-8-sig")
    return df_r, df_g


def main():
    files = sorted(glob.glob(os.path.join(SRC_DIR, "*")))
    # пропустить не-психиатрические сборники (ВИЧ/СПИД)
    files = [f for f in files
             if not re.search(r"spid|ВИЧ|vich", os.path.basename(f), re.IGNORECASE)]
    # годы сборников (из имён файлов)
    own_years = sorted({year_from_filename(f) for f in files if year_from_filename(f)})
    min_own = own_years[0]
    # PDF вперёд (быстрее), DOC — после (конвертация через LibreOffice)
    files = sorted(files, key=lambda f: (0 if f.lower().endswith(".pdf") else 1, f))
    russia_all, regional_all = [], []
    for fn in files:
        name = os.path.basename(fn)
        if fn.lower().endswith(".pdf"):
            pdf_path = fn
        elif fn.lower().endswith((".doc", ".docx")):
            pdf_path = convert_doc_to_pdf(fn)
            if pdf_path is None:
                print("SKIP (нет LibreOffice):", name, flush=True)
                continue
        else:
            continue
        try:
            pdf = pdfplumber.open(pdf_path)
            r, g = process_pdf(pdf)
            pdf.close()
            own_year = year_from_filename(fn)
            keep = {own_year}
            if own_year == min_own:
                keep.add(own_year - 1)  # у самого старого сборника — ещё предыдущий год
            # регионы: только «свой» год (в региональных таблицах по 2 года)
            g = [x for x in g if x["year"] in keep]
            # Россия: полный ряд с 1994 (дедупликация ниже — по свежайшему сборнику)
            r = [{**x, "_src_year": own_year} for x in r
                 if int(x["year"]) >= 1994]
            russia_all += r
            regional_all += g
            print(f"OK {name}: россия={len(r)} регионы={len(g)}", flush=True)
        except Exception as e:
            print(f"FAIL {name}: {e}", flush=True)

    # дедупликация России: для каждого (таблица, мера, тип, год) — значение из
    # самого свежего сборника (поздние сборники содержат уточнённые данные)
    if russia_all:
        rdf = (pd.DataFrame(russia_all)
               .sort_values("_src_year")
               .drop_duplicates(subset=["table", "name", "measure_type", "year"], keep="last")
               .drop(columns=["_src_year"]))
        russia_all = rdf.to_dict("records")

    df_r, df_g = build_and_save(russia_all, regional_all)
    print("\n=== ИТОГ ===", flush=True)
    print(f"Россия в целом: строк={len(df_r)}, лет={sorted(df_r.year.unique())}", flush=True)
    print(f"По субъектам: строк={len(df_g)}, лет={sorted(df_g.year.unique())}, "
          f"регионов={df_g.region.nunique()}", flush=True)


if __name__ == "__main__":
    main()


