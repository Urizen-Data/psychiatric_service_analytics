"""Парсер статистических отчётов форм 10 и 36 (психиатрия, Иркутская область).

Извлекает статистические таблицы из годовых отчётов (DOCX/DOC/PDF/XLSX/XLS) в
единый длинный формат «форма, табл., стр., гр., год -> значение» (27 полей), из
которого расчётный пайплайн (calculations/) строит 153 показателя.

ВАЖНО: парсер извлекает СЫРЫЕ таблицы «как есть» и НЕ исправляет расхождения
нумерации строк/граф между годами. Все корректировки (сдвиги строк и граф,
переименования, разрешение ссылок) делаются в расчётном слое
(calculations/build_all_tables.py, forecast_indicators.py, add_component_details.py)
и перечислены ниже в разделе «Известные сдвиги».

Основной сценарий:
1. Получить файлы из публичной папки Яндекс Диска или из локальной папки.
2. Определить год и номер формы (10/36) из имени файла и/или текста.
3. Извлечь статистические таблицы (коды вида (2000), (2100), (2300) и т.д.).
4. Привести таблицы к единому длинному формату.
5. Объединить все годы и обе формы в один pandas DataFrame.
6. Сохранить результат в CSV.

Основные таблицы (по кодам):
- форма 10: табл.2000 — общая заболеваемость, табл.3000 — первичная заболеваемость;
- форма 36: табл.2100/2110 — диспансерное/КЛП наблюдение, 2120 — снятие/смерть,
  2150 — суициды, 2180 — инвалидность, 2300 — госпитализация.

---
ИЗВЕСТНЫЕ СДВИГИ И КОРРЕКТИРОВКИ (выполняются в calculations/, не здесь)
---

Выявлены при сверке с эталоном. Парсер оставляет данные как в источнике; при
изменении логики расчёта эти особенности нужно учитывать.

1. Сдвиг СТРОК 2013 (формы 10/36). В 2013 нумерация строк отличалась от 2014+
   (в 2014+ добавлены строки «детский аутизм», «синдром Аспергера»):
   - форма 10, табл.2000/3000: стр.15 (ПРНХ) -> 14, стр.24 (УО) -> 22;
   - форма 36, табл.2300: стр.14 (ПРНХ) -> 13, стр.22 (УО) -> 20.
   Решается build_row_map_2013() сверкой строк по «ICD-10 + наименование».

2. Сдвиг ГРАФ 2023/2024 (форма 36, новая графа «дети, проживающие в ДДИ»).
   Вставка графы сдвинула последующие графы на +1:
   - табл.2100: гр.8->9, 9->10, 10->11; табл.2110: гр.10->11;
     табл.2180: гр.7->8; табл.2300: гр.10->11, 11->12.
   Решается картой COL_SHIFT_2023.

3. Ошибка парсинга граф табл.2120/2150 (2020/2022/2023, XLSX): графы
   пронумерованы с 3 вместо 1 (сдвиг +2):
   - табл.2150 (суициды): гр.1–4 -> 3–6; табл.2120: гр.6 («умерло») -> 8.
   Решается картой COL_OFFSET_2120_2150.

4. Сдвиг граф формы 30 табл.3100 (2018/2020): вставлена графа «дневные
   стационары» — «умерло» гр.13->14, «койко-дни» гр.15->17. Форма 30 — отдельная
   выгрузка form_30_long/ (этот парсер её НЕ обрабатывает); решается
   COL_SHIFT_F30_3100.

5. Знаменатель «детское/взрослое население»: regex обрывался на скобке
   «(0-17 лет)» / «(18 и старше)», знаменатель был NaN — исправлено (POP_RE).

6. id_7.7 (коэффициент хронизации) — ссылка «Показатель 2.2 / показатель 7.2»
   не разрешалась и давала константу; дорасчитывается в build_all_tables.py.

7. Иерархия нозологий (semantic.py): добавлен атрибут hierarchy_level
   (0=итог, 1=основная группа, 2=вложенная подгруппа); мера «из них с шизофренией»
   переименована в «в том числе шизофрения».

Код намеренно написан без классов — все этапы обычными функциями, чтобы проще
читать, отлаживать и менять парсер.
"""

from __future__ import annotations

import argparse
from io import BytesIO
import re
import shutil
import subprocess
import tempfile
import zipfile
from xml.etree import ElementTree
from collections import deque
from collections.abc import Iterator
from pathlib import Path
from typing import Any

try:
    import cv2
    import pytesseract
    from pytesseract import Output
except ImportError:
    cv2 = None
    pytesseract = None
    Output = None
import numpy as np
import pandas as pd
import pdfplumber
try:
    import requests
except ImportError:
    requests = None
from docx import Document
from docx.document import Document as DocumentType
from docx.table import Table
from docx.text.paragraph import Paragraph


# ---------------------------------------------------------------------------
# Настройки проекта
# ---------------------------------------------------------------------------

DEFAULT_REGION = "Иркутская область"
DEFAULT_OUTPUT = "psychiatry_irkutsk_long.csv"

# Публичный REST API Яндекс Диска.
# Для публичной ссылки OAuth-токен не нужен.
YANDEX_DOWNLOAD_API = (
    "https://cloud-api.yandex.net/v1/disk/public/resources/download"
)

# Форматы, которые считаем исходными отчетами.
SUPPORTED_SUFFIXES = {".docx", ".doc", ".pdf", ".xlsx", ".xls"}

# Финальная структура аналитического CSV.
# Здесь нет координат ячеек, страниц, номеров Word-таблиц и другого
# технического мусора, который не нужен для анализа.
OUTPUT_COLUMNS = [
    "source_file",
    "source_format",
    "region",
    "form_number",
    "year",
    "period",
    "table_code",
    "table_title",
    "entity_name",
    "icd10",
    "row_number",
    "column_number",
    "metric_name",
    "value_raw",
    "value_num",
    "value_status",
]


# ---------------------------------------------------------------------------
# Общая очистка текста и значений
# ---------------------------------------------------------------------------


def clean_text(value: Any) -> str:
    """Привести значение из Word/PDF/Excel к аккуратной строке.

    Parameters
    ----------
    value:
        Значение ячейки или фрагмент текста.

    Returns
    -------
    str
        Очищенный текст без переносов строк и лишних пробелов.
    """
    if value is None:
        return ""

    # pandas использует NaN для пустых Excel-ячеек.
    if isinstance(value, float) and pd.isna(value):
        return ""

    # В Excel целые числа иногда приходят как 1.0, 2.0 и т. п.
    # Для номера строки или графы удобнее получить "1", а не "1.0".
    if isinstance(value, float) and value.is_integer():
        value = int(value)

    text = str(value)
    text = text.replace("\xa0", " ")
    text = text.replace("\u00ad", "")
    text = text.replace("\n", " ")
    text = text.replace("\r", " ")

    return " ".join(text.split())


def parse_value(value: Any) -> tuple[str, int | float | None]:
    """Преобразовать значение показателя в число и определить его статус.

    Возвращаем два результата:
    - статус значения;
    - числовое значение, если преобразование безопасно.

    Статусы:
    ``numeric``
        Обычное числовое значение.
    ``missing``
        Пустая клетка. Такие строки позже удаляются из итогового CSV.
    ``not_applicable``
        В исходной форме стоит X/Х — показатель неприменим.
    ``text``
        Непустое значение, которое нельзя надежно превратить в число.
        Мы не исправляем такие данные автоматически.
    """
    text = clean_text(value)

    if not text:
        return "missing", None

    if text.upper() in {"X", "Х"}:
        return "not_applicable", None

    # В российских отчетах десятичная часть часто отделена запятой.
    normalized = text.replace(" ", "").replace(",", ".")

    if re.fullmatch(r"[-+]?\d+", normalized):
        return "numeric", int(normalized)

    if re.fullmatch(r"[-+]?\d+\.\d+", normalized):
        return "numeric", float(normalized)

    # Например, X548 или "1 245 чел." не исправляем сами.
    # Такие случаи полезно увидеть при контроле качества данных.
    return "text", None


# ---------------------------------------------------------------------------
# Яндекс Диск: публичная ссылка -> локальная папка
# ---------------------------------------------------------------------------


def is_web_url(value: str | Path) -> bool:
    """Проверить, является ли входное значение HTTP/HTTPS-ссылкой."""
    text = str(value).lower()
    return text.startswith("http://") or text.startswith("https://")


def safe_extract_zip(zip_path: Path, target_dir: Path) -> None:
    """Безопасно распаковать ZIP и не позволить выйти за target_dir."""
    target_dir = target_dir.resolve()

    with zipfile.ZipFile(zip_path) as archive:
        for member in archive.infolist():
            member_path = (target_dir / member.filename).resolve()

            if target_dir not in member_path.parents and member_path != target_dir:
                raise ValueError(
                    f"Небезопасный путь внутри ZIP: {member.filename}"
                )

        archive.extractall(target_dir)


def download_yandex_public_folder(
    public_url: str,
    target_dir: str | Path,
) -> Path:
    """Скачать публичную папку Яндекс Диска как ZIP и распаковать ее.

    Для публичной папки используется официальный endpoint
    ``public/resources/download``. Авторизация не требуется.

    Parameters
    ----------
    public_url:
        Публичная ссылка вида ``https://disk.yandex.ru/d/...``.
    target_dir:
        Папка, куда будут распакованы исходные отчеты.

    Returns
    -------
    pathlib.Path
        Путь к папке с распакованными файлами.
    """
    if requests is None:
        raise RuntimeError("Для загрузки Яндекс Диска установите requests")
    target_dir = Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    # Сначала просим API выдать временную прямую ссылку на скачивание.
    response = requests.get(
        YANDEX_DOWNLOAD_API,
        params={"public_key": public_url},
        timeout=60,
    )
    response.raise_for_status()

    download_url = response.json().get("href")

    if not download_url:
        raise RuntimeError("Яндекс Диск не вернул ссылку на скачивание")

    zip_path = target_dir / "yandex_folder.zip"

    # Скачиваем файл потоково, чтобы не держать весь ZIP в памяти.
    with requests.get(download_url, stream=True, timeout=300) as download:
        download.raise_for_status()

        with zip_path.open("wb") as output_file:
            for chunk in download.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    output_file.write(chunk)

    if not zipfile.is_zipfile(zip_path):
        raise RuntimeError(
            "Полученный файл не является ZIP. "
            "Проверьте публичную ссылку и разрешение на скачивание."
        )

    safe_extract_zip(zip_path, target_dir)
    zip_path.unlink(missing_ok=True)

    return target_dir


# ---------------------------------------------------------------------------
# Поиск исходных файлов
# ---------------------------------------------------------------------------


def find_source_files(input_path: str | Path) -> list[Path]:
    """Найти все поддерживаемые отчеты в файле или папке."""
    input_path = Path(input_path)

    if not input_path.exists():
        raise FileNotFoundError(f"Путь не найден: {input_path}")

    if input_path.is_file():
        if input_path.suffix.lower() not in SUPPORTED_SUFFIXES:
            raise ValueError(
                f"Неподдерживаемый формат: {input_path.suffix}"
            )
        return [input_path]

    files = [
        path
        for path in input_path.rglob("*")
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_SUFFIXES
        and not path.name.startswith("~$")
    ]

    return sorted(files, key=lambda path: path.name.lower())


# ---------------------------------------------------------------------------
# Определение года и формы
# ---------------------------------------------------------------------------


def detect_year_from_filename(path: Path) -> int | None:
    """Получить год из имени файла."""
    match = re.search(r"(?<!\d)((?:19|20)\d{2})(?!\d)", path.stem)
    return int(match.group(1)) if match else None


def detect_form_from_filename(path: Path) -> str | None:
    """Попытаться получить номер формы 10 или 36 из имени файла.

    Поддерживаем варианты:
    - ``10 2024.docx``;
    - ``2014 Форма 36.docx``;
    - ``Иркутская область ф.10 2020 год.xlsx``.
    """
    name = path.stem.lower().replace("ё", "е")

    patterns = [
        r"форма\s*№?\s*(10|36)(?!\d)",
        r"ф\.?\s*№?\s*(10|36)(?!\d)",
        r"(?<!\d)(10|36)(?!\d)",
    ]

    for pattern in patterns:
        match = re.search(pattern, name, flags=re.IGNORECASE)
        if match:
            return match.group(1)

    return None


def detect_form_from_text(text: str) -> str | None:
    """Получить номер формы из содержимого документа."""
    match = re.search(
        r"форма\s*№?\s*(10|36)(?!\d)",
        text,
        flags=re.IGNORECASE,
    )
    return match.group(1) if match else None


def detect_year_from_text(text: str) -> int | None:
    """Получить отчетный год из содержимого документа."""
    # Сначала ищем год рядом со словами "годовой" / "за ... год".
    patterns = [
        r"годов(?:ой|ая|ое)?[^0-9]{0,80}((?:19|20)\d{2})",
        r"за[^0-9]{0,40}((?:19|20)\d{2})[^0-9]{0,20}год",
    ]

    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            return int(match.group(1))

    match = re.search(r"(?<!\d)((?:19|20)\d{2})(?!\d)", text)
    return int(match.group(1)) if match else None


# ---------------------------------------------------------------------------
# Универсальное представление документа
# ---------------------------------------------------------------------------


def normalize_matrix(matrix: list[list[Any]]) -> list[list[str]]:
    """Очистить матрицу и сделать все строки одинаковой ширины."""
    if not matrix:
        return []

    cleaned = [[clean_text(value) for value in row] for row in matrix]
    width = max((len(row) for row in cleaned), default=0)

    if width == 0:
        return []

    normalized = [row + [""] * (width - len(row)) for row in cleaned]

    # Полностью пустые строки сверху и снизу мешают поиску шапки.
    while normalized and not any(normalized[0]):
        normalized.pop(0)

    while normalized and not any(normalized[-1]):
        normalized.pop()

    return normalized


def matrix_to_text(matrix: list[list[str]], max_rows: int = 40) -> str:
    """Собрать текстовую выборку из первых строк матрицы."""
    rows = matrix[:max_rows]
    return " ".join(cell for row in rows for cell in row if cell)


def find_table_codes(text: str) -> list[str]:
    """Найти коды статистических таблиц вида ``(2000)``."""
    return re.findall(r"\((\d{4})\)", clean_text(text))


def find_table_code_in_matrix(matrix: list[list[str]]) -> str | None:
    """Найти код таблицы в верхней части матрицы."""
    for row in matrix[:15]:
        for cell in row:
            codes = find_table_codes(cell)
            if codes:
                return codes[0]

    return None


def extract_title_after_code(text: str, table_code: str) -> str:
    """Получить содержательный заголовок после кода таблицы."""
    text = clean_text(text)
    text = re.sub(
        rf".*?\({re.escape(table_code)}\)\s*",
        "",
        text,
        count=1,
    )
    text = text.strip(" .,:;-—")

    lowered = text.lower()

    if lowered.startswith("продолжение"):
        return ""

    if lowered.startswith("код по океи"):
        return ""

    return text


def extract_title_from_matrix(
    matrix: list[list[str]],
    table_code: str,
) -> str:
    """Попытаться получить название таблицы из первых строк матрицы."""
    for row in matrix[:12]:
        row_text = " ".join(cell for cell in row if cell)

        if f"({table_code})" in row_text:
            title = extract_title_after_code(row_text, table_code)
            if title:
                return title

    return ""


# ---------------------------------------------------------------------------
# DOC/DOCX -> блоки текста и таблиц
# ---------------------------------------------------------------------------


def iter_docx_blocks(
    document: DocumentType,
) -> Iterator[tuple[str, str | list[list[str]]]]:
    """Перебирать абзацы и таблицы DOCX в реальном порядке документа."""
    for child in document.element.body.iterchildren():
        tag = child.tag.split("}")[-1]

        if tag == "p":
            paragraph = Paragraph(child, document)
            text = clean_text(paragraph.text)

            if text:
                yield "text", text

        elif tag == "tbl":
            table = Table(child, document)
            matrix = normalize_matrix(
                [[cell.text for cell in row.cells] for row in table.rows]
            )

            if matrix:
                yield "table", matrix


def convert_doc_to_docx(doc_path: Path, output_dir: Path) -> Path:
    """Преобразовать старый ``.doc`` в ``.docx`` через LibreOffice."""
    executable = shutil.which("libreoffice") or shutil.which("soffice")

    if executable is None:
        raise RuntimeError(
            "Для файлов .doc нужен LibreOffice. "
            "Установите LibreOffice и повторите запуск."
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    command = [
        executable,
        "--headless",
        "--convert-to",
        "docx",
        "--outdir",
        str(output_dir),
        str(doc_path),
    ]

    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )

    converted_path = output_dir / f"{doc_path.stem}.docx"

    if result.returncode != 0 or not converted_path.exists():
        raise RuntimeError(
            "LibreOffice не смог преобразовать DOC в DOCX.\n"
            f"stdout: {result.stdout}\n"
            f"stderr: {result.stderr}"
        )

    return converted_path


def extract_docx_blocks(path: Path) -> list[tuple[str, Any]]:
    """Прочитать DOCX и вернуть универсальный список блоков."""
    document = Document(path)
    return list(iter_docx_blocks(document))


# ---------------------------------------------------------------------------
# Excel -> матрицы
# ---------------------------------------------------------------------------


def dataframe_to_matrix(dataframe: pd.DataFrame) -> list[list[str]]:
    """Преобразовать Excel-лист pandas DataFrame в текстовую матрицу."""
    return normalize_matrix(dataframe.values.tolist())


def split_matrix_by_table_codes(
    matrix: list[list[str]],
) -> list[list[list[str]]]:
    """Разбить Excel-лист на отдельные таблицы по строкам с ``(NNNN)``.

    В некоторых файлах одна статистическая таблица занимает отдельный лист,
    а в некоторых на одном листе расположено несколько таблиц. Поэтому перед
    разбором ищем строки, где начинается новый код таблицы.
    """
    if not matrix:
        return []

    code_rows: list[int] = []

    for index, row in enumerate(matrix):
        row_text = " ".join(cell for cell in row if cell)
        if find_table_codes(row_text):
            code_rows.append(index)

    if not code_rows:
        return [matrix]

    segments: list[list[list[str]]] = []

    for position, start in enumerate(code_rows):
        end = (
            code_rows[position + 1]
            if position + 1 < len(code_rows)
            else len(matrix)
        )

        # Добавляем несколько строк перед кодом: там иногда находится название
        # таблицы или единица измерения.
        segment_start = max(0, start - 3)
        segment = normalize_matrix(matrix[segment_start:end])

        if segment:
            segments.append(segment)

    return segments


def extract_excel_blocks(path: Path) -> list[tuple[str, Any]]:
    """Прочитать XLSX/XLS и вернуть листы как универсальные таблицы."""
    try:
        excel_input = path
        if path.suffix.lower() == ".xlsx":
            # Некоторые экспорты МИАЦ содержат пустые поля pageMargins.
            # Убираем только некорректные параметры печати в памяти;
            # исходный файл, ячейки, формулы и значения не меняются.
            buffer = BytesIO()
            changed = False
            with zipfile.ZipFile(path) as source, zipfile.ZipFile(
                buffer, "w", zipfile.ZIP_DEFLATED
            ) as target:
                for item in source.infolist():
                    data = source.read(item.filename)
                    if item.filename.startswith("xl/worksheets/") and item.filename.endswith(".xml"):
                        root = ElementTree.fromstring(data)
                        ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
                        for margin in list(root.findall(f"{ns}pageMargins")):
                            if any(value == "" for value in margin.attrib.values()):
                                root.remove(margin)
                                data = ElementTree.tostring(root)
                                changed = True
                    target.writestr(item, data)
            if changed:
                buffer.seek(0)
                excel_input = buffer
        sheets = pd.read_excel(
            excel_input,
            sheet_name=None,
            header=None,
            dtype=object,
        )
    except ImportError as error:
        raise RuntimeError(
            "Не хватает библиотеки для чтения Excel. "
            "Для .xlsx нужен openpyxl, для .xls — xlrd."
        ) from error

    blocks: list[tuple[str, Any]] = []

    for sheet_name, dataframe in sheets.items():
        matrix = dataframe_to_matrix(dataframe)

        if not matrix:
            continue

        # Имя листа тоже может содержать код таблицы.
        sheet_code = re.search(r"__(\d{4})$", str(sheet_name))
        if sheet_code:
            blocks.append(("text", f"({sheet_code.group(1)}) {matrix[0][0]}"))
        else:
            blocks.append(("text", f"Лист Excel: {sheet_name}"))

        # Апостроф в номерах граф — служебная разметка Excel, не данные.
        for row in matrix[:25]:
            values = [value for value in row if value]
            if len(values) >= 2 and all(re.fullmatch(r"'?\d{1,2}", value) for value in values):
                row[:] = [value.lstrip("'") for value in row]
                break

        for segment in split_matrix_by_table_codes(matrix):
            blocks.append(("table", segment))

    return blocks


# ---------------------------------------------------------------------------
# PDF -> текст и таблицы
# ---------------------------------------------------------------------------


def extract_pdf_tables(page: pdfplumber.page.Page) -> list[list[list[str]]]:
    """Извлечь таблицы с PDF-страницы двумя простыми стратегиями.

    Сначала используем линии таблиц. Если это не сработало, просим pdfplumber
    восстановить границы по расположению текста.
    """
    settings_variants = [
        {
            "vertical_strategy": "lines",
            "horizontal_strategy": "lines",
            "snap_tolerance": 4,
            "join_tolerance": 4,
            "intersection_tolerance": 5,
        },
        {
            "vertical_strategy": "text",
            "horizontal_strategy": "text",
            "min_words_vertical": 2,
            "min_words_horizontal": 1,
            "text_x_tolerance": 2,
            "text_y_tolerance": 3,
        },
    ]

    for settings in settings_variants:
        tables = page.extract_tables(table_settings=settings) or []
        cleaned_tables = [normalize_matrix(table) for table in tables]
        cleaned_tables = [table for table in cleaned_tables if table]

        if cleaned_tables:
            return cleaned_tables

    return []


def words_to_matrix(page: pdfplumber.page.Page) -> list[list[str]]:
    """Собрать грубую матрицу из слов PDF, если таблица не распозналась.

    Это резервный вариант для PDF с текстовым слоем. Слова группируются по
    визуальным строкам, а большие горизонтальные промежутки считаются границей
    между ячейками.
    """
    words = page.extract_words(
        x_tolerance=2,
        y_tolerance=3,
        keep_blank_chars=False,
    )

    if not words:
        return []

    # Группируем слова по близкой координате top.
    visual_rows: list[list[dict[str, Any]]] = []

    for word in sorted(words, key=lambda item: (item["top"], item["x0"])):
        if not visual_rows:
            visual_rows.append([word])
            continue

        previous_top = visual_rows[-1][0]["top"]

        if abs(word["top"] - previous_top) <= 4:
            visual_rows[-1].append(word)
        else:
            visual_rows.append([word])

    matrix: list[list[str]] = []

    for visual_row in visual_rows:
        visual_row = sorted(visual_row, key=lambda item: item["x0"])
        cells: list[str] = []
        current_words: list[str] = []
        previous_x1: float | None = None

        for word in visual_row:
            # Большой разрыв между словами трактуем как новую ячейку.
            if previous_x1 is not None and word["x0"] - previous_x1 > 18:
                cells.append(" ".join(current_words))
                current_words = []

            current_words.append(word["text"])
            previous_x1 = word["x1"]

        if current_words:
            cells.append(" ".join(current_words))

        if cells:
            matrix.append(cells)

    return normalize_matrix(matrix)


def group_nearby_coordinates(coordinates: np.ndarray) -> list[int]:
    """Склеить соседние пиксели одной линии в одну координату."""
    groups: list[list[int]] = []

    for coordinate in coordinates:
        coordinate = int(coordinate)

        if not groups or coordinate > groups[-1][-1] + 1:
            groups.append([coordinate])
        else:
            groups[-1].append(coordinate)

    return [
        int(round(sum(group) / len(group)))
        for group in groups
    ]


def ocr_image_to_text(image: Any) -> str:
    """Распознать обычный текст со страницы-изображения."""
    if pytesseract is None:
        raise RuntimeError("Для OCR установите pytesseract и opencv-python-headless")
    try:
        text = pytesseract.image_to_string(
            image,
            lang="rus+eng",
            config="--psm 6",
        )
    except pytesseract.TesseractError:
        # Если русского языкового пакета нет, используем язык по умолчанию.
        text = pytesseract.image_to_string(image, config="--psm 6")

    return clean_text(text)


def ocr_grid_to_matrix(image: Any) -> list[list[str]]:
    """Распознать таблицу на скане по ее горизонтальным и вертикальным линиям.

    Это резерв для старых PDF-сканов. Алгоритм специально оставлен простым:
    1. превращаем страницу в черно-белое изображение;
    2. отдельно выделяем горизонтальные и вертикальные линии;
    3. получаем координаты сетки;
    4. OCR запускаем отдельно для каждой клетки.

    Такой подход лучше обычного OCR всей страницы, потому что цифры не
    смешиваются с соседними графами статистической формы.
    """
    if cv2 is None or pytesseract is None:
        raise RuntimeError("Для OCR установите pytesseract и opencv-python-headless")
    image_array = np.array(image.convert("RGB"))
    gray = cv2.cvtColor(image_array, cv2.COLOR_RGB2GRAY)
    height, width = gray.shape

    # Инвертированное бинарное изображение: текст/линии становятся белыми.
    binary = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
    )[1]

    # Длинное горизонтальное ядро оставляет в основном линии таблицы.
    horizontal_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (max(20, width // 30), 1),
    )
    horizontal = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        horizontal_kernel,
    )

    # Аналогично выделяем вертикальные линии.
    vertical_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (1, max(20, height // 30)),
    )
    vertical = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        vertical_kernel,
    )

    # Линия должна занимать заметную часть страницы. Это отсеивает буквы,
    # рамки отдельных символов и мелкие артефакты сканирования.
    vertical_profile = (vertical > 0).sum(axis=0)
    horizontal_profile = (horizontal > 0).sum(axis=1)

    x_coordinates = group_nearby_coordinates(
        np.where(vertical_profile > height * 0.08)[0]
    )
    y_coordinates = group_nearby_coordinates(
        np.where(horizontal_profile > width * 0.08)[0]
    )

    # Для статистической таблицы нужна хотя бы небольшая сетка.
    if len(x_coordinates) < 4 or len(y_coordinates) < 3:
        return []

    matrix: list[list[str]] = []

    for y_index in range(len(y_coordinates) - 1):
        row: list[str] = []
        y1 = y_coordinates[y_index]
        y2 = y_coordinates[y_index + 1]

        # Слишком низкие полосы часто являются двойной линией, а не ячейкой.
        if y2 - y1 < 10:
            continue

        for x_index in range(len(x_coordinates) - 1):
            x1 = x_coordinates[x_index]
            x2 = x_coordinates[x_index + 1]

            if x2 - x1 < 10:
                row.append("")
                continue

            # Несколько пикселей отступа убирают рамку клетки из OCR.
            cell_image = image.crop(
                (x1 + 2, y1 + 2, x2 - 2, y2 - 2)
            )

            try:
                text = pytesseract.image_to_string(
                    cell_image,
                    lang="rus+eng",
                    config="--psm 6",
                )
            except pytesseract.TesseractError:
                text = pytesseract.image_to_string(
                    cell_image,
                    config="--psm 6",
                )

            row.append(clean_text(text))

        if any(row):
            matrix.append(row)

    return normalize_matrix(matrix)


def ocr_page_to_line_matrix(image: Any) -> list[list[str]]:
    """Собрать строки OCR по координатам слов, если сетка не нашлась."""
    if pytesseract is None:
        raise RuntimeError("Для OCR установите pytesseract и opencv-python-headless")
    try:
        data = pytesseract.image_to_data(
            image,
            lang="rus+eng",
            output_type=Output.DATAFRAME,
            config="--psm 6",
        )
    except pytesseract.TesseractError:
        data = pytesseract.image_to_data(
            image,
            output_type=Output.DATAFRAME,
            config="--psm 6",
        )

    if data.empty:
        return []

    data = data.loc[data["text"].notna()].copy()
    data["text"] = data["text"].map(clean_text)
    data = data.loc[data["text"] != ""]

    if data.empty:
        return []

    matrix: list[list[str]] = []
    group_columns = ["block_num", "par_num", "line_num"]

    for _, line in data.groupby(group_columns, sort=False):
        line = line.sort_values("left")
        cells: list[str] = []
        current_words: list[str] = []
        previous_right: float | None = None

        for _, word in line.iterrows():
            left = float(word["left"])
            right = left + float(word["width"])

            if previous_right is not None and left - previous_right > 45:
                cells.append(" ".join(current_words))
                current_words = []

            current_words.append(clean_text(word["text"]))
            previous_right = right

        if current_words:
            cells.append(" ".join(current_words))

        if cells:
            matrix.append(cells)

    return normalize_matrix(matrix)

def extract_pdf_blocks(path: Path) -> list[tuple[str, Any]]:
    """Прочитать PDF и вернуть текстовые блоки и найденные таблицы."""
    blocks: list[tuple[str, Any]] = []
    ocr_pages = 0

    with pdfplumber.open(path) as pdf:
        for page_number, page in enumerate(pdf.pages, start=1):
            text = clean_text(page.extract_text() or "")

            if text:
                blocks.append(("text", text))

            tables = extract_pdf_tables(page)

            if tables:
                for table in tables:
                    blocks.append(("table", table))
                continue

            # Если pdfplumber не нашел таблицу, но в PDF есть текстовый слой,
            # пытаемся восстановить строки по координатам слов.
            fallback_matrix = words_to_matrix(page)

            if fallback_matrix:
                blocks.append(("table", fallback_matrix))
                continue

            # Последний вариант — OCR для настоящего скана без текстового слоя.
            # OCR не запускается без необходимости, потому что он существенно
            # медленнее обычного извлечения.
            if not text:
                print(f"[OCR] {path.name}, страница {page_number}")
                image = page.to_image(resolution=250).original
                ocr_text = ocr_image_to_text(image)
                ocr_matrix = ocr_grid_to_matrix(image)

                # Если у скана нет явной сетки, оставляем резервный вариант
                # с группировкой OCR-слов по визуальным строкам.
                if not ocr_matrix:
                    ocr_matrix = ocr_page_to_line_matrix(image)

                if ocr_text:
                    blocks.append(("text", ocr_text))

                if ocr_matrix:
                    ocr_pages += 1
                    blocks.append(("table", ocr_matrix))

    if not blocks or not any(
        block_type == "table" for block_type, _ in blocks
    ):
        raise RuntimeError(
            "Из PDF не удалось получить таблицы даже после резервного OCR. "
            "Проверьте качество скана вручную."
        )

    if ocr_pages:
        print(f"[OCR] {path.name}: распознано страниц: {ocr_pages}")

    return blocks


# ---------------------------------------------------------------------------
# Получение текстовой выборки для определения формы и года
# ---------------------------------------------------------------------------


def blocks_to_text_sample(
    blocks: list[tuple[str, Any]],
    max_blocks: int = 12,
) -> str:
    """Собрать небольшой текстовый фрагмент из первых блоков документа."""
    parts: list[str] = []

    for block_type, payload in blocks[:max_blocks]:
        if block_type == "text":
            parts.append(clean_text(payload))
        else:
            parts.append(matrix_to_text(payload, max_rows=20))

    return " ".join(part for part in parts if part)


def get_metadata(
    source_path: Path,
    blocks: list[tuple[str, Any]],
    region: str,
) -> dict[str, Any]:
    """Определить общие метаданные одного отчета."""
    sample = blocks_to_text_sample(blocks)

    form_number = detect_form_from_filename(source_path)
    year = detect_year_from_filename(source_path)

    # Если имя файла не помогло, используем содержимое отчета.
    if form_number is None:
        form_number = detect_form_from_text(sample)

    if year is None:
        year = detect_year_from_text(sample)

    if form_number not in {"10", "36"}:
        raise ValueError(
            "Не удалось надежно определить форму 10 или 36 "
            f"для файла {source_path.name}"
        )

    if year is None:
        raise ValueError(
            f"Не удалось определить отчетный год: {source_path.name}"
        )

    return {
        "source_file": source_path.name,
        "source_format": source_path.suffix.lower().lstrip("."),
        "region": region,
        "form_number": form_number,
        "year": year,
        "period": str(year),
    }


# ---------------------------------------------------------------------------
# Разбор статистической матрицы
# ---------------------------------------------------------------------------


def find_column_number_row(matrix: list[list[str]]) -> int | None:
    """Найти строку с номерами граф: ``1 2 3 4 ...``."""
    # В разных годах шапка может быть высокой, поэтому смотрим первые 25 строк.
    for row_index, row in enumerate(matrix[:25]):
        non_empty = [value for value in row if value]

        if len(non_empty) < 2:
            continue

        numeric_cells = sum(
            bool(re.fullmatch(r"\d{1,2}", value))
            for value in non_empty
        )

        # Большая часть непустых клеток должна быть номерами граф.
        if numeric_cells >= 2 and numeric_cells / len(non_empty) >= 0.65:
            return row_index

    return None


def build_header_path(
    matrix: list[list[str]],
    number_row: int,
    column_index: int,
) -> str:
    """Собрать многоуровневое название показателя для одной графы."""
    parts: list[str] = []

    for row_index in range(number_row):
        if column_index >= len(matrix[row_index]):
            continue

        value = matrix[row_index][column_index]

        if not value:
            continue

        # Объединенные ячейки Word/Excel часто дублируют один текст.
        if not parts or value != parts[-1]:
            parts.append(value)

    return " | ".join(parts)


def detect_dimension_columns(
    matrix: list[list[str]],
    number_row: int,
) -> dict[str, int | None]:
    """Найти колонки названия, МКБ-10 и номера строки."""
    headers = [
        build_header_path(matrix, number_row, column).lower()
        for column in range(len(matrix[number_row]))
    ]

    entity_column: int | None = None
    icd_column: int | None = None
    row_number_column: int | None = None

    for column, header in enumerate(headers):
        if "наименование" in header and entity_column is None:
            entity_column = column

        if "мкб" in header and icd_column is None:
            icd_column = column

        if (
            ("№" in header or "номер" in header)
            and ("стр" in header or "строки" in header)
        ):
            row_number_column = column

    # В типовых формах первые три графы — название, МКБ и № строки.
    # Этот fallback нужен, если заголовок частично потерялся при PDF-парсинге.
    column_numbers = matrix[number_row]

    if row_number_column is None:
        first_numbers = [
            value
            for value in column_numbers[:4]
            if re.fullmatch(r"\d{1,2}", value or "")
        ]
        first_headers = " ".join(headers[:3])

        # Fallback используем только если шапка действительно похожа на
        # нозологическую таблицу. Иначе компактные таблицы 2120/2150 и т. п.
        # ошибочно приняли бы третью графу за "№ строки".
        if (
            first_numbers[:3] == ["1", "2", "3"]
            and "наименование" in first_headers
            and "мкб" in first_headers
        ):
            row_number_column = 2

    if entity_column is None and row_number_column is not None:
        entity_column = 0

    if icd_column is None and row_number_column is not None:
        if row_number_column >= 2:
            icd_column = 1

    return {
        "entity_column": entity_column,
        "icd_column": icd_column,
        "row_number_column": row_number_column,
    }


def make_record(
    *,
    metadata: dict[str, Any],
    table_code: str,
    table_title: str,
    entity_name: str,
    icd10: str,
    row_number: str,
    column_number: str,
    metric_name: str,
    value_raw: str,
) -> dict[str, Any]:
    """Собрать одну строку длинного датасета."""
    value_status, value_num = parse_value(value_raw)

    return {
        **metadata,
        "table_code": table_code,
        "table_title": table_title,
        "entity_name": clean_text(entity_name),
        "icd10": clean_text(icd10),
        "row_number": clean_text(row_number),
        "column_number": clean_text(column_number),
        "metric_name": clean_text(metric_name),
        "value_raw": clean_text(value_raw),
        "value_num": value_num,
        "value_status": value_status,
    }


def parse_structured_matrix(
    matrix: list[list[str]],
    *,
    metadata: dict[str, Any],
    table_code: str,
    table_title: str,
) -> list[dict[str, Any]]:
    """Разобрать обычную таблицу со строками и номерами граф."""
    matrix = normalize_matrix(matrix)

    if not matrix:
        return []

    number_row = find_column_number_row(matrix)

    if number_row is None:
        return []

    dimensions = detect_dimension_columns(matrix, number_row)
    entity_column = dimensions["entity_column"]
    icd_column = dimensions["icd_column"]
    row_number_column = dimensions["row_number_column"]

    column_numbers = matrix[number_row]
    column_headers = [
        build_header_path(matrix, number_row, column)
        for column in range(len(column_numbers))
    ]

    # В больших нозологических таблицах есть отдельная графа "№ строки".
    # В небольших сводных таблицах ее нет: строка с номерами 1, 2, 3...
    # сразу описывает показатели. Оба варианта встречаются в форме 36.
    if row_number_column is not None:
        metric_columns = range(row_number_column + 1, len(column_numbers))
    else:
        metric_columns = range(len(column_numbers))

    records: list[dict[str, Any]] = []

    for source_row in range(number_row + 1, len(matrix)):
        row = matrix[source_row]

        if not any(row):
            continue

        if row_number_column is not None:
            row_number = row[row_number_column].rstrip(";").lstrip("'").strip()

            # Строки "в том числе:" и похожие подзаголовки не имеют № строки.
            if not row_number:
                continue

            # Номер строки формы обычно целый. Если PDF распознал в этой
            # колонке обычный текст, это не строка данных.
            if not re.fullmatch(r"\d{1,3}", row_number):
                continue
        else:
            # Для компактной сводной таблицы создаем технический номер строки
            # только внутри таблицы. Обычно фактическая строка данных одна.
            row_number = str(source_row - number_row)

        entity_name = row[entity_column] if entity_column is not None else ""
        icd10 = row[icd_column] if icd_column is not None else ""

        for column in metric_columns:
            if column >= len(row):
                continue

            column_number = column_numbers[column]

            # Если номер графы потерялся, используем позицию колонки.
            if not column_number:
                column_number = str(column + 1)

            metric_name = column_headers[column]

            if not metric_name:
                metric_name = f"Графа {column_number}"

            records.append(
                make_record(
                    metadata=metadata,
                    table_code=table_code,
                    table_title=table_title,
                    entity_name=entity_name,
                    icd10=icd10,
                    row_number=row_number,
                    column_number=column_number,
                    metric_name=metric_name,
                    value_raw=row[column],
                )
            )

    return records


# ---------------------------------------------------------------------------
# Небольшие таблицы без обычной строки данных
# ---------------------------------------------------------------------------


def compact_metric_match(text: str, table_code: str) -> tuple[str, str] | None:
    """Распознать фрагмент вида ``показатель 1``."""
    text = clean_text(text)

    if not text:
        return None

    text = re.sub(
        rf"^\s*\({re.escape(table_code)}\)\s*",
        "",
        text,
    )

    match = re.match(
        r"^(?P<name>.*[A-Za-zА-Яа-яЁё\)])\s+"
        r"(?P<row>\d{1,3})\s*$",
        text,
    )

    if not match:
        return None

    metric_name = match.group("name").strip(" ,.;:-—")
    row_number = match.group("row")

    if not metric_name:
        return None

    return metric_name, row_number


def is_compact_value(text: str) -> bool:
    """Проверить, похоже ли содержимое на значение показателя."""
    text = clean_text(text)

    if text.upper() in {"X", "Х"}:
        return True

    normalized = text.replace(" ", "").replace(",", ".")
    return bool(re.fullmatch(r"[-+]?\d+(?:\.\d+)?", normalized))


def parse_compact_matrix(
    matrix: list[list[str]],
    *,
    metadata: dict[str, Any],
    table_code: str,
    table_title: str,
) -> list[dict[str, Any]]:
    """Разобрать небольшую таблицу с парами ``показатель -> значение``."""
    cells = [cell for row in matrix for cell in row if cell]
    records: list[dict[str, Any]] = []
    pending_metric: tuple[str, str] | None = None

    for text in cells:
        metric = compact_metric_match(text, table_code)

        if metric:
            pending_metric = metric
            continue

        if pending_metric is None:
            continue

        if is_compact_value(text):
            metric_name, row_number = pending_metric

            records.append(
                make_record(
                    metadata=metadata,
                    table_code=table_code,
                    table_title=table_title,
                    entity_name="",
                    icd10="",
                    row_number=row_number,
                    column_number="1",
                    metric_name=metric_name,
                    value_raw=text,
                )
            )
            pending_metric = None

    return records


# ---------------------------------------------------------------------------
# Универсальные блоки -> аналитические записи
# ---------------------------------------------------------------------------


def parse_blocks(
    blocks: list[tuple[str, Any]],
    metadata: dict[str, Any],
) -> list[dict[str, Any]]:
    """Разобрать последовательность текста и таблиц одного отчета."""
    records: list[dict[str, Any]] = []
    current_code: str | None = None
    current_title = ""
    recent_text: deque[str] = deque(maxlen=4)

    for block_type, payload in blocks:
        if block_type == "text":
            text = clean_text(payload)

            if not text:
                continue

            codes = find_table_codes(text)

            if codes:
                # Обычно один текстовый блок относится к одной таблице.
                # Если кодов несколько, собственный код внутри матрицы ниже
                # все равно имеет приоритет.
                current_code = codes[0]
                title = extract_title_after_code(text, current_code)

                if title:
                    current_title = title
                elif recent_text:
                    current_title = " ".join(recent_text)

            recent_text.append(text)
            continue

        matrix = normalize_matrix(payload)

        if not matrix:
            continue

        own_code = find_table_code_in_matrix(matrix)
        table_code = own_code or current_code

        # Служебные таблицы без статистического кода нам не нужны.
        if table_code is None:
            continue

        matrix_title = extract_title_from_matrix(matrix, table_code)
        table_title = matrix_title or current_title or f"Таблица {table_code}"

        table_records = parse_structured_matrix(
            matrix,
            metadata=metadata,
            table_code=table_code,
            table_title=table_title,
        )

        if not table_records:
            table_records = parse_compact_matrix(
                matrix,
                metadata=metadata,
                table_code=table_code,
                table_title=table_title,
            )

        records.extend(table_records)

        if own_code:
            current_code = own_code

    if not records:
        raise ValueError("Не удалось извлечь ни одного аналитического показателя")

    return records


# ---------------------------------------------------------------------------
# Один файл -> аналитические записи
# ---------------------------------------------------------------------------


def extract_blocks_from_file(
    source_path: Path,
    conversion_dir: Path,
) -> list[tuple[str, Any]]:
    """Выбрать подходящий обработчик для формата файла."""
    suffix = source_path.suffix.lower()

    if suffix == ".docx":
        return extract_docx_blocks(source_path)

    if suffix == ".doc":
        converted_path = convert_doc_to_docx(source_path, conversion_dir)
        return extract_docx_blocks(converted_path)

    if suffix in {".xlsx", ".xls"}:
        return extract_excel_blocks(source_path)

    if suffix == ".pdf":
        return extract_pdf_blocks(source_path)

    raise ValueError(f"Неподдерживаемый формат: {suffix}")


def parse_file(
    source_path: str | Path,
    region: str = DEFAULT_REGION,
    conversion_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Разобрать один отчет независимо от его формата."""
    source_path = Path(source_path)

    if conversion_dir is None:
        conversion_dir = source_path.parent / "_converted"

    conversion_dir = Path(conversion_dir)
    blocks = extract_blocks_from_file(source_path, conversion_dir)
    metadata = get_metadata(source_path, blocks, region)

    return parse_blocks(blocks, metadata)


# ---------------------------------------------------------------------------
# Все файлы -> единый DataFrame
# ---------------------------------------------------------------------------


def records_to_dataframe(records: list[dict[str, Any]]) -> pd.DataFrame:
    """Очистить и отсортировать общий длинный DataFrame."""
    dataframe = pd.DataFrame(records)

    if dataframe.empty:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    # Пустые клетки не несут аналитической информации.
    dataframe = dataframe.loc[
        dataframe["value_status"] != "missing"
    ].copy()

    # Одна ячейка может извлекаться дважды (таблицы-продолжения с теми же
    # номерами строки и графы). Ключ включает metric_name, чтобы различать
    # разные показатели. Дубли отбрасываются с предупреждением, без падения.
    key_columns = [
        "source_file",
        "table_code",
        "row_number",
        "column_number",
        "metric_name",
    ]
    duplicates = dataframe.duplicated(key_columns, keep=False)

    if duplicates.any():
        before = len(dataframe)
        dataframe = dataframe.drop_duplicates(subset=key_columns, keep="first")
        print(
            f"[WARN] Отброшено {before - len(dataframe)} дублей "
            "аналитических ключей (сохранено первое вхождение)."
        )

    # Для правильной сортировки номера формы/таблицы/строки переводим
    # во временные числовые колонки. В итоговый CSV они не попадут.
    dataframe["_form_sort"] = pd.to_numeric(
        dataframe["form_number"], errors="coerce"
    )
    dataframe["_table_sort"] = pd.to_numeric(
        dataframe["table_code"], errors="coerce"
    )
    dataframe["_row_sort"] = pd.to_numeric(
        dataframe["row_number"], errors="coerce"
    )
    dataframe["_col_sort"] = pd.to_numeric(
        dataframe["column_number"], errors="coerce"
    )

    dataframe = dataframe.sort_values(
        [
            "year",
            "_form_sort",
            "_table_sort",
            "_row_sort",
            "_col_sort",
            "source_file",
        ],
        kind="stable",
    )

    dataframe = dataframe.reindex(columns=OUTPUT_COLUMNS)
    return dataframe.reset_index(drop=True)


def parse_reports(
    input_path: str | Path,
    region: str = DEFAULT_REGION,
    strict: bool = True,
) -> tuple[pd.DataFrame, list[str]]:
    """Разобрать все отчеты в папке и объединить их.

    Parameters
    ----------
    input_path:
        Папка или один отчет.
    region:
        Регион, который будет записан в итоговый датасет.
    strict:
        Если ``True``, при ошибке хотя бы в одном файле итог не создается.
        Это безопасный режим для боевой загрузки: мы не хотим получить
        молча неполный датасет.
    """
    files = find_source_files(input_path)

    if not files:
        raise FileNotFoundError("Не найдено ни одного поддерживаемого отчета")

    all_records: list[dict[str, Any]] = []
    errors: list[str] = []

    with tempfile.TemporaryDirectory(prefix="psychiatry_convert_") as temp_dir:
        conversion_dir = Path(temp_dir)

        for source_path in files:
            try:
                file_records = parse_file(
                    source_path,
                    region=region,
                    conversion_dir=conversion_dir,
                )
                all_records.extend(file_records)
                print(
                    f"[OK] {source_path.name}: "
                    f"извлечено {len(file_records)} значений до очистки"
                )
            except Exception as error:  # noqa: BLE001
                message = f"{source_path.name}: {error}"
                errors.append(message)
                print(f"[ERROR] {message}")

    if errors and strict:
        error_text = "\n".join(f"- {message}" for message in errors)
        raise RuntimeError(
            "Не все файлы удалось обработать. "
            "Итоговый CSV не создаем, чтобы не получить неполные данные.\n"
            f"{error_text}"
        )

    dataframe = records_to_dataframe(all_records)
    return dataframe, errors


# ---------------------------------------------------------------------------
# Сохранение и контроль результата
# ---------------------------------------------------------------------------


def save_csv(
    dataframe: pd.DataFrame,
    output_path: str | Path = DEFAULT_OUTPUT,
) -> Path:
    """Сохранить длинный DataFrame в CSV с UTF-8 BOM."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    dataframe.to_csv(output_path, index=False, encoding="utf-8-sig")
    return output_path


def print_summary(
    dataframe: pd.DataFrame,
    output_path: Path,
    errors: list[str],
) -> None:
    """Напечатать короткую контрольную сводку после обработки."""
    print("\nГотово.")
    print(f"CSV: {output_path}")
    print(f"Строк в long-датасете: {len(dataframe)}")
    print(f"Файлов в результате: {dataframe['source_file'].nunique()}")

    if not dataframe.empty:
        print("\nСтрок по годам и формам:")
        summary = (
            dataframe.groupby(["year", "form_number"])
            .size()
            .rename("rows")
            .reset_index()
        )
        print(summary.to_string(index=False))

    text_values = dataframe.loc[
        dataframe["value_status"] == "text",
        ["source_file", "table_code", "row_number", "value_raw"],
    ]

    if not text_values.empty:
        print("\nПроверьте значения, которые не удалось сделать числом:")
        print(text_values.head(30).to_string(index=False))

    if errors:
        print("\nФайлы с ошибками:")
        for error in errors:
            print(f"- {error}")


# ---------------------------------------------------------------------------
# Командная строка
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    """Создать аргументы командной строки."""
    parser = argparse.ArgumentParser(
        description=(
            "Скачать/прочитать формы 10 и 36, привести таблицы к long-виду "
            "и сохранить общий CSV"
        )
    )
    parser.add_argument(
        "input_source",
        help=(
            "Публичная ссылка Яндекс Диска, локальная папка "
            "или отдельный файл"
        ),
    )
    parser.add_argument(
        "--output",
        "-o",
        default=DEFAULT_OUTPUT,
        help=f"Итоговый CSV (по умолчанию: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--region",
        default=DEFAULT_REGION,
        help=f"Регион (по умолчанию: {DEFAULT_REGION})",
    )
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help=(
            "Разрешить сохранить частичный результат, если отдельные файлы "
            "не обработались. По умолчанию парсер останавливается."
        ),
    )
    return parser


def main() -> None:
    """Запустить полный pipeline из командной строки."""
    parser = build_arg_parser()
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="psychiatry_source_") as temp_dir:
        if is_web_url(args.input_source):
            print("Скачиваем публичную папку Яндекс Диска...")
            input_path = download_yandex_public_folder(
                args.input_source,
                Path(temp_dir) / "reports",
            )
        else:
            input_path = Path(args.input_source)

        # Ядро парсера: разобрать все отчёты в длинный формат. Возвращает
        # (DataFrame с 27 полями, список ошибок). Здесь НЕ применяются
        # корректировки сдвигов строк/граф — это делается в calculations/.
        dataframe, errors = parse_reports(
            input_path,
            region=args.region,
            strict=not args.allow_partial,
        )

        output_path = save_csv(dataframe, args.output)
        print_summary(dataframe, output_path, errors)


if __name__ == "__main__":
    main()
