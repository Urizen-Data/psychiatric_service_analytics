# -*- coding: utf-8 -*-
"""Общие утилиты: разбор формул, безопасный eval, регулярные выражения."""
import re

import numpy as np

CELL_RE = re.compile(r"форма\s*(\d+)\s*,\s*табл\.\s*(\d+)\s*,\s*(?:стр\.\s*(\d+)\s*,\s*)?гр\.\s*(\d+)")
POP_RE = re.compile(r"Среднегодовая численность[^*/]*")
IND_RE = re.compile(r"[Пп]оказатель\s*([\d.]+)")
PART_MARK = re.compile(r"^[А-Я]\)")


def split_parts(ftext):
    """Разбивает формулу на части «А) … Б) …»; если частей нет — возвращает целиком."""
    lines = [ln.strip() for ln in str(ftext).split("\n") if ln.strip()]
    parts = [ln for ln in lines if PART_MARK.match(ln)]
    return [PART_MARK.sub("", p).strip() for p in parts] if parts else [ftext]


def safe_eval(expr):
    """Безопасно вычисляет арифметическое выражение (убирает лишние скобки/символы)."""
    expr = str(expr).replace(",", ".")
    expr = re.sub(r"[^0-9+\-*/().]", " ", expr)
    expr = expr.replace(" ", "")
    out, stack = [], []
    for ch in expr:
        if ch == "(":
            stack.append(len(out))
            out.append(ch)
        elif ch == ")":
            if stack:
                stack.pop()
                out.append(ch)
        else:
            out.append(ch)
    for idx in reversed(stack):
        out.pop(idx)
    expr = "".join(out)
    try:
        return float(eval(expr))
    except Exception:
        return np.nan


def scale_of(part):
    """Масштаб из части формулы («*100000», «*10000», «*1000», «*100»)."""
    p = re.sub(r"\s+", "", str(part))
    for k in (100000, 10000, 1000, 100):
        if "*" + str(k) in p:
            return k
    return 1


def strip_scale(expr, scale):
    """Убирает множитель масштаба в конце выражения."""
    if scale != 1:
        expr = re.sub(r"\*\s*" + str(scale) + r"\s*%?\s*$", "", expr)
    return expr
