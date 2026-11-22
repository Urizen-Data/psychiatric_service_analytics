# -*- coding: utf-8 -*-
"""
Общие модели прогноза (для forecast_population / forecast_indicators / forecast_szz).

Только трендовые модели — плоское «последнее значение» намеренно исключено: на
коротких шумных рядах оно формально выигрывает по MAE, но даёт бесполезный
«ровный» прогноз, игнорирующий тренд.

Тренд оценивается по последним N годам, N подбирается по walk-forward из WINDOWS.
"""
import numpy as np
import pandas as pd

PHI = 0.9  # единый параметр: скорость реверсии к среднему + затухание тренда (10% в год)
REV_N = 10  # окно «типичного уровня» (медиана последних N лет) для реверсии к среднему
WINDOWS = [5, 6, 7, 8, None]  # None = весь ряд (мин. окно 5 лет: психиатрия инертна, короткие окна переобучаются)

MODEL_NAMES = {"linear": "линейный", "robust": "робастный"}


def _pts(years, values, n):
    """Последние n валидных точек (None = весь ряд)."""
    a = sorted((int(t), float(v)) for t, v in zip(years, values) if pd.notna(v))
    return a[-n:] if (n and len(a) > n) else a


def build_model(kind, n, reversion=True):
    """Функция прогноза (years, values, target) для пары (вид, окно).

    Единая интерпретируемая структура для обеих моделей — робастный тренд
    + реверсия к среднему + затухание:
      · наклон и стартовый уровень: «линейный» — OLS, «робастный» — Theil-Sen
        (медиана попарных наклонов); выбросы (COVID-2020, скачок 2025) НЕ
        исключаются, а гасятся медианой;
      · прогноз каждый год делает шаг по тренду и шаг к «типичному уровню»
        (медиана последних REV_N лет) — формализация инертности психиатрии;
      · старт — последнее фактическое значение (скачок/выброс учитывается,
        а реверсия плавно тянет его обратно к типичному уровню);
      · тренд затухает на PHI.
    """
    def fn(years, values, target):
        a = _pts(years, values, n)
        if len(a) < 2:
            return [np.nan] * len(target)
        xs = np.array([p[0] for p in a], dtype=float)
        ys = np.array([p[1] for p in a], dtype=float)
        # центрируем: z=0 на последнем году (для наклона); старт — последнее фактическое значение
        zs = xs - xs[-1]
        if kind == "robust":
            ss = [(ys[j] - ys[i]) / (zs[j] - zs[i])
                  for i in range(len(a)) for j in range(i + 1, len(a))]
            slope = float(np.median(ss))
        else:
            c = np.polyfit(zs, ys, 1)
            slope = float(c[0])
        level = float(ys[-1])  # старт от последнего факта — скачок (выброс) учитывается
        # «типичный уровень» — медиана последних REV_N лет полного ряда (устойчив к выбросам)
        full = sorted((int(t), float(v)) for t, v in zip(years, values) if pd.notna(v))
        L = float(np.median([v for _, v in full[-REV_N:]])) if len(full) >= 3 else level
        cur, tr = level, slope
        out = []
        for _ in target:
            if reversion:
                cur = cur + tr + (L - cur) * (1 - PHI)   # шаг по тренду + реверсия к среднему
            else:
                cur = cur + tr                           # шаг по тренду (без реверсии — для населения)
            out.append(float(cur))
            tr *= PHI                                     # затухание тренда
        return out

    return fn


def candidates():
    return [(kind, n) for kind in MODEL_NAMES for n in WINDOWS]


def label(key):
    kind, n = key
    w = "весь ряд" if n is None else f"{n} лет"
    return f"{MODEL_NAMES[kind]} ({w})"


def _walk_forward(years, values, horizon, reversion=True):
    """Walk-forward MAE по каждому кандидату. Возвращает {candidate: mae}."""
    pts = [(int(t), v) for t, v in zip(years, values) if pd.notna(v)]
    if len(pts) < 2:
        return {}
    data = dict(pts)
    ts = sorted(data)
    cands = candidates()
    err = {c: {h: [] for h in range(1, horizon + 1)} for c in cands}
    for S in ts:
        tr = [(t, data[t]) for t in ts if t <= S]
        te = [t for t in ts if S < t <= S + horizon]
        if len(tr) < 2 or not te:
            continue
        for c in cands:
            fc = build_model(*c, reversion=reversion)([x[0] for x in tr], [x[1] for x in tr], te)
            for h, ty in enumerate(te, 1):
                err[c][h].append(abs(fc[h - 1] - data[ty]))
    return {c: float(np.mean([np.mean(v) for v in hs.values() if v]))
            for c, hs in err.items() if any(hs[h] for h in hs)}


def _sigma(years, values, horizon, key, reversion=True):
    """RMSE по горизонтам выбранной модели (для прогнозных интервалов)."""
    pts = [(int(t), v) for t, v in zip(years, values) if pd.notna(v)]
    if len(pts) < 2:
        return {}
    data = dict(pts)
    ts = sorted(data)
    resid = {h: [] for h in range(1, horizon + 1)}
    for S in ts:
        tr = [(t, data[t]) for t in ts if t <= S]
        te = [t for t in ts if S < t <= S + horizon]
        if len(tr) < 2 or not te:
            continue
        fc = build_model(*key, reversion=reversion)([x[0] for x in tr], [x[1] for x in tr], te)
        for h, ty in enumerate(te, 1):
            resid[h].append(data[ty] - fc[h - 1])
    return {h: float(np.sqrt(np.mean(np.square(r)))) for h, r in resid.items() if len(r) >= 2}


def select_model(years, values, horizon, reversion=True):
    """Выбор лучшей пары (вид, окно) по walk-forward (без ограничений)."""
    mae = _walk_forward(years, values, horizon, reversion)
    if not mae:
        return None, {}, mae
    best = min(mae, key=lambda c: mae[c])
    return best, _sigma(years, values, horizon, best, reversion), mae


def _in_bounds(v, lower, upper):
    if pd.isna(v):
        return True
    if lower is not None and v < lower:
        return False
    if upper is not None and v > upper:
        return False
    return True


def forecast_series(years, values, target, horizon, lower=0.0, upper=None, reversion=True):
    """Прогноз target лет с выбором модели по walk-forward.

    Модели, чей прогноз выходит за [lower, upper] (напр. линейный тренд упирается
    в 0 или 100 %), исключаются из отбора — если есть альтернатива в границах.
    `reversion=True` включает реверсию к среднему (для медицинских показателей),
    `reversion=False` — для населения (знаменателя).
    Возвращает (значения, key, sigma, mae)."""
    mae = _walk_forward(years, values, horizon, reversion)
    if not mae:
        return [np.nan] * len(target), None, {}, mae
    cands = list(mae.keys())
    fcs = {c: build_model(*c, reversion=reversion)(list(years), list(values), target) for c in cands}
    valid = [c for c in cands if all(_in_bounds(v, lower, upper) for v in fcs[c])]
    pool = valid if valid else cands
    best = min(pool, key=lambda c: mae[c])
    return fcs[best], best, _sigma(years, values, horizon, best, reversion), mae
