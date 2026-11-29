# -*- coding: utf-8 -*-
"""
Прогноз показателей СЗЗ (Россия + регионы) до 2030 года — «согласованный».

Подход (без внешних данных о населении, без Excel-кросстабов):
  1) знаменатель «на 100 тыс» восстанавливается из пары абс/относительно
     (pop = абс / rate * 100000) — это среднегодовая численность;
  2) численность прогнозируется на 2026–2030 (2 трендовые модели по последним
     5 годам + walk-forward);
  3) показатель «на 100 тыс» прогнозируется напрямую;
  4) «абс. число» = прогноз rate × прогноз населения / 100000 (согласованность).

Выход (новые файлы, исходники не меняются):
  data/prepared/szz_population_forecast_2030.csv
  data/prepared/psychiatry_russia_forecast_2030.csv
  data/prepared/psychiatry_regions_forecast_2030.csv
  data/prepared/szz_forecast_validation.csv
"""
import os
import numpy as np
import pandas as pd

from forecast_models import forecast_series, label

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MARTS = os.path.join(BASE, "data", "marts")
PREPARED = os.path.join(BASE, "data", "prepared")
REGIONS_SRC = os.path.join(MARTS, "psychiatry_regions.csv")
RUSSIA_SRC = os.path.join(MARTS, "psychiatry_russia.csv")

POP_OUT = os.path.join(PREPARED, "szz_population_forecast_2030.csv")
RUSSIA_OUT = os.path.join(PREPARED, "psychiatry_russia_forecast_2030.csv")
REGIONS_OUT = os.path.join(PREPARED, "psychiatry_regions_forecast_2030.csv")
VALIDATION = os.path.join(PREPARED, "szz_forecast_validation.csv")
COMPARE = os.path.join(PREPARED, "szz_forecast_compare.csv")

FORECAST_YEARS = [2026, 2027, 2028, 2029, 2030]
HORIZON = 5

ABS = "абс. число"
RATE = "на 100 тыс."

# Коэффициент выбытия для балансового прогноза общей заболеваемости
K_CLIP = (0.005, 0.08)  # k: 0.5% — минимум (гарантирует сходимость), 8% — потолок
K_YEARS = 5             # медиана k по последним N годам


def measure(name):
    """Мера (после « — ») из названия строки: «всего», «психозы…» и т.п."""
    return str(name).split(" — ")[-1].strip()


# ---------------------------------------------------------------------------
# Модели и выбор (walk-forward, адаптивное окно) — в forecast_models.py
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Восстановление численности (знаменателя) из пары абс/rate
# ---------------------------------------------------------------------------
def recover_population(rg, ru):
    """[territory, territory_type, year, pop] — среднегодовая численность (оценка)."""
    out = []
    # регионы: 4.3 и 4.6, мера «всего пациентов»
    regs = []
    for t in ["4.3", "4.6"]:
        s = rg[(rg["table"] == t) & (rg["name"].apply(measure) == "всего пациентов")]
        piv = s.pivot_table(index=["region", "year"], columns="measure_type",
                            values="value", aggfunc="first").reset_index()
        if ABS in piv and RATE in piv:
            piv["pop"] = piv[ABS] / piv[RATE] * 100000
            regs.append(piv[["region", "year", "pop"]])
    reg = pd.concat(regs).groupby(["region", "year"])["pop"].mean().reset_index()
    reg["territory"] = reg["region"]
    reg["territory_type"] = "region"
    out.append(reg[["territory", "territory_type", "year", "pop"]])

    # Россия: 4.1, 4.2 (обе меры) + 4.4(абс)+4.5(rate), мера «всего»
    rus = []
    for t in ["4.1", "4.2"]:
        s = ru[(ru["table"] == t) & (ru["name"].apply(measure) == "всего")]
        piv = s.pivot_table(index="year", columns="measure_type",
                            values="value", aggfunc="first").reset_index()
        if ABS in piv and RATE in piv:
            piv["pop"] = piv[ABS] / piv[RATE] * 100000
            rus.append(piv[["year", "pop"]])
    a44 = ru[(ru["table"] == "4.4") & (ru["name"].apply(measure) == "всего")][["year", "value"]].rename(columns={"value": "abs"})
    a45 = ru[(ru["table"] == "4.5") & (ru["name"].apply(measure) == "всего")][["year", "value"]].rename(columns={"value": "rate"})
    if len(a44) and len(a45):
        j = a44.merge(a45, on="year")
        j["pop"] = j["abs"] / j["rate"] * 100000
        rus.append(j[["year", "pop"]])
    ru_df = pd.concat(rus).groupby("year")["pop"].mean().reset_index()
    ru_df["territory"] = "Россия"
    ru_df["territory_type"] = "russia"
    out.append(ru_df[["territory", "territory_type", "year", "pop"]])

    return pd.concat(out, ignore_index=True)


# ---------------------------------------------------------------------------
# Прогноз численности по территориям
# ---------------------------------------------------------------------------
def forecast_population(pop_df):
    """Факт (оценка) + прогноз 2026–2030. Регионы — независимый тренд;
    Россия — top-up (сумма регионов), т.к. общий тренд идёт от регионов."""
    fc_rows, val = [], []
    # 1) регионы — независимый трендовый прогноз
    for (tt, terr), g in pop_df.groupby(["territory_type", "territory"]):
        if tt != "region":
            continue
        g = g.sort_values("year")
        years = g["year"].astype(int).tolist()
        vals = g["pop"].tolist()
        fc, best, sigma, mae = forecast_series(years, vals, FORECAST_YEARS, HORIZON, reversion=False)
        for i, ty in enumerate(FORECAST_YEARS):
            h = i + 1
            v = max(0.0, fc[i]) if pd.notna(fc[i]) else np.nan
            lo = v - 1.96 * sigma[h] if (h in sigma and pd.notna(v)) else np.nan
            hi = v + 1.96 * sigma[h] if (h in sigma and pd.notna(v)) else np.nan
            fc_rows.append({"territory_type": tt, "territory": terr, "year": ty,
                            "pop": v, "lo": lo, "hi": hi, "origin": "прогноз"})
        val.append({"kind": "население", "territory": terr, "model": label(best) if best else None,
                    "n_obs": len(years),
                    "mae": round(mae.get(best, np.nan), 1) if best else np.nan})
    fc_df = pd.DataFrame(fc_rows)
    # 2) Россия — top-up: сумма прогнозов регионов
    ru_fc = fc_df.groupby("year", as_index=False).agg(
        pop=("pop", "sum"), lo=("lo", "sum"), hi=("hi", "sum"))
    ru_fc["territory_type"] = "russia"
    ru_fc["territory"] = "Россия"
    ru_fc["origin"] = "прогноз"
    val.append({"kind": "население", "territory": "Россия",
                "model": "top-up (сумма регионов)", "n_obs": 0, "mae": np.nan})
    fc_df = pd.concat([fc_df, ru_fc[fc_df.columns]], ignore_index=True)

    fact = pop_df.copy()
    fact["lo"] = np.nan
    fact["hi"] = np.nan
    fact["origin"] = "оценка (из абс/rate)"
    cols = ["territory_type", "territory", "year", "pop", "lo", "hi", "origin"]
    pop_out = pd.concat([fact[cols], fc_df[cols]], ignore_index=True)
    return pop_out, fc_df, val


# ---------------------------------------------------------------------------
# Прогноз показателей регионов и России
# ---------------------------------------------------------------------------
def pop_lookup(pop_fc):
    """territory -> Series(year -> pop)."""
    return {t: g.set_index("year")["pop"] for t, g in pop_fc.groupby("territory")}


def _append_series(rows, fc, sigma, pop, ty, key, name, table, rate_table, origin="прогноз", model=None):
    """Добавляет строку rate (с интервалом) и абс (выводной) для одного года."""
    h = ty - 2025  # горизонт прогноза
    if pd.isna(fc[h - 1]):
        return
    rate = max(0.0, fc[h - 1])  # ставка неотрицательна
    lo = max(0.0, rate - 1.96 * sigma[h]) if h in sigma else np.nan
    hi = max(0.0, rate + 1.96 * sigma[h]) if h in sigma else np.nan
    abs_v = rate * pop / 100000 if pd.notna(pop) else np.nan
    rows.append({"year": ty, "table": table, "name": name,
                 "measure_type": RATE, "value": rate, "lo": lo, "hi": hi,
                 "origin": origin, "forecast_model": model, **key})
    rows.append({"year": ty, "table": rate_table, "name": name,
                 "measure_type": ABS, "value": abs_v, "lo": np.nan, "hi": np.nan,
                 "origin": origin, "forecast_model": model, **key})


# --- Нозологии и согласование (reconciliation) ---
REGION_TOTAL = "всего пациентов"
REGION_PARTS = ["психозы и состояния слабоумия",
                "психические расстройства непсихотического характера",
                "умственная отсталость"]
RUSSIA_TOTAL = "всего"
RUSSIA_PARTS = ["психозы и состояния слабоумия",
                "психические расстройства непсихотического характера",
                "умственная отсталость"]
RUSSIA_SCHIZ = "в том числе шизофрения"


def _k_of(prim_fact, obsh_fact):
    """Стационарный k = медиана(Первичная[t]/Общая[t-1]) по последним K_YEARS."""
    ks = [prim_fact[y] / obsh_fact[y - 1]
          for y in sorted(obsh_fact)
          if (y - 1) in obsh_fact and y in prim_fact
          and obsh_fact[y - 1] > 0 and prim_fact[y] > 0]
    return float(np.clip(np.median(ks[-K_YEARS:]), *K_CLIP)) if ks else None


def _balance(prim_fact, obsh_fact, prim_abs_fc, prim_sigma_abs):
    """Баланс одной меры: Общая[t] = Общая[t-1]·(1-k) + Первичная[t] (+ интервалы).

    Интервал — пропагация неопределённости прогноза первичной через рекурсию
    (k считается детерминированным). Возвращает (out, lo, hi, k) или (None,...).
    """
    k = _k_of(prim_fact, obsh_fact)
    if k is None or not obsh_fact:
        return None, None, None, None
    o = float(obsh_fact[max(obsh_fact)])
    var = 0.0
    out, lo, hi = {}, {}, {}
    for ty in FORECAST_YEARS:
        p = prim_abs_fc.get(ty, 0.0) or 0.0
        o = o * (1 - k) + p
        var = var * (1 - k) ** 2 + (prim_sigma_abs.get(ty, 0.0) or 0.0) ** 2
        s = float(np.sqrt(var))
        out[ty] = max(0.0, o)
        lo[ty] = max(0.0, o - 1.96 * s)
        hi[ty] = o + 1.96 * s
    return out, lo, hi, k


def _reconcile(series, lo=None, hi=None, total_key=REGION_TOTAL, parts=REGION_PARTS):
    """Пропорционально масштабирует составляющие так, чтобы их сумма = итогу."""
    for ty in FORECAST_YEARS:
        total = series.get(total_key, {}).get(ty)
        if not total:
            continue
        s = sum(series.get(m, {}).get(ty, 0.0) for m in parts)
        if s > 0:
            f = total / s
            for m in parts:
                if m in series and ty in series[m]:
                    series[m][ty] *= f
                    if lo is not None and m in lo and ty in lo[m]:
                        lo[m][ty] *= f
                    if hi is not None and m in hi and ty in hi[m]:
                        hi[m][ty] *= f


def reconcile_russia_bottomup(ru_fc, reg_fc, pop_fc):
    """Bottom-up согласование: РФ = сумма регионов (для общих мер).

    Для мер «всего» + 3 нозологии перезаписываем прогноз РФ суммой региональных
    прогнозов (абс); rate = абс / население РФ × 100000. Шизофрения сохраняет
    свою долю в психозах (из исходного прогноза РФ). КЛП (4.2) — только РФ,
    не согласуется. Гарантирует согласованность РФ ≈ Σ регионов.
    """
    if reg_fc is None or reg_fc.empty:
        return ru_fc
    pop = pop_lookup(pop_fc)
    p = pop.get("Россия")
    reg = reg_fc.copy()
    reg["m"] = reg["name"].apply(measure)
    reg_abs = reg[(reg["measure_type"] == ABS) & (reg["year"].isin(FORECAST_YEARS))]
    sums = reg_abs.groupby(["table", "m", "year"])["value"].sum()

    ru = ru_fc.copy()
    ru["m"] = ru["name"].apply(measure)
    meas_map = {REGION_TOTAL: RUSSIA_TOTAL}
    for part in REGION_PARTS:
        meas_map[part] = part

    # доля шизофрении в психозах (до согласования) — сохраняем структуру
    schiz_ratio = {}
    for tbl in ["4.1", "4.4"]:
        for ty in FORECAST_YEARS:
            sch = ru[(ru["table"] == tbl) & (ru["m"] == RUSSIA_SCHIZ)
                     & (ru["year"] == ty) & (ru["measure_type"] == ABS)]["value"].sum()
            psz = ru[(ru["table"] == tbl) & (ru["m"] == RUSSIA_PARTS[0])
                     & (ru["year"] == ty) & (ru["measure_type"] == ABS)]["value"].sum()
            schiz_ratio[(tbl, ty)] = (sch / psz) if psz else np.nan

    for t_reg, t_ru_abs, t_ru_rate in [("4.3", "4.1", "4.1"), ("4.6", "4.4", "4.5")]:
        for m_reg, m_ru in meas_map.items():
            for ty in FORECAST_YEARS:
                bottom = sums.get((t_reg, m_reg, ty), np.nan)
                if pd.isna(bottom):
                    continue
                pp = p.get(ty) if p is not None else None
                rate = bottom / pp * 100000 if (pp and pp > 0) else np.nan
                for tbl, mt, val in [(t_ru_abs, ABS, bottom), (t_ru_rate, RATE, rate)]:
                    mask = ((ru["table"] == tbl) & (ru["m"] == m_ru) & (ru["year"] == ty)
                            & (ru["measure_type"] == mt))
                    if mask.any():
                        ru.loc[mask, "value"] = max(0.0, val)
                        if mt == RATE:
                            ru.loc[mask, "lo"] = np.nan
                            ru.loc[mask, "hi"] = np.nan
                        ru.loc[mask, "forecast_model"] = "bottom-up (регионы)"

    # шизофрения: сохраняем долю в психозах (пересчёт под новый уровень психозов)
    for t_ru_abs, t_ru_rate in [("4.1", "4.1"), ("4.4", "4.5")]:
        for ty in FORECAST_YEARS:
            r = schiz_ratio.get((t_ru_abs, ty))
            if pd.isna(r):
                continue
            psz = ru[(ru["table"] == t_ru_abs) & (ru["m"] == RUSSIA_PARTS[0])
                     & (ru["year"] == ty) & (ru["measure_type"] == ABS)]["value"].sum()
            if not psz:
                continue
            sch_abs = r * psz
            pp = p.get(ty) if p is not None else None
            sch_rate = sch_abs / pp * 100000 if (pp and pp > 0) else np.nan
            for tbl, mt, val in [(t_ru_abs, ABS, sch_abs), (t_ru_rate, RATE, sch_rate)]:
                mask = ((ru["table"] == tbl) & (ru["m"] == RUSSIA_SCHIZ)
                        & (ru["year"] == ty) & (ru["measure_type"] == mt))
                if mask.any():
                    ru.loc[mask, "value"] = max(0.0, val)
                    if mt == RATE:
                        ru.loc[mask, "lo"] = np.nan
                        ru.loc[mask, "hi"] = np.nan
                    ru.loc[mask, "forecast_model"] = "bottom-up (регионы)"
    return ru.drop(columns=["m"])


def reconcile_regions_mint_wls(ru_fc, reg_fc, rg, pop_fc):
    """MinT-WLS (диагональная ковариация): регионы поправляются к итогу РФ
    обратно пропорционально своей надёжности.

    Разрыв `e = РФ(мера) − Σ регионов(мера)` распределяется по регионам аддитивно
    с весами `var_i / Σ var_j`, где `var_i` — дисперсия годовых изменений региона
    (прокси надёжности прогноза). Надёжные регионы (низкая дисперсия) сохраняют
    свой тренд, шумные — подтягиваются к итогу. Лучше наивного масштабирования,
    которое трогает всех одинаково и искажает локальную динамику.
    """
    if reg_fc is None or reg_fc.empty:
        return reg_fc
    ru = ru_fc.copy()
    ru["m"] = ru["name"].apply(measure)
    reg = reg_fc.copy()
    reg["m"] = reg["name"].apply(measure)
    pop = pop_lookup(pop_fc)
    # прокси надёжности: дисперсия годовых изменений «всего пациентов» (rate) по факту,
    # отдельно для первичной (4.3) и общей (4.6)
    fact = rg.copy()
    fact["m"] = fact["name"].apply(measure)
    vols = {}
    for (region, tbl), g in fact[fact["m"] == REGION_TOTAL].groupby(["region", "table"]):
        d = g.sort_values("year")["value"].diff().dropna()
        vols[(region, str(tbl))] = float(d.var()) if len(d) >= 2 else 0.0
    meas_map = {REGION_TOTAL: RUSSIA_TOTAL}
    for part in REGION_PARTS:
        meas_map[part] = part
    for t_reg, t_ru in [("4.3", "4.1"), ("4.6", "4.4")]:
        regs = list(reg[reg["table"] == t_reg]["region"].unique())
        w = {r: vols.get((r, t_reg), 0.0) + 1e-9 for r in regs}
        wsum = sum(w.values())
        for ty in FORECAST_YEARS:
            for m_reg, m_ru in meas_map.items():
                top = ru[(ru["table"] == t_ru) & (ru["m"] == m_ru) & (ru["year"] == ty)
                         & (ru["measure_type"] == ABS)]["value"].sum()
                bottom = reg[(reg["table"] == t_reg) & (reg["m"] == m_reg) & (reg["year"] == ty)
                             & (reg["measure_type"] == ABS)]["value"].sum()
                if pd.isna(top) or not bottom:
                    continue
                e = top - bottom
                for r in regs:
                    adj = e * (w[r] / wsum)
                    abs_m = ((reg["region"] == r) & (reg["table"] == t_reg)
                             & (reg["m"] == m_reg) & (reg["year"] == ty)
                             & (reg["measure_type"] == ABS))
                    if not abs_m.any():
                        continue
                    new_abs = max(0.0, float(reg.loc[abs_m, "value"].iloc[0]) + adj)
                    reg.loc[abs_m, "value"] = new_abs
                    reg.loc[abs_m, "forecast_model"] = "minT-WLS (согласование)"
                    rate_m = ((reg["region"] == r) & (reg["table"] == t_reg)
                              & (reg["m"] == m_reg) & (reg["year"] == ty)
                              & (reg["measure_type"] == RATE))
                    pp = pop.get(r)
                    pop_y = pp.get(ty) if pp is not None else None
                    if rate_m.any() and pop_y:
                        reg.loc[rate_m, "value"] = max(0.0, new_abs / pop_y * 100000)
                        reg.loc[rate_m, "lo"] = np.nan
                        reg.loc[rate_m, "hi"] = np.nan
                        reg.loc[rate_m, "forecast_model"] = "minT-WLS (согласование)"
    return reg.drop(columns=["m"])


def forecast_region_file(rg, pop_fc):
    """Прогноз регионов.

    Первичная (4.3) — трендовый прогноз всех мер + согласование (сумма частей = всего).
    Общая (4.6) — балансовый прогноз всех мер из первичной + согласование + интервалы.
    forecast_model: имя трендовой модели или «баланс (k=…)».
    Возвращает (rows, val, cmp) — cmp: сравнение старого/нового прогноза «всего».
    """
    rg = rg.copy()
    rg["m"] = rg["name"].apply(measure)
    dist = rg.drop_duplicates("region").set_index("region")["district"].to_dict()
    pop = pop_lookup(pop_fc)
    all_meas = [REGION_TOTAL] + REGION_PARTS
    rows, val, cmp_rows = [], [], []
    for region, grp in rg.groupby("region"):
        p = pop.get(region)
        if p is None:
            continue
        name43_of = {measure(n): n for n in grp[grp["table"] == "4.3"].name.unique()}
        name46_of = {measure(n): n for n in grp[grp["table"] == "4.6"].name.unique()}
        # --- первичная 4.3: трендовый прогноз каждой меры ---
        prim_rate, prim_sigma, prim_model = {}, {}, {}
        sub43 = grp[grp["table"] == "4.3"]
        for name, s in sub43.groupby("name"):
            sr = s[s["measure_type"] == RATE].sort_values("year")
            if sr.empty:
                continue
            fc, best, sigma, mae = forecast_series(sr["year"].astype(int).tolist(),
                                                   sr["value"].tolist(), FORECAST_YEARS, HORIZON,
                                                   reversion=False)
            m = measure(name)
            prim_rate[m] = {ty: max(0.0, fc[i]) for i, ty in enumerate(FORECAST_YEARS) if pd.notna(fc[i])}
            prim_sigma[m] = sigma
            prim_model[m] = label(best) if best else None
            val.append({"kind": "показатель", "territory": region, "table": "4.3",
                        "name": name, "model": prim_model[m], "n_obs": len(sr),
                        "mae": round(mae.get(best, np.nan), 2) if best else np.nan})
        # согласование первичной: психозы + ПРНХ + УО = всего
        _reconcile(prim_rate, total_key=REGION_TOTAL, parts=REGION_PARTS)
        # запись первичной (rate + абс), с интервалами
        for m in all_meas:
            if m not in prim_rate:
                continue
            for ty in FORECAST_YEARS:
                rate = prim_rate[m].get(ty)
                if rate is None:
                    continue
                h = ty - 2025
                sig = prim_sigma[m].get(h)
                lo = max(0.0, rate - 1.96 * sig) if sig is not None else np.nan
                hi = rate + 1.96 * sig if sig is not None else np.nan
                abs_v = rate * p.get(ty) / 100000 if p.get(ty) else np.nan
                rows.append({"year": ty, "table": "4.3", "name": name43_of[m],
                             "measure_type": RATE, "value": rate, "lo": lo, "hi": hi,
                             "origin": "прогноз", "forecast_model": prim_model[m],
                             "region": region, "district": dist.get(region, "")})
                rows.append({"year": ty, "table": "4.3", "name": name43_of[m],
                             "measure_type": ABS, "value": abs_v, "lo": np.nan, "hi": np.nan,
                             "origin": "прогноз", "forecast_model": prim_model[m],
                             "region": region, "district": dist.get(region, "")})
        # --- факт-абс (для k и старта баланса) ---
        prim_fact = {m: {int(y): v for y, v in grp[(grp["table"] == "4.3") & (grp["m"] == m)
                         & (grp["measure_type"] == ABS)].groupby("year")["value"].agg("first").items()}
                     for m in all_meas}
        obsh_fact = {m: {int(y): v for y, v in grp[(grp["table"] == "4.6") & (grp["m"] == m)
                         & (grp["measure_type"] == ABS)].groupby("year")["value"].agg("first").items()}
                     for m in all_meas}
        # --- общая 4.6: трендовый прогноз каждой меры (сохраняет динамику) ---
        obsh_rate, obsh_sigma, obsh_model = {}, {}, {}
        sub46 = grp[grp["table"] == "4.6"]
        for name, s in sub46.groupby("name"):
            sr = s[s["measure_type"] == RATE].sort_values("year")
            if sr.empty:
                continue
            fc, best, sigma, mae = forecast_series(sr["year"].astype(int).tolist(),
                                                   sr["value"].tolist(), FORECAST_YEARS, HORIZON,
                                                   reversion=False)
            m = measure(name)
            obsh_rate[m] = {ty: max(0.0, fc[i]) for i, ty in enumerate(FORECAST_YEARS) if pd.notna(fc[i])}
            obsh_sigma[m] = sigma
            obsh_model[m] = label(best) if best else None
            val.append({"kind": "показатель", "territory": region, "table": "4.6",
                        "name": name, "model": obsh_model[m], "n_obs": len(sr),
                        "mae": round(mae.get(best, np.nan), 2) if best else np.nan})
        _reconcile(obsh_rate, total_key=REGION_TOTAL, parts=REGION_PARTS)
        # запись общей
        for m in all_meas:
            if m not in obsh_rate:
                continue
            for ty in FORECAST_YEARS:
                rate = obsh_rate[m].get(ty)
                if rate is None:
                    continue
                h = ty - 2025
                sig = obsh_sigma[m].get(h)
                lo = max(0.0, rate - 1.96 * sig) if sig is not None else np.nan
                hi = rate + 1.96 * sig if sig is not None else np.nan
                abs_v = rate * p.get(ty) / 100000 if p.get(ty) else np.nan
                rows.append({"year": ty, "table": "4.6", "name": name46_of[m],
                             "measure_type": RATE, "value": rate, "lo": lo, "hi": hi,
                             "origin": "прогноз", "forecast_model": obsh_model[m],
                             "region": region, "district": dist.get(region, "")})
                rows.append({"year": ty, "table": "4.6", "name": name46_of[m],
                             "measure_type": ABS, "value": abs_v, "lo": np.nan, "hi": np.nan,
                             "origin": "прогноз", "forecast_model": obsh_model[m],
                             "region": region, "district": dist.get(region, "")})
        # --- сравнение «всего»: итоговый тренд (для отчёта) ---
        sr_all = grp[(grp["table"] == "4.6") & (grp["m"] == REGION_TOTAL)
                     & (grp["measure_type"] == RATE)].sort_values("year")
        if not sr_all.empty and REGION_TOTAL in obsh_rate:
            for ty in FORECAST_YEARS:
                new_rate = obsh_rate[REGION_TOTAL].get(ty, np.nan)
                cmp_rows.append({"region": region, "year": ty,
                                 "old_rate": np.nan, "new_rate": new_rate,
                                 "old_abs": np.nan,
                                 "new_abs": new_rate * p.get(ty) / 100000
                                 if (p.get(ty) and pd.notna(new_rate)) else np.nan,
                                 "diff_pct": np.nan, "k": np.nan})
    return pd.DataFrame(rows), pd.DataFrame(val), pd.DataFrame(cmp_rows)


def forecast_russia_file(ru, pop_fc):
    """Прогноз России: первичная (4.1+4.2) — тренд; общая (4.4/4.5) — баланс с согласованием и интервалами."""
    pop = pop_lookup(pop_fc)
    p = pop.get("Россия")
    ru = ru.copy()
    ru["m"] = ru["name"].apply(measure)
    all_meas = [RUSSIA_TOTAL] + RUSSIA_PARTS + [RUSSIA_SCHIZ]
    rows, val = [], []
    prim_rate, prim_sigma, prim_model = {}, {}, {}
    name_of = {t: {measure(n): n for n in ru[ru["table"] == t].name.unique()} for t in ["4.1", "4.2"]}
    for table in ["4.1", "4.2"]:
        prim_rate[table], prim_sigma[table], prim_model[table] = {}, {}, {}
        sub = ru[ru["table"] == table]
        for name, s in sub.groupby("name"):
            sr = s[s["measure_type"] == RATE].sort_values("year")
            if sr.empty:
                continue
            fc, best, sigma, mae = forecast_series(sr["year"].astype(int).tolist(),
                                                   sr["value"].tolist(), FORECAST_YEARS, HORIZON,
                                                   reversion=False)
            m = measure(name)
            prim_rate[table][m] = {ty: max(0.0, fc[i]) for i, ty in enumerate(FORECAST_YEARS) if pd.notna(fc[i])}
            prim_sigma[table][m] = sigma
            prim_model[table][m] = label(best) if best else None
            val.append({"kind": "показатель", "territory": "Россия", "table": table,
                        "name": name, "model": prim_model[table][m], "n_obs": len(sr),
                        "mae": round(mae.get(best, np.nan), 2) if best else np.nan})
    # согласование первичной + запись (после согласования, с интервалами)
    for table in ["4.1", "4.2"]:
        _reconcile(prim_rate[table], total_key=RUSSIA_TOTAL, parts=RUSSIA_PARTS)
        for m in [RUSSIA_TOTAL] + RUSSIA_PARTS + [RUSSIA_SCHIZ]:
            if m not in prim_rate[table]:
                continue
            name = name_of[table][m]
            for ty in FORECAST_YEARS:
                rate = prim_rate[table][m].get(ty)
                if rate is None:
                    continue
                h = ty - 2025
                sig = prim_sigma[table][m].get(h)
                lo = max(0.0, rate - 1.96 * sig) if sig is not None else np.nan
                hi = rate + 1.96 * sig if sig is not None else np.nan
                abs_v = rate * p.get(ty) / 100000 if p.get(ty) else np.nan
                rows.append({"year": ty, "table": table, "name": name,
                             "measure_type": RATE, "value": rate, "lo": lo, "hi": hi,
                             "origin": "прогноз", "forecast_model": prim_model[table][m]})
                rows.append({"year": ty, "table": table, "name": name,
                             "measure_type": ABS, "value": abs_v, "lo": np.nan, "hi": np.nan,
                             "origin": "прогноз", "forecast_model": prim_model[table][m]})
    name45_of = {measure(n): n for n in ru[ru["table"] == "4.5"].name.unique()}
    name44_of = {measure(n): n for n in ru[ru["table"] == "4.4"].name.unique()}
    prim_fact, obsh_fact = {}, {}
    for m in all_meas:
        dn = ru[(ru["table"] == "4.1") & (ru["m"] == m) & (ru["measure_type"] == ABS)].groupby("year")["value"].agg("first")
        prim_fact[m] = {int(y): (dn.get(y, 0) or 0) for y in dn.index}
        obsh_fact[m] = {int(y): v for y, v in ru[(ru["table"] == "4.4") & (ru["m"] == m)
                        & (ru["measure_type"] == ABS)].groupby("year")["value"].agg("first").items()}
    obsh, obsh_lo, obsh_hi, ks = {}, {}, {}, {}
    for m in all_meas:
        if not obsh_fact.get(m):
            continue
        prim_abs_fc, prim_sigma_abs = {}, {}
        for ty in FORECAST_YEARS:
            r = (prim_rate["4.1"].get(m, {}).get(ty, 0) or 0)
            pp = p.get(ty)
            if not pp:
                continue
            prim_abs_fc[ty] = r * pp / 100000
            s1 = prim_sigma["4.1"].get(m, {}).get(ty - 2025)
            if s1 is not None:
                prim_sigma_abs[ty] = s1 * pp / 100000
        o, lo, hi, k = _balance(prim_fact.get(m, {}), obsh_fact.get(m, {}), prim_abs_fc, prim_sigma_abs)
        if o is None:
            continue
        obsh[m], obsh_lo[m], obsh_hi[m], ks[m] = o, lo, hi, k
    _reconcile(obsh, obsh_lo, obsh_hi, total_key=RUSSIA_TOTAL, parts=RUSSIA_PARTS)
    if RUSSIA_SCHIZ in obsh and RUSSIA_PARTS[0] in obsh:
        for ty in FORECAST_YEARS:
            if obsh[RUSSIA_SCHIZ][ty] > obsh[RUSSIA_PARTS[0]][ty]:
                obsh[RUSSIA_SCHIZ][ty] = obsh[RUSSIA_PARTS[0]][ty]
                obsh_lo[RUSSIA_SCHIZ][ty] = min(obsh_lo[RUSSIA_SCHIZ][ty], obsh[RUSSIA_PARTS[0]][ty])
                obsh_hi[RUSSIA_SCHIZ][ty] = min(obsh_hi[RUSSIA_SCHIZ][ty], obsh[RUSSIA_PARTS[0]][ty])
    for m in obsh:
        model = f"баланс (k={ks[m]:.1%})"
        for ty in FORECAST_YEARS:
            abs_v = obsh[m][ty]
            pp = p.get(ty)
            rate_v = abs_v / pp * 100000 if pp else np.nan
            lo_v = obsh_lo[m][ty] / pp * 100000 if pp else np.nan
            hi_v = obsh_hi[m][ty] / pp * 100000 if pp else np.nan
            rows.append({"year": ty, "table": "4.5", "name": name45_of[m],
                         "measure_type": RATE, "value": rate_v, "lo": lo_v, "hi": hi_v,
                         "origin": "прогноз", "forecast_model": model})
            rows.append({"year": ty, "table": "4.4", "name": name44_of[m],
                         "measure_type": ABS, "value": abs_v, "lo": np.nan, "hi": np.nan,
                         "origin": "прогноз", "forecast_model": model})
        val.append({"kind": "показатель", "territory": "Россия", "table": "4.5",
                    "name": name45_of[m], "model": model, "n_obs": len(obsh_fact.get(m, {})),
                    "mae": np.nan})
    return pd.DataFrame(rows), pd.DataFrame(val)


# ---------------------------------------------------------------------------
# Оркестрация
# ---------------------------------------------------------------------------
def main():
    rg = pd.read_csv(REGIONS_SRC)
    ru = pd.read_csv(RUSSIA_SRC)
    # нормализация значения меры (старое «на 100 000 населения» -> «на 100 тыс.»)
    for _df in (rg, ru):
        _df["measure_type"] = _df["measure_type"].astype(str).replace(
            "на 100 000 населения", "на 100 тыс.", regex=False)
    rg = rg[["year", "table", "region", "district", "name", "measure_type", "value"]].copy()
    ru = ru[["year", "table", "name", "measure_type", "value"]].copy()
    rg["table"] = rg["table"].astype(str)
    ru["table"] = ru["table"].astype(str)
    # только факт (защита: если витрины уже объединены с прогнозом)
    rg = rg[rg["year"] <= 2025]
    ru = ru[ru["year"] <= 2025]

    # 1) численность (восстановление + прогноз)
    pop_df = recover_population(rg, ru)
    pop_out, pop_fc, val_pop = forecast_population(pop_df)

    # 2) прогноз показателей
    reg_fc, val_reg, cmp_reg = forecast_region_file(rg, pop_fc)
    ru_fc, val_ru = forecast_russia_file(ru, pop_fc)

    # Bottom-up (top-up): РФ = сумма регионов — общий тренд идёт от регионов к России
    ru_fc = reconcile_russia_bottomup(ru_fc, reg_fc, pop_fc)

    # 3) запись
    pop_out.to_csv(POP_OUT, index=False, encoding="utf-8-sig")
    reg_fc.to_csv(REGIONS_OUT, index=False, encoding="utf-8-sig")
    ru_fc.to_csv(RUSSIA_OUT, index=False, encoding="utf-8-sig")
    cmp_reg.to_csv(COMPARE, index=False, encoding="utf-8-sig")
    val = pd.concat([pd.DataFrame(val_pop), pd.DataFrame(val_reg),
                     pd.DataFrame(val_ru)], ignore_index=True)
    val.to_csv(VALIDATION, index=False, encoding="utf-8-sig")

    # 4) отчёт
    n_terr = int(pop_df["territory"].nunique())
    ind = val[val["kind"] == "показатель"]
    n_reg = int(ind[ind["territory"] != "Россия"].shape[0])
    n_ru = int(ind[ind["territory"] == "Россия"].shape[0])
    print("=== ПРОГНОЗ СЗЗ (Россия + регионы) до 2030 ===")
    print(f"численность: {n_terr} территорий (Россия + {n_terr - 1} регионов), "
          f"факт {int(pop_df['year'].min())}–{int(pop_df['year'].max())}")
    print(f"показатели: {len(ind)} рядов «на 100 тыс» (регионы {n_reg} + Россия {n_ru})")
    print("выбранные модели (показатели):")
    for m, c in ind["model"].value_counts().items():
        print(f"  {m}: {c}")
    print("выбранные модели (население):")
    for m, c in pd.DataFrame(val_pop)["model"].value_counts().items():
        print(f"  {m}: {c}")

    # пример: население Иркутской области
    irk = pop_out[(pop_out["territory"].astype(str).str.contains("Иркут", na=False))
                  & (pop_out["origin"] == "прогноз")].sort_values("year")
    if len(irk):
        print("\nНаселение Иркутской области (прогноз):")
        for _, r in irk.iterrows():
            print(f"  {int(r['year'])}: {round(r['pop']):,}".replace(",", " "))

    # пример: Россия, зарегистрировано всего (rate и абс)
    ex = ru_fc[(ru_fc["table"] == "4.5") & (ru_fc["name"].apply(measure) == "всего")].sort_values("year")
    ex_abs = ru_fc[(ru_fc["table"] == "4.4") & (ru_fc["name"].apply(measure) == "всего")].sort_values("year")
    if len(ex):
        print("\nРоссия, «зарегистрировано всего» (прогноз):")
        for _, r in ex.iterrows():
            a = ex_abs[ex_abs["year"] == r["year"]]["value"]
            av = round(a.iloc[0]) if len(a) else float("nan")
            print(f"  {int(r['year'])}: на 100 тыс {round(r['value'], 1)} | абс {av:,.0f}".replace(",", " "))

    if len(cmp_reg):
        ks = cmp_reg.drop_duplicates("region")["k"]
        print(f"\nбаланс «всего» (общая 4.6): {cmp_reg['region'].nunique()} регионов, "
              f"медиана k = {ks.median():.1%}")

    print("\nфайлы:")
    print(" ", os.path.basename(POP_OUT))
    print(" ", os.path.basename(REGIONS_OUT))
    print(" ", os.path.basename(RUSSIA_OUT))
    print(" ", os.path.basename(VALIDATION))
    print(" ", os.path.basename(COMPARE))


if __name__ == "__main__":
    main()


