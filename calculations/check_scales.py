# -*- coding: utf-8 -*-
"""
Проверяет корректность scale (масштаба) в соответствии с формулировкой показателя:
«на 1000 / на 10 тыс. / на 100 тыс.», «на 100», «%» или отношение.
"""
import os
import re
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ALL = os.path.join(BASE, "data", "prepared", "indicators_fact_2013_2024.xlsx")


def expected_scale(name):
    n = str(name).lower()
    if "на 100 тыс" in n or "на 100 000" in n or "на 100000" in n:
        return 100000
    if "на 10 тыс" in n or "на 10 000" in n or "на 10000" in n:
        return 10000
    if "на 1000" in n:
        return 1000
    if "на 100" in n:
        return 100
    if "%" in n:
        return 100
    return 1


my = pd.read_excel(ALL)
u = my.drop_duplicates("id")[["id", "short_name", "name", "scale"]]
u["expected"] = u.name.apply(expected_scale)
u["ok"] = u.scale == u.expected
print("=== ПРОВЕРКА SCALE (по формулировке) ===")
print("всего показателей:", len(u), "| совпадает:", int(u.ok.sum()), "| расхождений:", int((~u.ok).sum()))
print()
bad = u[~u.ok]
if len(bad):
    print("Расхождения (id | scale в таблице | ожидаемый):")
    for _, r in bad.iterrows():
        print(f"  {r['id']:12s} scale={r['scale']:>6}  ожид={r['expected']:>6}  {str(r['name'])[:70]}")
else:
    print("Расхождений нет — все масштабы соответствуют формулировкам.")
