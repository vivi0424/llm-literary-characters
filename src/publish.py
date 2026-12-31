# -*- coding: utf-8 -*-
"""
Из полных расчётов (results_private/) собирает публикуемые таблицы: только сводные числа.
Листы с именами и характеристиками персонажей из экспертных разметок и построчные
сопоставления не публикуются.

  python src/publish.py --src results_private --out results
"""
import argparse
import os

import pandas as pd

DROP = ("2б", "6в", "6г")                                    # списки персонажей из разметок
PER_STORY_DROP = ["персонажей v1", "главных v1", "говорящих P1v2"]
AUTO = "Содержание"


def rename(v):
    """v1 -> Э2 (таблица персонажей), P1v2 -> Э1 (разметка реплик)."""
    if not isinstance(v, str):
        return v
    v = v.replace("P1v2", "Э1").replace("v1", "Э2").replace("Эталоны Э2 и Э1", "Разметки Э1 и Э2")
    return v.replace("эталона", "разметки").replace("эталон", "разметка").replace("ivanova", "с подстановкой").replace("strict", "без подстановки")


def clean(df):
    df = df.rename(columns=rename)
    return df.apply(lambda c: c.map(rename) if c.dtype == object or str(c.dtype).startswith("str") else c)


def write(path, sheets, notes=None):
    with pd.ExcelWriter(path, engine="openpyxl") as w:
        if notes:
            pd.DataFrame({"Пояснения": notes}).to_excel(w, sheet_name=AUTO, index=False)
        for k, v in sheets.items():
            v.to_excel(w, sheet_name=k[:31], index=False)
        for ws in w.book.worksheets:
            ws.freeze_panes = "A2"
            for col in ws.columns:
                n = max(len(str(c.value if c.value is not None else "")) for c in col[:60])
                ws.column_dimensions[col[0].column_letter].width = min(max(n + 2, 9), 60)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default="results_private")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    T = pd.read_excel(os.path.join(a.src, "tables.xlsx"), sheet_name=None)
    out = {}
    for k, v in T.items():
        if k == AUTO or k.startswith(DROP):
            continue
        if k.startswith("1а"):
            v = v.drop(columns=PER_STORY_DROP)
        out[rename(k)] = clean(v)
    notes = ["Э1 — разметка реплик: кто говорит в предложениях с прямой речью.",
             "Э2 — нормализованная таблица персонажей.",
             "Сами экспертные разметки не публикуются; здесь только сводные числа.",
             "F1 — микро-усреднение по персонажам; 95% ДИ — бутстреп по рассказам (2000 выборок).",
             "Попарные сравнения — на общих рассказах; p — доля бутстреп-выборок с обратным знаком ×2.",
             "Отказы модерации в основных таблицах исключены; лист «3в» — отказ считается пустым ответом.",
             "Режим «с подстановкой»: пустой возраст = 26–45 лет, пустое происхождение = среднее, как в Э2; "
             "«без подстановки»: пустой ответ = «не указано».",
             "Стоимость — по тарифам Yandex AI Studio на декабрь 2026 г.; Groq и GigaChat — бесплатный тариф."]
    write(os.path.join(a.out, "tables.xlsx"), out, notes)
    prof = pd.read_excel(os.path.join(a.src, "model_profiles.xlsx"), sheet_name="Профили моделей")
    write(os.path.join(a.out, "model_profiles.xlsx"), {"Профили моделей": clean(prof)})
    print("->", a.out, len(out), "листов")


if __name__ == "__main__":
    main()
