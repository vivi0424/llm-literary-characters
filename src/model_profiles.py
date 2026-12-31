# -*- coding: utf-8 -*-
"""
Профили моделей: чем различаются их ответы (число персонажей, следование критерию,
дубли, заполненность полей, дословность цитат) + построчный разбор одного рассказа.

  python src/model_profiles.py --tables results_private/tables.xlsx --eval results_private/evaluation.xlsx \
      --files data/stories70.txt --story S020 --out results_private/model_profiles.xlsx
"""
import argparse
import re

import numpy as np
import pandas as pd

import evaluate as E
from article_stats import MODELS, LABEL, NARRATOR_RX


def low(v):
    return "" if pd.isna(v) else str(v).strip().lower()


def filled(s):
    return s.map(lambda v: low(v) not in ("", "-", "—", "nan"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="data/model_answers.xlsx")
    ap.add_argument("--tables", required=True)
    ap.add_argument("--eval", required=True)
    ap.add_argument("--gold", default="data/private/characters_table.xlsx")
    ap.add_argument("--speakers", default="data/private/speakers_raw.csv")
    ap.add_argument("--map", default="data/scode_map.csv")
    ap.add_argument("--files", required=True)
    ap.add_argument("--story", default="S020")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    keep = [l.strip() for l in open(a.files, encoding="utf-8-sig") if l.strip()]
    res = pd.read_excel(a.results, sheet_name=None)
    T = pd.read_excel(a.tables, sheet_name=None)
    pred = pd.concat([res[p] for p in ("P0", "P1", "P2")], ignore_index=True)
    pred = pred[pred.file_name.isin(keep) & pred.model.isin(MODELS) & (pred.rep == 1)]
    st = res["Статусы"]
    st = st[st.file_name.isin(keep) & st.model.isin(MODELS) & (st.rep == 1)]

    p1 = T["3б Говорящие (P1v2)"]
    p1 = p1[p1.промпт == "P1"].set_index("модель")
    fpm = T["6б Лишние (FP) по моделям"].set_index("категория")
    res9 = T["9 Ресурсы и стоимость"]
    attr = T["10г Атрибуты, заполненность"].set_index("атрибут") if "10г Атрибуты, заполненность" in T else None

    rows = []
    for m in MODELS:
        L = LABEL[m]
        d = pred[pred.model == m]
        n_files = {pr: d[d.prompt == pr].file_name.nunique() for pr in ("P0", "P1", "P2")}
        per_story = {pr: len(d[d.prompt == pr]) / max(n_files[pr], 1) for pr in ("P0", "P1", "P2")}
        d1, d2 = d[d.prompt == "P1"], d[d.prompt == "P2"]
        speech = d1["Речь"].map(low)
        off_crit = (~speech.str.startswith(("прям", "мысл"))).mean()
        narr = d1["Персонаж"].map(low).str.contains(NARRATOR_RX).mean()
        main_ = (d2["Уровень"].map(low).str.startswith("главн")).groupby(d2.file_name).sum().mean()
        quote_ok = (d2["Цитата найдена"].map(low) == "да").mean()
        who_len = d2["Кто он"].map(lambda v: len(re.findall(r"\w+", low(v)))).mean()
        auth = filled(d2["Характеристика автора"]).mean()
        other = filled(d2["Прочее"]).mean()
        bad = (~d["Разбор строки"].map(low).isin(["", "полностью"])).mean() if "Разбор строки" in d else np.nan
        s = st[st.model == m]
        refusals = int((s.status == "отказ (фильтр)").sum())
        partial = int((s.status == "частично").sum())
        r9 = res9[(res9.модель == L) & (res9.промпт == "P1")]
        fp_total = fpm[L].sum() if L in fpm else np.nan
        row = {
            "модель": L,
            "персонажей на рассказ: P0 / P2 / P1": f"{per_story['P0']:.1f} / {per_story['P2']:.1f} / {per_story['P1']:.1f}",
            "P1: точность": round(p1.loc[L, "точность"], 2), "P1: полнота": round(p1.loc[L, "полнота"], 2),
            "P1: F1": round(p1.loc[L, "F1"], 2),
            "P1: доля строк без прямой речи (нарушение своего критерия)": round(off_crit, 3),
            "P1: доля «рассказчиков» в списке": round(narr, 3),
            "P1: лишних — дубли": int(fpm.loc["дубль (тот же персонаж дважды)", L]) if L in fpm else np.nan,
            "P1: лишних — коллективные": int(fpm.loc["коллективный/неопределённый", L]) if L in fpm else np.nan,
            "P1: лишних всего": int(fp_total) if pd.notna(fp_total) else np.nan,
            "P2: главных героев на рассказ": round(main_, 2),
            "P2: «Кто он», слов (сред.)": round(who_len, 1),
            "P2: заполнено «Характеристика автора»": round(auth, 2),
            "P2: заполнено «Прочее»": round(other, 2),
            "P2: цитата найдена в тексте дословно": round(quote_ok, 3),
            "строк с отклонением формата": round(bad, 3),
            "отказы модерации (запросов)": refusals,
            "ответов «частично» (обрезаны)": partial,
            "P1: выход, токенов (сред.)": r9["выход, токенов (сред.)"].iloc[0] if len(r9) else np.nan,
            "P1: рассуждение, токенов (сред.)": r9["из них рассуждение (сред.)"].iloc[0] if len(r9) else np.nan,
            "P1: ₽ за запрос": r9["₽ за запрос (сред.)"].iloc[0] if len(r9) else np.nan,
        }
        if attr is not None and L in attr:
            for at in ("Возраст", "Профессия", "Соц. происхождение", "Семейное положение"):
                if at in attr.index:
                    row[f"P2: заполнено «{at}»"] = round(attr.loc[at, L], 2)
        rows.append(row)
    prof = pd.DataFrame(rows).set_index("модель").T.reset_index().rename(columns={"index": "признак"})

    # пример: один рассказ — сопоставление P1 с эталоном P1v2 (из листа «Сопоставление» оценки)
    mp = pd.read_csv(a.map, encoding="utf-8-sig").fillna("")
    f = mp[mp.Scode == a.story].file_name.iloc[0]
    pairs = pd.read_excel(a.eval, sheet_name="Сопоставление")
    pr = pairs[(pairs.file_name == f) & (pairs.prompt == "P1") & (pairs.эталон == "P1v2")]
    gold = E.load_gold_v1(a.gold)
    gv1 = [E.name_set(r["Персонаж"], r["Полное имя"]) for _, r in gold[gold.Scode == a.story].iterrows()]
    spk = E.load_speakers(a.speakers, a.story) or {}
    rows_ = {}
    for gname in spk:
        rows_[gname] = {"в эталоне v1": "да" if any(E.similar(E.name_set(gname), ns) >= 0.8 for ns in gv1) else "нет",
                        "реплик (P1v2)": spk[gname]}
    extra = {}
    for m in MODELS:
        d = pr[pr.model == m]
        for _, r in d.iterrows():
            if r["итог"] == "совпадение":
                rows_.setdefault(r["персонаж эталона"], {})[LABEL[m]] = r["персонаж модели"]
            elif r["итог"] in ("лишний (FP)", "дубль"):
                key = r["персонаж модели"]
                hit = next((k for k in extra if E.similar(E.name_set(k), E.name_set(key)) >= 0.8), key)
                extra.setdefault(hit, {})[LABEL[m]] = key + (" (дубль)" if r["итог"] == "дубль" else "")
    ex = pd.DataFrame([{"персонаж (эталон P1v2)": k, **v} for k, v in rows_.items()] +
                      [{"персонаж (эталон P1v2)": f"— нет в эталоне: {k}", **v} for k, v in extra.items()])
    for c in [LABEL[m] for m in MODELS]:
        if c not in ex:
            ex[c] = ""
    ex = ex.astype(object).fillna("—")

    with pd.ExcelWriter(a.out, engine="openpyxl") as w:
        prof.to_excel(w, sheet_name="Профили моделей", index=False)
        ex.to_excel(w, sheet_name=f"Пример {a.story}", index=False)
        for ws in w.book.worksheets:
            ws.column_dimensions["A"].width = 58
            for c in "BCDEFGHIJ":
                ws.column_dimensions[c].width = 20
    print(prof.to_string())
    print(f, "\n", ex.to_string())


if __name__ == "__main__":
    main()
