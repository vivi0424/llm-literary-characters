# -*- coding: utf-8 -*-
"""
Все подсчёты для статьи в одной книге: выборка, две экспертные разметки, F1 по моделям и
промптам, парные сравнения, разрезы, типы лишних персонажей, согласие моделей, отказы,
токены и стоимость, атрибуты.

Нужны экспертные разметки, которые в репозиторий не входят (см. docs/data.md).
Запуск — после evaluate.py и attributes.py (или одной командой: python reproduce.py --full):
  python src/article_stats.py --results data/model_answers.xlsx --eval results_private/evaluation.xlsx \
      --eval-empty results_private/evaluation_refusals_as_empty.xlsx --attrs results_private/attributes.xlsx \
      --files data/stories70.txt --out results_private/tables.xlsx
"""
import argparse
import collections
import itertools
import os
import re

import numpy as np
import pandas as pd

import evaluate as E

MODELS = ["gpt-oss-120b", "qwen3.8-27b", "gigachat-2-max", "yc-yandexgpt-5.1",
          "yc-deepseek-nothink", "yc-deepseek-think"]
LABEL = {"gpt-oss-120b": "gpt-oss-120b", "qwen3.8-27b": "Qwen3.8-27B",
         "gigachat-2-max": "GigaChat 2 Max", "yc-yandexgpt-5.1": "YandexGPT 5.1 Pro",
         "yc-deepseek-nothink": "DeepSeek V4.1 Flash (без рассужд.)",
         "yc-deepseek-think": "DeepSeek V4.1 Flash (с рассужд.)"}
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
MARKERS = ["o", "s", "^", "D", "v", "P"]
PRICES = {"yc-yandexgpt-5.1": (0.8, 0.8), "yc-deepseek-think": (0.3, 0.5),
          "yc-deepseek-nothink": (0.3, 0.5)}
COLLECTIVE_RX = re.compile(r"толп|народ|^все\b|голос|люди|публик|хор|гост[ия]\b|"
                           r"крестьяне|мужики|бабы|солдаты|рабочие|дети|ребята|"
                           r"товарищи|красноармейцы|казаки|кто-то|некто|несколько|"
                           r"компания|собрание|присутствующ|окружающ")
NARRATOR_RX = re.compile(r"рассказчик|автор|^я$|повествоват")


def rnd(x, k=3):
    return round(float(x), k) if pd.notna(x) else np.nan


def f1_of(df):
    tp, fp, fn = df.TP.sum(), df.FP.sum(), df.FN.sum()
    return E.prf(tp, fp, fn)


def _arr(df):
    """TP/FP/FN по рассказам -> массив (n_рассказов, 3)."""
    return df.groupby("file_name")[["TP", "FP", "FN"]].sum().to_numpy(float)


def _f1v(m):
    tp, fp, fn = m[..., 0], m[..., 1], m[..., 2]
    den = 2 * tp + fp + fn
    return np.where(den > 0, 2 * tp / np.where(den > 0, den, 1), 0.0)


def boot_ci(df, n=2000, seed=42):
    a = _arr(df)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), (n, len(a)))
    return np.percentile(_f1v(a[idx].sum(1)), [2.5, 97.5])


def paired(per, gold, a, b, label):
    """a, b: (model, prompt). F1(b) − F1(a) на общих рассказах, бутстреп по рассказам."""
    A = per[(per.эталон == gold) & (per.model == a[0]) & (per.prompt == a[1])].set_index("file_name")
    B = per[(per.эталон == gold) & (per.model == b[0]) & (per.prompt == b[1])].set_index("file_name")
    common = A.index.intersection(B.index)
    if len(common) == 0:
        return None
    A, B = A.loc[common], B.loc[common]
    fa, fb = f1_of(A), f1_of(B)
    xa = A[["TP", "FP", "FN"]].to_numpy(float)
    xb = B[["TP", "FP", "FN"]].to_numpy(float)
    rng = np.random.default_rng(42)
    i = rng.integers(0, len(common), (2000, len(common)))
    d = _f1v(xb[i].sum(1)) - _f1v(xa[i].sum(1))
    lo, hi = np.percentile(d, [2.5, 97.5])
    p_two = 2 * min(np.mean(np.array(d) <= 0), np.mean(np.array(d) >= 0))
    return dict(сравнение=label, эталон=gold, A=f"{LABEL.get(a[0], a[0])} · {a[1]}",
                B=f"{LABEL.get(b[0], b[0])} · {b[1]}", рассказов=len(common),
                **{"F1 A": rnd(fa[2]), "F1 B": rnd(fb[2]), "ΔF1 (B−A)": rnd(fb[2] - fa[2]),
                   "ДИ95": f"{lo:+.3f}…{hi:+.3f}", "p (бутстреп)": rnd(min(p_two, 1.0)),
                   "Δточность": rnd(fb[0] - fa[0]), "Δполнота": rnd(fb[1] - fa[1])})


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True)
    ap.add_argument("--eval", required=True)
    ap.add_argument("--eval-empty")
    ap.add_argument("--attrs")
    ap.add_argument("--gold", default="data/private/characters_table.xlsx")
    ap.add_argument("--speakers", default="data/private/speakers_raw.csv")
    ap.add_argument("--map", default="data/scode_map.csv")
    ap.add_argument("--files", required=True)
    ap.add_argument("--out", default="results_private/tables.xlsx")
    args = ap.parse_args()

    keep = [l.strip() for l in open(args.files, encoding="utf-8-sig") if l.strip()]
    res = pd.read_excel(args.results, sheet_name=None)
    ev = pd.read_excel(args.eval, sheet_name=None)
    per = ev["По рассказам"]
    per = per[per.file_name.isin(keep) & per.model.isin(MODELS)]
    pairs = ev["Сопоставление"]
    pairs = pairs[pairs.file_name.isin(keep) & pairs.model.isin(MODELS)]
    mp = pd.read_csv(args.map, encoding="utf-8-sig").fillna("")
    f2s = dict(zip(mp.file_name, mp.Scode))
    gold = E.load_gold_v1(args.gold)
    reg = res["Реестр"].set_index("file_name")
    status = res["Статусы"]
    status = status[status.file_name.isin(keep) & status.model.isin(MODELS) & (status.rep == 1)]
    pred = pd.concat([res[p] for p in ("P0", "P1", "P2", "P1fs") if p in res], ignore_index=True)
    pred = pred[pred.file_name.isin(keep) & pred.model.isin(MODELS) & (pred.rep == 1)]
    T = collections.OrderedDict()

    # ---------------- 1. Выборка
    rows = []
    for f in keep:
        sc = f2s.get(f)
        g = gold[gold.Scode == sc]
        spk = E.load_speakers(args.speakers, sc)
        yr = re.search(r"(19\d\d)", f)
        rows.append(dict(file_name=f, Scode=sc, период=int(g["Период"].iloc[0]) if len(g) else np.nan,
                         год=int(g["Год написания"].iloc[0]) if len(g) else (int(yr.group(1)) if yr else np.nan),
                         слов=reg.loc[f, "n_words"] if f in reg.index else np.nan,
                         знаков=reg.loc[f, "n_chars"] if f in reg.index else np.nan,
                         **{"персонажей v1": len(g), "главных v1": int((g["Главный герой"].astype(str).str.lower() == "да").sum()),
                            "говорящих P1v2": len(spk) if spk is not None else np.nan}))
    sample = pd.DataFrame(rows)
    T["1а Выборка по рассказам"] = sample
    agg = sample.groupby("период").agg(рассказов=("file_name", "size"), годы_от=("год", "min"),
                                       годы_до=("год", "max"), слов_медиана=("слов", "median"),
                                       слов_мин=("слов", "min"), слов_макс=("слов", "max"),
                                       персонажей_v1=("персонажей v1", "sum"),
                                       главных_v1=("главных v1", "sum"),
                                       говорящих_P1v2=("говорящих P1v2", "sum")).reset_index()
    tot = agg.sum(numeric_only=True).astype(object)
    tot["период"] = "всего"
    tot["годы_от"], tot["годы_до"] = agg.годы_от.min(), agg.годы_до.max()
    tot["слов_медиана"] = sample["слов"].median()
    tot["слов_мин"], tot["слов_макс"] = sample["слов"].min(), sample["слов"].max()
    T["1б Выборка по периодам"] = pd.concat([agg, tot.to_frame().T], ignore_index=True)

    # ---------------- 2. Два эталона: v1 (Иванова) и P1v2 (говорящие из «Кто»)
    rows, miss_rows = [], []
    for f in keep:
        sc = f2s.get(f)
        g = gold[gold.Scode == sc]
        spk = E.load_speakers(args.speakers, sc)
        if spk is None:
            continue
        gl = [(r["Персонаж"], E.name_set(r["Персонаж"], r["Полное имя"])) for _, r in g.iterrows()]
        sl = [(s, E.name_set(s)) for s in spk]
        pr, fn, fp, dup = E.match(gl, sl)
        fp = list(fp) + list(dup)      # говорящему не досталось пары в таблице
        rows.append(dict(file_name=f, v1=len(gl), P1v2=len(sl), общих=len(pr),
                         **{"говорящих нет в v1": len(fp), "в v1, но не говорят": len(fn)}))
        for pi in fp:
            miss_rows.append(dict(file_name=f, Scode=sc, говорящий=sl[pi][0], реплик=spk[sl[pi][0]]))
    gg = pd.DataFrame(rows)
    pp = gg.assign(период=gg.file_name.map(dict(zip(sample.file_name, sample["период"]))))
    T["2а Разметки по периодам"] = pp.groupby("период").agg(
        в_обеих=("общих", "sum"), только_P1v2=("говорящих нет в v1", "sum"),
        только_v1=("в v1, но не говорят", "sum")).reset_index()
    s = gg.sum(numeric_only=True)
    T["2 Эталоны v1 и P1v2"] = pd.DataFrame([
        dict(показатель="персонажей в таблице (v1)", значение=int(s.v1)),
        dict(показатель="говорящих в разметке реплик (P1v2)", значение=int(s.P1v2)),
        dict(показатель="совпадают", значение=int(s.общих)),
        dict(показатель="говорящие, которых нет в v1", значение=int(s["говорящих нет в v1"])),
        dict(показатель="доля говорящих, пропущенных в v1",
             значение=rnd(s["говорящих нет в v1"] / s.P1v2)),
        dict(показатель="персонажи v1 без реплик", значение=int(s["в v1, но не говорят"])),
        dict(показатель="рассказов, где v1 пропускает ≥1 говорящего",
             значение=int((gg["говорящих нет в v1"] > 0).sum())),
    ])
    T["2б Говорящие, которых нет в v1"] = pd.DataFrame(miss_rows).sort_values(["реплик"], ascending=False) \
        if miss_rows else pd.DataFrame()

    # ---------------- 3. Основные результаты
    def summary(per_, gold_name, prompts):
        out = []
        for m in MODELS:
            for p in prompts:
                d = per_[(per_.эталон == gold_name) & (per_.model == m) & (per_.prompt == p)]
                if d.empty:
                    continue
                pr_, rc, f1 = f1_of(d)
                lo, hi = boot_ci(d)
                out.append(dict(модель=LABEL[m], промпт=p, рассказов=d.file_name.nunique(),
                                TP=int(d.TP.sum()), FP=int(d.FP.sum()), FN=int(d.FN.sum()),
                                точность=rnd(pr_), полнота=rnd(rc), F1=rnd(f1),
                                **{"F1 95% ДИ": f"{lo:.3f}–{hi:.3f}",
                                   "найдено (сред. на рассказ)": rnd(d.модель_n.mean(), 1)}))
        return pd.DataFrame(out)

    T["3а Все участники (v1)"] = summary(per, "v1", ["P0", "P1", "P2", "P1fs"])
    T["3б Говорящие (P1v2)"] = summary(per, "P1v2", ["P1", "P1fs", "P2 (говорящие)"])
    if args.eval_empty:
        pe = pd.read_excel(args.eval_empty, sheet_name="По рассказам")
        pe = pe[pe.file_name.isin(keep) & pe.model.isin(MODELS)]
        T["3в Отказы = пустой ответ"] = pd.concat(
            [summary(pe, "v1", ["P0", "P1", "P2"]).assign(эталон="v1"),
             summary(pe, "P1v2", ["P1", "P1fs"]).assign(эталон="P1v2")])

    # общий набор рассказов: где ни одна модель не отказала ни в одном промпте
    refused = set(status[status.status == "отказ (фильтр)"].file_name)
    common = [f for f in keep if f not in refused]
    pc = per[per.file_name.isin(common)]
    T["3г Говорящие, без отказов"] = summary(pc, "P1v2", ["P1", "P1fs"]).assign(
        примечание=f"{len(common)} рассказов без единого отказа модерации")

    # ---------------- 4. Попарные сравнения
    cmp = []
    for m in MODELS:
        cmp.append(paired(per, "v1", (m, "P0"), (m, "P2"), "критерий: P0 → P2"))
        cmp.append(paired(per, "v1", (m, "P0"), (m, "P1"), "критерий: P0 → P1"))
    for p, g_ in [("P1", "P1v2"), ("P1fs", "P1v2"), ("P2", "v1"), ("P0", "v1")]:
        cmp.append(paired(per, g_, ("yc-deepseek-nothink", p), ("yc-deepseek-think", p),
                          f"рассуждение: выкл → вкл ({p})"))
    for m in ["gigachat-2-max", "yc-yandexgpt-5.1", "yc-deepseek-nothink", "yc-deepseek-think"]:
        cmp.append(paired(per, "P1v2", (m, "P1"), (m, "P1fs"), "примеры: P1 → P1fs"))
    T["4а Эффекты (попарно)"] = pd.DataFrame([c for c in cmp if c])
    rk = []
    for a, b in itertools.combinations(MODELS, 2):
        r = paired(per, "P1v2", (a, "P1"), (b, "P1"), "модели, P1")
        if r:
            rk.append(r)
    T["4б Модели попарно (P1)"] = pd.DataFrame(rk)

    # ---------------- 5. Стратификация
    meta = sample.set_index("file_name")
    per = per.join(meta[["слов", "персонажей v1", "говорящих P1v2"]], on="file_name")
    per["длина"] = pd.qcut(per["слов"].rank(method="first"), 3, labels=["короткие", "средние", "длинные"])
    per["населённость"] = pd.qcut(per["персонажей v1"].rank(method="first"), 3,
                                  labels=["мало персонажей", "средне", "много персонажей"])
    strat = []
    for col in ["период", "длина", "населённость"]:
        for (m, p, g_), d in per.groupby(["model", "prompt", "эталон"]):
            if (g_, p) not in [("P1v2", "P1"), ("v1", "P2")]:
                continue
            for k, dd in d.groupby(col, observed=True):
                pr_, rc, f1 = f1_of(dd)
                strat.append(dict(разрез=col, группа=k, эталон=g_, промпт=p, модель=LABEL[m],
                                  рассказов=dd.file_name.nunique(), точность=rnd(pr_),
                                  полнота=rnd(rc), F1=rnd(f1)))
    st = pd.DataFrame(strat)
    T["5а Разрезы (длинно)"] = st
    T["5б Разрезы (F1, P1 vs P1v2)"] = st[st.эталон == "P1v2"].pivot_table(
        index=["разрез", "группа"], columns="модель", values="F1", observed=True).reset_index()
    bounds = []
    for col, lab in [("слов", "длина"), ("персонажей v1", "населённость")]:
        q = sample[col].rank(method="first")
        cut = pd.qcut(q, 3, labels=False)
        for k in range(3):
            v = sample.loc[cut == k, col]
            bounds.append(dict(разрез=lab, группа=k + 1, от=v.min(), до=v.max(), рассказов=len(v)))
    T["5в Границы групп"] = pd.DataFrame(bounds)
    roles = ev["Полнота по ролям (v1)"]
    roles = roles[roles.model.isin(MODELS)].copy()
    roles["модель"] = roles.model.map(LABEL)
    T["5г Полнота по ролям (v1)"] = roles.drop(columns="model")
    note_roles = "Полнота по ролям посчитана evaluate.py на тех же рассказах (--files)."

    # ---------------- 6. Анализ ошибок
    key = ["file_name", "model", "prompt", "Персонаж"]
    pinfo = pred.drop_duplicates(key).set_index(key)[["Речь", "Участие", "Кто он"]]
    err = []
    fp = pairs[pairs["итог"].isin(["лишний (FP)", "дубль"])].copy()
    for _, r in fp.iterrows():
        prm = r.prompt if not str(r.prompt).startswith("P2") else "P2"
        k = (r.file_name, r.model, prm, r["персонаж модели"])
        info = pinfo.loc[k] if k in pinfo.index else None
        name = E.norm(r["персонаж модели"])
        who = E.norm(info["Кто он"]) if info is not None else ""
        if r["итог"] == "дубль":
            cat = "дубль (тот же персонаж дважды)"
        elif COLLECTIVE_RX.search(name):
            cat = "коллективный/неопределённый"
        elif NARRATOR_RX.search(name) or NARRATOR_RX.search(who):
            cat = "рассказчик/автор"
        elif info is not None and str(info["Участие"]).startswith("только"):
            cat = "только упоминается"
        elif r.эталон == "P1v2" and info is not None and str(info["Речь"]) in ("нет", "косвенная"):
            cat = "не говорит прямой речью"
        else:
            cat = "прочее (вероятный пропуск эталона или имя не сопоставилось)"
        err.append(dict(эталон=r.эталон, model=r.model, prompt=r.prompt, категория=cat))
    err = pd.DataFrame(err)
    T["6а Лишние (FP) по типам"] = (err.groupby(["эталон", "prompt", "категория"]).size()
                                    .unstack(0).fillna(0).astype(int).reset_index())
    T["6б Лишние (FP) по моделям"] = (err[(err.эталон == "P1v2") & (err.prompt == "P1")]
                                      .assign(модель=lambda d: d.model.map(LABEL))
                                      .pivot_table(index="категория", columns="модель",
                                                   aggfunc="size", fill_value=0).reset_index())
    # консенсусные «лишние»: ≥4 из 6 моделей нашли, эталон P1v2 — нет
    cons = []
    fpp = pairs[(pairs["итог"] == "лишний (FP)") & (pairs.prompt == "P1") & (pairs.эталон == "P1v2")]
    for f, d in fpp.groupby("file_name"):
        clusters = []
        for _, r in d.iterrows():
            ns = E.name_set(r["персонаж модели"])
            for c in clusters:
                if E.similar(c["names"], ns) >= 0.8:
                    c["models"].add(r.model); c["names"] |= ns; break
            else:
                clusters.append(dict(names=set(ns), models={r.model}, name=r["персонаж модели"]))
        for c in clusters:
            if len(c["models"]) >= 4:
                cons.append(dict(file_name=f, Scode=f2s.get(f), персонаж=c["name"],
                                 моделей=len(c["models"]), варианты="; ".join(sorted(c["names"]))))
    T["6в Кандидаты в пропуски эталона"] = pd.DataFrame(cons).sort_values(
        ["моделей", "file_name"], ascending=[False, True]) if cons else pd.DataFrame()
    # пропуски (FN), которые не нашла ни одна модель
    fnp = pairs[(pairs["итог"] == "пропуск (FN)") & (pairs.prompt == "P1") & (pairs.эталон == "P1v2")]
    allm = fnp.groupby(["file_name", "персонаж эталона"]).model.nunique()
    allm = allm[allm == len(MODELS)].reset_index()[["file_name", "персонаж эталона"]]
    T["6г Говорящие, пропущенные всеми"] = allm

    # ---------------- 7. Согласие моделей между собой (P1)
    lists = {}
    for (f, m), d in pred[pred.prompt == "P1"].groupby(["file_name", "model"]):
        lists[(f, m)] = [(r["Персонаж"], E.name_set(r["Персонаж"], r["Полное имя"],
                                                     r["Варианты именования"])) for _, r in d.iterrows()]
    agree = []
    for a, b in itertools.combinations(MODELS, 2):
        tp = fp_ = fn_ = 0
        for f in keep:
            if (f, a) in lists and (f, b) in lists:
                pr_, fn, fp, dp = E.match(lists[(f, a)], lists[(f, b)]); fp = list(fp) + list(dp)
                tp, fp_, fn_ = tp + len(pr_), fp_ + len(fp), fn_ + len(fn)
        agree.append(dict(A=LABEL[a], B=LABEL[b], **{"F1 между моделями": rnd(E.prf(tp, fp_, fn_)[2])}))
    ag = pd.DataFrame(agree)
    T["7 Согласие моделей (P1)"] = ag
    m_vs_gold = T["3б Говорящие (P1v2)"]
    T["7б Сводка согласия"] = pd.DataFrame([
        dict(показатель="F1 модель–модель, медиана", значение=rnd(ag["F1 между моделями"].median())),
        dict(показатель="F1 модель–модель, мин–макс",
             значение=f'{ag["F1 между моделями"].min():.3f}–{ag["F1 между моделями"].max():.3f}'),
        dict(показатель="F1 модель–эталон P1v2 (P1), медиана",
             значение=rnd(m_vs_gold[m_vs_gold.промпт == "P1"].F1.median())),
    ])

    # ---------------- 8. Отказы модерации
    ref = status[status.status == "отказ (фильтр)"]
    rt = (ref.groupby(["model", "prompt"]).size().unstack(fill_value=0)
          .reindex(MODELS).fillna(0).astype(int))
    rt.index = [LABEL[m] for m in rt.index]
    rt["рассказов с отказом"] = [ref[ref.model == m].file_name.nunique() for m in MODELS]
    T["8а Отказы модерации"] = rt.reset_index().rename(columns={"index": "модель"})
    T["8б Отказы по рассказам"] = (ref.assign(модель=ref.model.map(LABEL))
                                   .pivot_table(index="file_name", columns="модель",
                                                values="prompt", aggfunc=lambda s: ", ".join(sorted(s)))
                                   .reset_index())

    # ---------------- 9. Ресурсы
    st_ = status[status.status.isin(["ok", "частично"])].copy()
    rs = []
    for (m, p), d in st_.groupby(["model", "prompt"]):
        cost = np.nan
        if m in PRICES:
            pin, pout = PRICES[m]
            cost = ((d.prompt_tokens.fillna(0) * pin + d.completion_tokens.fillna(0) * pout) / 1000)
        rs.append(dict(модель=LABEL[m], промпт=p, запросов=len(d),
                       **{"вход, токенов (сред.)": rnd(d.prompt_tokens.mean(), 0),
                          "выход, токенов (сред.)": rnd(d.completion_tokens.mean(), 0),
                          "из них рассуждение (сред.)": rnd(d.reasoning_tokens.mean(), 0),
                          "₽ за запрос (сред.)": rnd(cost.mean(), 2) if m in PRICES else np.nan,
                          "₽ всего": rnd(cost.sum(), 0) if m in PRICES else np.nan,
                          "ответов «частично»": int((d.status == "частично").sum())}))
    T["9 Ресурсы и стоимость"] = pd.DataFrame(rs)

    # ---------------- 10. Атрибуты
    if args.attrs:
        at = pd.read_excel(args.attrs, sheet_name=None)
        s_ = at["Сводка"]
        s_ = s_[s_.model.isin(MODELS)].copy()
        s_["модель"] = s_.model.map(LABEL)
        T["10а Атрибуты (P2)"] = s_[s_.prompt == "P2"].drop(columns="model")
        T["10б Атрибуты, точность (P2)"] = s_[s_.prompt == "P2"].pivot_table(
            index=["атрибут", "режим"], columns="модель", values="точность").reset_index()
        T["10в Атрибуты, среди заполненных"] = s_[(s_.prompt == "P2") & (s_.режим != "strict") |
                                                 (s_.prompt == "P2") & s_.атрибут.isin(["Пол"])] \
            .pivot_table(index="атрибут", columns="модель", values="точность среди заполненных").reset_index()
        T["10г Атрибуты, заполненность"] = s_[(s_.prompt == "P2")].pivot_table(
            index="атрибут", columns="модель", values="заполнено моделью").reset_index()
        T["10д Атрибуты, базовая линия"] = at["Базовая линия"]

    # ---------------- запись
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    contents = [dict(лист=k, строк=len(v)) for k, v in T.items()]
    notes = pd.DataFrame({"Примечания": [
        f"Выборка: {len(keep)} рассказов ({args.files}). Повтор: 1 (rep=1).",
        "v1 — таблица персонажей, нормализованная О.Ю. Ивановой.",
        "P1v2 — говорящие из разметки реплик (поле «Кто», тип «Р»), без групповых голосов.",
        "P2 (говорящие) — ответ P2, оставлены персонажи с речью «прямая»/«мысли».",
        "F1 — микро-усреднение по персонажам; 95% ДИ — бутстреп по рассказам (2000).",
        "Попарные сравнения — на общих рассказах; p — доля бутстреп-выборок с обратным знаком ×2.",
        "Отказы модерации в основных таблицах исключены; лист «3в» — отказ = пустой ответ.",
        note_roles,
        "Стоимость — по тарифам Yandex AI Studio (₽ за 1000 токенов): YandexGPT 5.1 Pro 0,8/0,8; "
        "DeepSeek V4.1 Flash 0,3 вход / 0,5 выход. Groq и GigaChat — бесплатный тариф."]})
    with pd.ExcelWriter(args.out, engine="openpyxl") as w:
        pd.concat([notes, pd.DataFrame(contents)], axis=1).to_excel(w, sheet_name="Содержание", index=False)
        for k, v in T.items():
            v.to_excel(w, sheet_name=k[:31], index=False)
        for ws in w.book.worksheets:
            for col in ws.columns:
                width = max(len(str(c.value or "")) for c in col[:60])
                ws.column_dimensions[col[0].column_letter].width = min(max(10, width + 2), 60)
            ws.freeze_panes = "A2"
    print("->", args.out)


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    main()
