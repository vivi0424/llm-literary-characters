#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Оценка извлечения персонажей: сопоставление имён, точность, полнота, F1, разбивки.

Две экспертные разметки (в таблицах результатов обозначены v1 и P1v2):
  v1   — таблица персонажей (data/private/characters_table.xlsx);
  P1v2 — разметка реплик: говорящие из поля «Кто» в предложениях типа «Р»
         (data/private/speakers_raw.csv). Групповые голоса исключены, разные обозначения
         одного лица объединены (data/private/speaker_decisions.csv).

Экспертные разметки в репозиторий не входят, см. docs/data.md.

Запуск (из корня репозитория):
  python src/evaluate.py --results data/model_answers.xlsx --gold data/private/characters_table.xlsx \
      --speakers data/private/speakers_raw.csv --map data/scode_map.csv --files data/stories70.txt \
      --out results_private/evaluation.xlsx

P0, P1, P2 сравниваются с v1; P1 (и P2, отфильтрованный по полю «Речь») — с P1v2.
Имена сопоставляются автоматически, один к одному: точное совпадение, общее значимое
слово или сходство строк не ниже 0,8. Повторно названный персонаж («дубль») считается
ошибкой. Все пары — на листе «Сопоставление».
"""
import argparse
import collections
import difflib
import os
import random
import re

import pandas as pd

COLLECTIVE = {"все", "толпа", "люди", "женщины", "мужики", "бабы", "голоса", "хор",
              "солдаты", "гости", "дети", "публика", "кто-то", "голос", "несколько голосов",
              "крестьяне", "рабочие", "присутствующие"}
NONHUMAN = {"ветер", "волны", "море", "лес", "собака", "кошка", "птица", "часы"}
# слишком общие слова: их совпадение само по себе не означает один персонаж
GENERIC = {"человек", "молодой", "молодая", "старый", "старая", "другой", "другая",
           "какой-то", "какая-то", "первый", "второй", "третий", "один", "одна",
           "господин", "госпожа", "барыня", "барин", "женщина", "мужчина",
           "рассказчика", "рассказчицы", "героя", "героини", "нарратора"}
# Повествователь от 1-го лица: разметчики пишут «главный герой» или «рассказчик»
# (так велит шаблон таблицы, см. Иванова 2021), модели — «рассказчик» или «я».
NARRATOR = {"рассказчик", "рассказчица", "главный герой", "главная героиня",
            "нарратор", "повествователь", "повествовательница", "автор", "я"}
NARR_TOKEN = "@повествователь"


def _private_labels():
    """Дополнительные метки из самой разметки (data/private/extra_labels.csv: вид, метка)."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "private", "extra_labels.csv")
    if os.path.exists(path):
        for _, r in pd.read_csv(path, encoding="utf-8-sig").iterrows():
            {"групповой": COLLECTIVE, "повествователь": NARRATOR}[r["вид"]].add(r["метка"])


_private_labels()
MODELS_DEFAULT = ["gpt-oss-120b", "qwen3.8-27b", "gigachat-2-max",
                  "yc-yandexgpt-5.1", "yc-deepseek-nothink", "yc-deepseek-think"]


def norm(s):
    if s is None or (isinstance(s, float) and pd.isna(s)):
        return ""
    s = str(s).lower().replace("ё", "е")
    s = re.sub(r"\(.*?\)", " ", s)                 # пояснения в скобках
    s = re.sub(r"[^\w\s-]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def name_set(*vals):
    out = set()
    for v in vals:
        for part in str(v or "").split(";"):
            n = norm(part)
            if n and n not in ("-", "nan"):
                out.add(n)
    if out & NARRATOR:
        out.add(NARR_TOKEN)
    return out


def similar(a_names, b_names):
    """Сходство двух наборов имён: 1.0 — точное, 0.9 — общее слово, иначе ratio."""
    best = 0.0
    for a in a_names:
        for b in b_names:
            if a == b:
                return 1.0
            ta, tb = set(a.split()), set(b.split())
            common = {t for t in ta & tb if len(t) > 3 and t not in GENERIC}
            if common:
                best = max(best, 0.9)
            best = max(best, difflib.SequenceMatcher(None, a, b).ratio())
    return best


def match(gold, pred, thr=0.8):
    """gold, pred: списки (id, набор имён). -> пары, непарные gold, непарные pred, дубли."""
    cand = []
    for gi, (gid, gn) in enumerate(gold):
        for pi, (pid, pn) in enumerate(pred):
            s = similar(gn, pn)
            if s >= thr:
                # при равном сходстве предпочитаем более близкие по написанию имена
                tie = max(difflib.SequenceMatcher(None, a, b).ratio() for a in gn for b in pn)
                cand.append((s, tie, gi, pi))
    cand.sort(key=lambda c: (-c[0], -c[1], c[2], c[3]))
    cand = [(s, gi, pi) for s, _, gi, pi in cand]
    g_used, p_used, pairs = set(), set(), []
    for s, gi, pi in cand:
        if gi in g_used or pi in p_used:
            continue
        g_used.add(gi)
        p_used.add(pi)
        pairs.append((gi, pi, s))
    dup = {pi for s, gi, pi in cand if pi not in p_used and gi in g_used}
    fn = [gi for gi in range(len(gold)) if gi not in g_used]
    fp = [pi for pi in range(len(pred)) if pi not in p_used and pi not in dup]
    return pairs, fn, fp, sorted(dup)


# ---------------------------------------------------------------------------
def load_gold_v1(path):
    g = pd.read_excel(path, sheet_name="Персонажи")
    g = g[g["Scode"].notna()].copy()
    return g


_SPEAKERS = {}


def speaker_decisions(path=None):
    """speaker_decisions.csv -> {Scode: {обозначение: (действие, с кем)}}."""
    path = path or os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "data", "private", "speaker_decisions.csv")
    out = collections.defaultdict(dict)
    if os.path.exists(path):
        for _, r in pd.read_csv(path, encoding="utf-8-sig").fillna("").iterrows():
            out[r["Scode"]][r["обозначение"]] = (r["действие"], r["с кем"])
    return out


def load_speakers(path, scode):
    """Говорящие рассказа: {"имя; вариант; …": число предложений} без групповых голосов."""
    if path not in _SPEAKERS:
        _SPEAKERS[path] = pd.read_csv(path, encoding="utf-8-sig")
    d = _SPEAKERS[path]
    d = d[d["Scode"] == scode]
    if d.empty:
        return None
    spk = dict(zip(d["кто"], d["предложений"].astype(int)))
    spk = {s: n for s, n in spk.items() if s not in COLLECTIVE and s not in NONHUMAN}
    dec = speaker_decisions().get(scode, {})
    names, cnt = {}, collections.Counter()
    for s, n in spk.items():
        act, to = dec.get(s, ("", ""))
        if act == "исключить":
            continue
        head = to if act == "объединить" else s
        names.setdefault(head, [])
        if s not in names[head]:
            names[head].insert(0, s) if s == head else names[head].append(s)
        cnt[head] += n
    for s, (act, to) in dec.items():              # имя того же персонажа в таблице персонажей
        if act == "синоним" and s in names:
            names[s].append(to)
    return {"; ".join(v): cnt[h] for h, v in names.items()}


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def bootstrap(per_story, n=2000, seed=42):
    """per_story: список (tp, fp, fn). -> 95% ДИ для F1 (ресэмплинг рассказов)."""
    rnd = random.Random(seed)
    fs = []
    for _ in range(n):
        s = [per_story[rnd.randrange(len(per_story))] for _ in per_story]
        tp, fp, fn = (sum(x[i] for x in s) for i in range(3))
        fs.append(prf(tp, fp, fn)[2])
    fs.sort()
    return fs[int(0.025 * n)], fs[int(0.975 * n)]


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="data/model_answers.xlsx")
    ap.add_argument("--gold", default="data/private/characters_table.xlsx")
    ap.add_argument("--speakers", default="data/private/speakers_raw.csv", help="говорящие из разметки реплик")
    ap.add_argument("--map", default="data/scode_map.csv")
    ap.add_argument("--models", nargs="+", default=MODELS_DEFAULT)
    ap.add_argument("--out", default="results_private/evaluation.xlsx")
    ap.add_argument("--files", help="ограничить оценку списком файлов")
    ap.add_argument("--refusals", choices=["exclude", "empty"], default="exclude",
                    help="отказы модерации: исключить из подсчёта или считать пустым ответом")
    args = ap.parse_args()

    res = pd.read_excel(args.results, sheet_name=None)
    pred = pd.concat([res[p] for p in ("P0", "P1", "P2", "P1fs", "P3") if p in res],
                     ignore_index=True)
    pred = pred[pred["model"].isin(args.models) & (pred["rep"] == 1)]
    if args.files:
        keep = {l.strip() for l in open(args.files, encoding="utf-8-sig") if l.strip()}
        pred = pred[pred["file_name"].isin(keep)]
    status = res["Статусы"]
    status = status[status["rep"] == 1]
    ok_status = ["ok", "частично"] + (["отказ (фильтр)"] if args.refusals == "empty" else [])
    if args.files:
        status = status[status["file_name"].isin(keep)]
    done = status[status["status"].isin(ok_status)]
    refusals = (status[status["status"] == "отказ (фильтр)"]
                .groupby(["model", "prompt"]).size().rename("отказов").reset_index())

    mp = pd.read_csv(args.map, encoding="utf-8-sig").fillna("")
    f2s = dict(zip(mp.file_name, mp.Scode))
    gold = load_gold_v1(args.gold)
    period = gold.groupby("Scode")["Период"].first().to_dict()

    gold_v1, gold_p1 = {}, {}
    for f, sc in f2s.items():
        if not sc:
            continue
        g = gold[gold.Scode == sc]
        gold_v1[f] = [(r["Персонаж"], name_set(r["Персонаж"], r["Полное имя"]),
                       "главный" if str(r["Главный герой"]).strip() == "да" else "не главный")
                      for _, r in g.iterrows()]
        if args.speakers:
            spk = load_speakers(args.speakers, sc)
            if spk is not None:
                gold_p1[f] = [(s, name_set(s), "") for s in spk]

    summary, per_story_rows, pairs_rows = [], [], []
    stats = collections.defaultdict(list)          # (model, prompt, gold) -> [(tp,fp,fn)]
    role_stats = collections.defaultdict(lambda: [0, 0])   # recall по ролям v1
    # сюда попадают и запуски с 0 персонажей (их нет в pred) — берём из «Статусов»
    for _, st in done.iterrows():
        f, model, prompt = st["file_name"], st["model"], st["prompt"]
        if model not in args.models:
            continue
        g = pred[(pred.file_name == f) & (pred.model == model) & (pred.prompt == prompt)]
        plist = [(r["Персонаж"], name_set(r["Персонаж"], r["Полное имя"],
                                          r["Варианты именования"]), str(r.get("Речь", "")))
                 for _, r in g.iterrows()]
        targets = []
        if f in gold_v1:
            targets.append(("v1", gold_v1[f], plist))
        if f in gold_p1 and prompt in ("P1", "P1fs", "P2"):
            pl = plist if prompt != "P2" else [p for p in plist if p[2] in ("прямая", "мысли")]
            targets.append(("P1v2", gold_p1[f], pl))
        for gname, gl, pl in targets:
            pairs, fn, fp, dup = match([(x[0], x[1]) for x in gl], [(x[0], x[1]) for x in pl])
            tp = len(pairs)
            key = (model, prompt if not (gname == "P1v2" and prompt == "P2") else "P2 (говорящие)", gname)
            stats[key].append((tp, len(fp) + len(dup), len(fn)))   # дубль — тоже лишняя строка
            per_story_rows.append(dict(file_name=f, Scode=f2s.get(f), период=period.get(f2s.get(f)),
                                       model=model, prompt=key[1], эталон=gname,
                                       эталон_n=len(gl), модель_n=len(pl), TP=tp, FP=len(fp) + len(dup),
                                       FN=len(fn), дубли=len(dup)))
            for gi, pi, s in pairs:
                pairs_rows.append([f, model, key[1], gname, gl[gi][0], pl[pi][0], round(s, 2), "совпадение"])
                if gname == "v1":
                    role_stats[(model, prompt, gl[gi][2])][0] += 1
            for gi in fn:
                pairs_rows.append([f, model, key[1], gname, gl[gi][0], "", "", "пропуск (FN)"])
                if gname == "v1":
                    role_stats[(model, prompt, gl[gi][2])][1] += 1
            for pi in fp:
                pairs_rows.append([f, model, key[1], gname, "", pl[pi][0], "", "лишний (FP)"])
            for pi in dup:
                pairs_rows.append([f, model, key[1], gname, "", pl[pi][0], "", "дубль"])

    for (model, prompt, gname), lst in sorted(stats.items()):
        tp, fp, fn = (sum(x[i] for x in lst) for i in range(3))
        p, r, f1 = prf(tp, fp, fn)
        lo, hi = bootstrap(lst)
        summary.append(dict(эталон=gname, model=model, prompt=prompt, рассказов=len(lst),
                            TP=tp, FP=fp, FN=fn, точность=round(p, 3), полнота=round(r, 3),
                            F1=round(f1, 3), F1_ДИ95=f"{lo:.3f}–{hi:.3f}"))
    roles = [dict(model=m, prompt=p, роль=ro, найдено=v[0], пропущено=v[1],
                  полнота=round(v[0] / (v[0] + v[1]), 3) if sum(v) else None)
             for (m, p, ro), v in sorted(role_stats.items())]
    ps = pd.DataFrame(per_story_rows)
    by_period = (ps.groupby(["эталон", "model", "prompt", "период"])[["TP", "FP", "FN"]].sum()
                 .reset_index())
    by_period[["точность", "полнота", "F1"]] = by_period.apply(
        lambda r: pd.Series([round(x, 3) for x in prf(r.TP, r.FP, r.FN)]), axis=1)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with pd.ExcelWriter(args.out, engine="openpyxl") as xw:
        pd.DataFrame(summary).to_excel(xw, sheet_name="Сводка", index=False)
        refusals.to_excel(xw, sheet_name="Отказы модерации", index=False)
        pd.DataFrame(roles).to_excel(xw, sheet_name="Полнота по ролям (v1)", index=False)
        by_period.to_excel(xw, sheet_name="По периодам", index=False)
        ps.to_excel(xw, sheet_name="По рассказам", index=False)
        pd.DataFrame(pairs_rows, columns=["file_name", "model", "prompt", "эталон", "персонаж эталона",
                                          "персонаж модели", "сходство", "итог"]
                     ).to_excel(xw, sheet_name="Сопоставление", index=False)
    print(pd.DataFrame(summary).to_string(index=False))
    print(f"\n-> {args.out}")
    have = set(done["file_name"])
    print(f"Оценено рассказов: эталон v1 — {len(have & set(gold_v1))}, "
          f"P1v2 (из «Кто») — {len(have & set(gold_p1))}; "
          f"отказы: {'исключены' if args.refusals == 'exclude' else 'как пустой ответ'}")


if __name__ == "__main__":
    main()
