# -*- coding: utf-8 -*-
"""
Оценка атрибутов персонажей: значения модели «как в тексте» -> категории Ивановой.

Пары «персонаж модели — персонаж эталона» берутся тем же сопоставлением имён, что в
evaluate.py (эталон v1, таблица Ивановой). Для каждой пары сравниваются:

  Пол            м | ж | н
  Возраст        д (<12) | п (12–16) | м (17–25) | з (26–45) | с (>45) | н
  Семейное пол.  ж (женат/замужем) | о (не в отношениях) | д (ребёнок) | в (вдов.) | н
  Соц. происх.   высокое | среднее | низкое | н
  Профессия      38 категорий Ивановой | неизвестно
  Главный герой  да | нет   (у модели: уровень «главный»)

Нормализация сырых значений модели — правила + словарь профессий
(data/private/profession_dictionary.csv: «профессия частная» -> «профессия общая» по большинству
строк таблицы персонажей всего проекта). Что правила не разобрали, попадает в словарь
атрибутов (--dict-out) со статусом «?»; его жёлтую колонку «Решение» можно заполнить
вручную и передать через --decisions.

Два режима для пустых значений модели («-»):
  ivanova — как в нормализации Ивановой: пустой возраст -> «з», пустое соц.
            происхождение -> «среднее», пустое сем. положение ребёнка -> «д»;
  strict  — пустое значение модели = «н» (не указано).

Экспертные разметки и словарь профессий в репозиторий не входят, см. docs/data.md.

Запуск (из корня репозитория):
  python src/attributes.py --files data/stories70.txt
"""
import argparse
import collections
import re

import numpy as np
import pandas as pd

import evaluate as E

ATTRS = ["Пол", "Возраст", "Семейное положение", "Соц. происхождение", "Профессия",
         "Главный герой"]
GOLD_COL = {"Пол": "Пол", "Возраст": "Возраст", "Семейное положение": "Семейное положение",
            "Соц. происхождение": "Соц. происхождение", "Профессия": "Профессия общая",
            "Главный герой": "Главный герой"}
DEFAULTS = {"Возраст": "з", "Соц. происхождение": "среднее"}
UNRESOLVED = "?"


def low(v):
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return ""
    s = str(v).strip().lower().replace("ё", "е")
    return "" if s in ("-", "—", "nan", "*", "") else s


# ---------------------------------------------------------------------------
# Пол
def norm_gender(raw):
    s = low(raw)
    if not s:
        return "н", "пусто"
    if s in ("м", "муж", "мужской") or s.startswith("м") and len(s) <= 3 and "ж" not in s:
        return "м", "правило"
    if s in ("ж", "жен", "женский", "ж*"):
        return "ж", "правило"
    if s.startswith("неизв"):
        return "н", "правило"
    return UNRESOLVED, "не разобрано"


# ---------------------------------------------------------------------------
# Возраст
TEENS = [("одиннадцат", 11), ("двенадцат", 12), ("тринадцат", 13), ("четырнадцат", 14),
         ("пятнадцат", 15), ("шестнадцат", 16), ("семнадцат", 17), ("восемнадцат", 18),
         ("девятнадцат", 19)]
TENS = [("двадцат", 20), ("тридцат", 30), ("сорок", 40), ("сорока", 40),
        ("пятьдесят", 50), ("пятидесят", 50), ("шестьдесят", 60), ("шестидесят", 60),
        ("семьдесят", 70), ("семидесят", 70), ("восемьдесят", 80), ("восьмидесят", 80),
        ("девяност", 90), ("десят", 10)]
UNITS = [("перв", 1), ("один", 1), ("одного", 1), ("втор", 2), ("два", 2), ("двух", 2),
         ("трет", 3), ("три", 3), ("трех", 3), ("четвер", 4), ("четыр", 4), ("пят", 5),
         ("шест", 6), ("седьм", 7), ("сем", 7), ("восьм", 8), ("восем", 8), ("девят", 9)]


def words_to_number(s):
    total, found = 0, False
    for tok in re.findall(r"[а-я]+", s):
        for stem, n in TEENS:
            if tok.startswith(stem):
                total += n; found = True; break
        else:
            for stem, n in TENS:
                if tok.startswith(stem):
                    total += n; found = True; break
            else:
                for stem, n in UNITS:
                    if tok.startswith(stem):
                        total += n; found = True; break
    return total if found else None


def age_group(n):
    if n < 12:
        return "д"
    if n <= 16:
        return "п"
    if n <= 25:
        return "м"
    if n <= 45:
        return "з"
    return "с"


AGE_WORDS = [  # порядок важен: «немолодой» раньше «молод», «старш» не «стар»
    ("немолод", "с"), ("старш", None), ("младш", None),
    ("младен", "д"), ("грудн", "д"), ("ребен", "д"), ("дет", "д"), ("дитя", "д"),
    ("малыш", "д"), ("мальчик", "д"), ("мальчуган", "д"), ("девочк", "д"), ("крошк", "д"),
    ("маленьк", "д"), ("мал", "д"),
    ("подрост", "п"), ("отрок", "п"), ("школьн", "п"), ("гимназист", "п"),
    ("молод", "м"), ("юнош", "м"), ("юн", "м"), ("парен", "м"), ("парн", "м"),
    ("девушк", "м"), ("девиц", "м"), ("студент", "м"),
    ("средн", "з"), ("взросл", "з"), ("зрел", "з"),
    ("пожил", "с"), ("преклон", "с"), ("стар", "с"), ("дед", "с"), ("бабк", "с"),
    ("седой", "с"), ("седая", "с"),
]


def norm_age(raw):
    s = low(raw)
    if not s:
        return "н", "пусто"
    if re.search(r"месяц|недел", s) and re.search(r"\d", s):
        return "д", "правило"
    nums = [float(x.replace(",", ".")) for x in re.findall(r"\d+(?:[.,]\d+)?", s)]
    if nums:
        n = sum(nums[:2]) / len(nums[:2])          # «23-24», «от 6 до 8 лет»
        if re.search(r"под |около|почти", s):
            n -= 0.5
        return age_group(n), "число"
    n = words_to_number(s)
    if n:
        if re.search(r"\bпод\b", s):
            n -= 1
        return age_group(n), "числительное"
    for stem, code in AGE_WORDS:
        if re.search(r"(?<![а-я])" + stem, s):
            if code is None:
                break
            return code, "слово"
    return UNRESOLVED, "не разобрано"


# ---------------------------------------------------------------------------
# Семейное положение
def norm_marital(raw):
    s = low(raw)
    if not s:
        return "н", "пусто"
    if re.search(r"вдов|жена умерла|муж умер|овдов", s):
        return "в", "правило"
    if re.search(r"не женат|не женил|незамуж|не замуж|холост|бобыл|одинок|бессемей|"
                 r"развед|девушк|девка|дева\b|девиц|невест|жених|помолвл|девствен", s):
        return "о", "правило"
    if re.search(r"женат|женил|замуж|жена|муж|семейн|семейств|супруг", s):
        return "ж", "правило"
    return UNRESOLVED, "не разобрано"


# ---------------------------------------------------------------------------
# Социальное происхождение
SOCIAL = [
    ("высокое", r"дворян|княз|княж|княг|граф|барон|барин|барын|барск|помещ|аристократ|"
                r"знатн|генерал|богат|буржу|миллион|фабрикант|заводчик|сановн"),
    ("низкое", r"крестьян|мужик|рабоч|пролетар|батрак|бедн|нищ|низш|из низов|деревен|"
               r"из деревн|бобыл|прислуг|солдатск|ткач|кузнец|сапожн|холоп|крепостн|"
               r"фабричн|мастеров|беспризор|бездом|бродяг|казак|казач|работник|работниц"),
    ("среднее", r"купе|купц|мещан|чиновн|интеллиген|духовен|священ|попов|дьяк|семинар|"
                r"почетн|поверенн|врач|доктор|учител|офицер|зажиточн|обеспечен|кулак|"
                r"городск|служащ|разночин|адвокат|инженер|студент|гимназ"),
]


def norm_social(raw):
    s = low(raw)
    if not s:
        return "н", "пусто"
    if re.search(r"неизвест", s):
        return "н", "правило"
    if re.search(r"средн\w* класс|лавочн|образован", s):
        return "среднее", "правило"
    if re.search(r"ремесл|мужичон|мелкая сошка", s):
        return "низкое", "правило"
    if re.search(r"евре|латыш|татар|поляк|киргиз|немец|немк|цыган|армян|грузин|"
                 r"из местечк|местечко|^из [а-я]+$|беженец", s):
        return "н", "не класс"          # национальность/место: о классе не говорит
    for code, rx in SOCIAL:
        if re.search(rx, s):
            return code, "правило"
    return UNRESOLVED, "не разобрано"


# ---------------------------------------------------------------------------
# Профессия
PROF_EXTRA = {  # частые значения моделей, которых нет в таблице Ивановой
    "кочегар": "рабочий", "масленщик": "рабочий", "кузнец": "рабочий", "сапожник": "рабочий",
    "слесарь": "рабочий", "портной": "рабочий", "мельник": "рабочий", "конюх": "рабочий",
    "работница": "рабочий", "крестьянин": "рабочий", "крестьянка": "рабочий",
    "уборщица": "прислуга", "дьякон": "духовенство", "поп": "духовенство",
    "послушник": "духовенство", "драгун": "военный", "прапорщик": "военный",
    "поручик": "военный", "командир": "военный", "комендант": "военный",
    "брандмайор": "силовые структуры", "пристав": "полиция", "околоточный": "полиция",
    "жандармский ротмистр": "полиция", "следователь": "правосудие",
    "присяжный поверенный": "правосудие", "адвокат": "правосудие",
    "судебный пристав": "правосудие", "телеграфист": "почта", "кондуктор": "транспорт",
    "ямщик": "транспорт", "возница": "транспорт", "извозчик": "транспорт",
    "поэт": "писатель", "драматург": "писатель", "актриса": "театр", "бутафор": "театр",
    "антрепренер": "театр", "фельдшер": "медицина", "врач": "медицина",
    "учительница": "образование", "ученик": "студент", "гимназистка": "студент",
    "приказчик": "торговля", "бухгалтер": "работник конторы",
    "председатель сельсовета": "государственный служащий", "комиссар": "военный",
    "инспектор": "чиновник", "надзиратель": "силовые структуры",
    "лекарь": "медицина", "семинарист": "студент", "учащийся": "студент",
    "школьник": "студент", "примадонна": "театр", "трагик": "театр", "комик": "театр",
    "лавочник": "торговля", "спекулянт": "торговля", "фельетонист": "журналист",
    "домохозяйка": "неизвестно",
}


def load_prof_dict(path):
    """-> словарь и согласованность самой таблицы (доля строк с категорией большинства)."""
    t = pd.read_csv(path, encoding="utf-8-sig")
    d = dict(zip(t["профессия частная"], t["профессия общая"]))
    for k, v in PROF_EXTRA.items():
        d.setdefault(k, v)
    return d, t["из них в этой категории"].sum() / t["строк в таблице"].sum()


def norm_prof(raw, pdict, who=None):
    s = low(raw)
    src = "профессия"
    if not s:
        w = low(who)                               # «Кто он» — только точное совпадение
        for part in re.split(r"[;,]", w):
            part = part.strip()
            if part in pdict:
                return pdict[part], "из «Кто он»"
        return "неизвестно", "пусто"
    parts = [re.sub(r"^(бывший|бывшая|отставной|отставная|старший|младший)\s+", "", p.strip())
             for p in re.split(r"[;,()«»]|\bи\b", s) if p.strip()]
    if any(re.match(r"владел\w* .*(лавк|магазин|торгов)", p) for p in parts):
        return "торговля", src + " (владелец)"
    for p in parts:
        if p in pdict:
            return pdict[p], src
    for p in parts:                                # «бывший солдат», «старший дворник»
        for w in reversed(p.split()):
            if w in pdict:
                return pdict[w], src + " (слово)"
    for p in parts:                                # грубое совпадение по основе
        for w in p.split():
            if len(w) >= 5:
                for k, v in pdict.items():
                    if " " not in k and len(k) >= 5 and k[:5] == w[:5] and abs(len(k) - len(w)) <= 3:
                        return v, src + " (основа)"
    return UNRESOLVED, "не разобрано"


def norm_main(raw):
    s = low(raw)
    return ("да" if s.startswith("главн") else "нет"), "правило"


# ---------------------------------------------------------------------------
def gold_value(attr, v):
    s = low(v)
    if attr == "Главный герой":
        return "да" if s == "да" else "нет"
    if attr == "Профессия":
        return s or "неизвестно"
    return s or "н"


def kappa(a, b):
    labels = sorted(set(a) | set(b))
    if len(labels) < 2:
        return float("nan")
    idx = {l: i for i, l in enumerate(labels)}
    m = np.zeros((len(labels), len(labels)))
    for x, y in zip(a, b):
        m[idx[x], idx[y]] += 1
    n = m.sum()
    po = np.trace(m) / n
    pe = (m.sum(0) * m.sum(1)).sum() / n / n
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def macro_f1(gold, pred):
    labels = sorted(set(gold))
    f = []
    for l in labels:
        tp = sum(g == l and p == l for g, p in zip(gold, pred))
        fp = sum(g != l and p == l for g, p in zip(gold, pred))
        fn = sum(g == l and p != l for g, p in zip(gold, pred))
        f.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return float(np.mean(f)) if f else float("nan")


def boot_acc(df, n=1000, seed=42):
    rng = np.random.default_rng(seed)
    by = [g["верно"].values for _, g in df.groupby("file_name")]
    if len(by) < 2:
        return float("nan"), float("nan")
    acc = []
    for _ in range(n):
        s = [by[i] for i in rng.integers(0, len(by), len(by))]
        c = np.concatenate(s)
        acc.append(c.mean())
    return tuple(np.percentile(acc, [2.5, 97.5]))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="data/model_answers.xlsx")
    ap.add_argument("--gold", default="data/private/characters_table.xlsx")
    ap.add_argument("--prof-dict", default="data/private/profession_dictionary.csv")
    ap.add_argument("--map", default="data/scode_map.csv")
    ap.add_argument("--files")
    ap.add_argument("--models", nargs="+", default=E.MODELS_DEFAULT)
    ap.add_argument("--prompts", nargs="+", default=["P0", "P1", "P2", "P1fs"])
    ap.add_argument("--decisions", help="Словарь_атрибутов.xlsx с заполненной колонкой «Решение»")
    ap.add_argument("--out", default="results_private/attributes.xlsx")
    ap.add_argument("--dict-out", default="results_private/attribute_dictionary.xlsx")
    args = ap.parse_args()

    res = pd.read_excel(args.results, sheet_name=None)
    pred = pd.concat([res[p] for p in args.prompts if p in res], ignore_index=True)
    pred = pred[pred["model"].isin(args.models) & (pred["rep"] == 1)]
    if args.files:
        keep = {l.strip() for l in open(args.files, encoding="utf-8-sig") if l.strip()}
        pred = pred[pred["file_name"].isin(keep)]

    mp = pd.read_csv(args.map, encoding="utf-8-sig").fillna("")
    f2s = dict(zip(mp.file_name, mp.Scode))
    gold = E.load_gold_v1(args.gold)
    pdict, gold_prof_consistency = load_prof_dict(args.prof_dict)

    # ручные решения по словарю
    manual = {}
    if args.decisions:
        dd = pd.read_excel(args.decisions, sheet_name=None)
        for attr, t in dd.items():
            if attr in ATTRS and "Решение" in t:
                for _, r in t.dropna(subset=["Решение"]).iterrows():
                    manual[(attr, low(r["значение модели"]))] = str(r["Решение"]).strip().lower()

    norm_fn = {"Пол": norm_gender, "Возраст": norm_age, "Семейное положение": norm_marital,
               "Соц. происхождение": norm_social, "Главный герой": norm_main}
    pred_col = {"Пол": "Пол", "Возраст": "Возраст", "Семейное положение": "Семейное положение",
                "Соц. происхождение": "Соц. происхождение", "Профессия": "Профессия",
                "Главный герой": "Уровень"}

    def normalize(attr, row):
        raw = row.get(pred_col[attr])
        key = (attr, low(raw))
        if key in manual:
            return manual[key], "вручную"
        if attr == "Профессия":
            return norm_prof(raw, pdict, row.get("Кто он"))
        return norm_fn[attr](raw)

    rows, vocab = [], collections.Counter()
    vocab_auto = {}
    for (f, model, prompt), g in pred.groupby(["file_name", "model", "prompt"]):
        sc = f2s.get(f)
        if not sc:
            continue
        gg = gold[gold.Scode == sc].reset_index(drop=True)
        if gg.empty:
            continue
        gl = [(i, E.name_set(r["Персонаж"], r["Полное имя"])) for i, r in gg.iterrows()]
        g = g.reset_index(drop=True)
        pl = [(i, E.name_set(r["Персонаж"], r["Полное имя"], r["Варианты именования"]))
              for i, r in g.iterrows()]
        pairs, _, _, _ = E.match(gl, pl)
        for gi, pi, s in pairs:
            gr, pr = gg.iloc[gi], g.iloc[pi]
            age_code = None
            for attr in ATTRS:
                raw = pr.get(pred_col[attr])
                code, src = normalize(attr, pr)
                if attr != "Главный герой":
                    vocab[(attr, low(raw))] += 1
                    vocab_auto[(attr, low(raw))] = (code, src)
                if attr == "Возраст":
                    age_code = code
                strict = code
                ivan = code
                if src in ("пусто", "не класс") and attr in DEFAULTS:
                    ivan = DEFAULTS[attr]
                if attr == "Семейное положение" and src == "пусто" and age_code in ("д", "п"):
                    ivan = "д"
                gv = gold_value(attr, gr[GOLD_COL[attr]])
                rows.append(dict(file_name=f, Scode=sc, период=gr["Период"], model=model,
                                 prompt=prompt, атрибут=attr, **{"персонаж эталона": gr["Персонаж"],
                                 "персонаж модели": pr["Персонаж"], "сырое значение": raw,
                                 "источник": src, "модель (strict)": strict,
                                 "модель (ivanova)": ivan, "эталон": gv}))
    d = pd.DataFrame(rows)

    summ = []
    for (model, prompt, attr), t in d.groupby(["model", "prompt", "атрибут"]):
        for mode in ("ivanova", "strict"):
            col = f"модель ({mode})"
            tt = t[t[col] != UNRESOLVED].copy()
            tt["верно"] = (tt[col] == tt["эталон"]).astype(int)
            lo, hi = boot_acc(tt)
            informative = tt[~tt["эталон"].isin(["н", "неизвестно"])]
            summ.append(dict(model=model, prompt=prompt, атрибут=attr, режим=mode,
                             пар=len(t), **{"не разобрано": int((t[col] == UNRESOLVED).sum()),
                             "заполнено моделью": round((t["источник"] != "пусто").mean(), 3),
                             "точность": round(tt["верно"].mean(), 3),
                             "ДИ95": f"{lo:.3f}–{hi:.3f}",
                             "точность среди заполненных": round(
                                 tt[tt["источник"] != "пусто"]["верно"].mean(), 3)
                             if (tt["источник"] != "пусто").any() else np.nan,
                             "точность (эталон не «н»)": round(
                                 (informative[col] == informative["эталон"]).mean(), 3)
                             if len(informative) else np.nan,
                             "каппа": round(kappa(tt["эталон"].tolist(), tt[col].tolist()), 3),
                             "macro-F1": round(macro_f1(tt["эталон"].tolist(), tt[col].tolist()), 3)}))
    summ = pd.DataFrame(summ)
    # «Главный герой» и «Пол» от режима не зависят
    summ = summ[~((summ["атрибут"].isin(["Пол", "Главный герой", "Профессия"])) & (summ["режим"] == "strict"))]

    # базовая линия: всегда самая частая категория эталона
    base = []
    for attr in ATTRS:
        t = d[(d["атрибут"] == attr)].drop_duplicates(["Scode", "персонаж эталона"])
        mc = t["эталон"].value_counts()
        base.append(dict(атрибут=attr, **{"самая частая категория": mc.index[0],
                                          "точность «всегда её»": round(mc.iloc[0] / mc.sum(), 3),
                                          "персонажей эталона": int(mc.sum())}))
    base.append(dict(атрибут="Профессия (согласованность эталона)",
                     **{"самая частая категория": "-",
                        "точность «всегда её»": round(gold_prof_consistency, 3),
                        "персонажей эталона": np.nan}))
    base = pd.DataFrame(base)

    conf = []
    for attr in ATTRS:
        mode = "модель (ivanova)" if attr in DEFAULTS or attr == "Семейное положение" else "модель (strict)"
        t = d[(d["атрибут"] == attr)]
        ct = pd.crosstab([t["model"], t["prompt"], t["эталон"]], t[mode])
        ct.insert(0, "атрибут", attr)
        conf.append(ct.reset_index())
    conf = pd.concat(conf, ignore_index=True)

    vrows = []
    for (attr, val), n in vocab.most_common():
        code, src = vocab_auto[(attr, val)]
        vrows.append(dict(атрибут=attr, **{"значение модели": val or "(пусто)", "частота": n,
                                          "категория (авто)": code, "источник": src,
                                          "Решение": manual.get((attr, val), "")}))
    vdf = pd.DataFrame(vrows)

    with pd.ExcelWriter(args.out, engine="openpyxl") as w:
        summ.to_excel(w, sheet_name="Сводка", index=False)
        base.to_excel(w, sheet_name="Базовая линия", index=False)
        conf.to_excel(w, sheet_name="Матрицы ошибок", index=False)
        d[d["модель (strict)"] != d["эталон"]].to_excel(w, sheet_name="Расхождения", index=False)
        d.to_excel(w, sheet_name="Все пары", index=False)
    write_vocab(vdf, args.dict_out)

    p = summ[(summ.prompt == "P2")].pivot_table(index=["атрибут", "режим"], columns="model",
                                                values="точность")
    with pd.option_context("display.width", 250):
        print(p)
    print("\nНе разобрано правилами (уникальных значений):",
          vdf[vdf["категория (авто)"] == UNRESOLVED].groupby("атрибут").size().to_dict())
    print("->", args.out, "\n->", args.dict_out)


def write_vocab(vdf, path):
    from openpyxl.styles import PatternFill, Font
    with pd.ExcelWriter(path, engine="openpyxl") as w:
        legend = pd.DataFrame({"Как пользоваться": [
            "Каждый лист — один атрибут: уникальные сырые значения моделей с частотой.",
            "«категория (авто)» — что поставили правила; «?» — правила не разобрали.",
            "Чтобы исправить или дополнить, впишите категорию в жёлтую колонку «Решение».",
            "Категории: Пол м/ж/н; Возраст д/п/м/з/с/н; Сем. положение ж/о/д/в/н;",
            "Соц. происхождение высокое/среднее/низкое/н; Профессия — категории Ивановой.",
            "Затем: python attributes.py ... --decisions Словарь_атрибутов.xlsx"]})
        legend.to_excel(w, sheet_name="Инструкция", index=False)
        for attr in [a for a in ATTRS if a != "Главный герой"]:
            t = vdf[vdf["атрибут"] == attr].drop(columns="атрибут")
            t = t.sort_values(["категория (авто)", "частота"], ascending=[True, False],
                              key=lambda s: s.map(lambda v: 0 if v == UNRESOLVED else 1)
                              if s.name == "категория (авто)" else s)
            t.to_excel(w, sheet_name=attr[:31], index=False)
            ws = w.sheets[attr[:31]]
            fill = PatternFill("solid", fgColor="FFFF00")
            col = list(t.columns).index("Решение") + 1
            for r in range(1, len(t) + 2):
                ws.cell(r, col).fill = fill
            ws.cell(1, col).font = Font(bold=True)
            for c, wdt in zip("ABCDE", (45, 9, 18, 16, 14)):
                ws.column_dimensions[c].width = wdt


if __name__ == "__main__":
    main()
