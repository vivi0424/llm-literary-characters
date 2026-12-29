# -*- coding: utf-8 -*-
"""
Рисунки (PNG, 200 dpi) по посчитанным таблицам.

  python src/make_figures.py --tables results/tables.xlsx --out figures
"""
import argparse
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MultipleLocator

import evaluate as E

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
THINK, NOTHINK = "DeepSeek V4.1 Flash (с рассужд.)", "DeepSeek V4.1 Flash (без рассужд.)"
MODELS = [THINK, NOTHINK, "YandexGPT 5.1 Pro", "GigaChat 2 Max", "Qwen3.8-27B", "gpt-oss-120b"]
NAME = {THINK: "DeepSeek с рассуждением", NOTHINK: "DeepSeek без рассуждения"}
COLOR = {"gpt-oss-120b": "#257de0", "Qwen3.8-27B": "#f47230", "GigaChat 2 Max": "#00b894",
         "YandexGPT 5.1 Pro": "#f2a600", NOTHINK: "#ee7fac", THINK: "#008a17"}
MARK = {"gpt-oss-120b": "o", "Qwen3.8-27B": "s", "GigaChat 2 Max": "^",
        "YandexGPT 5.1 Pro": "D", NOTHINK: "v", THINK: "P"}
BLUE = ["#bcd7f7", "#6ea9ea", "#1a5fb0"]            # P0 -> P2 -> P1
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": INK, "axes.edgecolor": "#b0b0b0", "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": .8, "axes.axisbelow": True, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "legend.frameon": False, "figure.dpi": 100})
nm = lambda m: NAME.get(m, m)
num = lambda v, k=2: f"{v:.{k}f}".replace(".", ",")
COMMA = FuncFormatter(lambda v, _: f"{v:.1f}".replace(".", ","))


def save(fig, out, name):
    fig.savefig(os.path.join(out, name), dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("->", name)


def ci(s):
    return [float(x) for x in re.split("–|…", s)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tables", default="results/tables.xlsx")
    ap.add_argument("--gold", default="data/characters_table.xlsx")
    ap.add_argument("--speakers", default="data/speakers_raw.csv")
    ap.add_argument("--out", default="figures")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    T = pd.read_excel(a.tables, sheet_name=None)
    sp = T["3б Говорящие (P1v2)"].set_index(["модель", "промпт"])
    v1 = T["3а Все участники (v1)"].set_index(["модель", "промпт"])

    for t in (sp, v1):                              # без двойного округления в подписях
        t["F1"] = 2 * t.TP / (2 * t.TP + t.FP + t.FN)

    # 1. Говорящие персонажи: F1 с интервалами
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    for i, m in enumerate(MODELS):
        for p, dy, face in (("P1", -.13, COLOR[m]), ("P1fs", .17, "white")):
            if (m, p) not in sp.index:
                continue
            r = sp.loc[(m, p)]
            dy = dy if (m, "P1fs") in sp.index else 0
            lo, hi = ci(r["F1 95% ДИ"])
            ax.plot([lo, hi], [i + dy] * 2, color=COLOR[m], lw=2, solid_capstyle="round", zorder=2)
            ax.plot(r.F1, i + dy, "o", ms=8, mfc=face, mec=COLOR[m], mew=2, zorder=3)
            ax.text(hi + .006, i + dy, num(r.F1), va="center", fontsize=9)
    ax.set_yticks(range(len(MODELS)), [nm(m) for m in MODELS])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: num(v).replace("-", "−")))
    ax.set_xlabel("F1 и 95% доверительный интервал")
    ax.set_title("Поиск говорящих персонажей (промпт P1, разметка реплик)", pad=30)
    ax.legend(handles=[Line2D([], [], marker="o", ls="", ms=8, mfc=MUTED, mec=MUTED, label="P1"),
                       Line2D([], [], marker="o", ls="", ms=8, mfc="white", mec=MUTED, mew=2,
                              label="P1 с двумя примерами")],
              loc="lower left", bbox_to_anchor=(0, 1), ncol=2, borderaxespad=.2)
    save(fig, a.out, "01_f1_speakers.png")

    # 2. Влияние критерия
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    P = [("P0", "P0: критерий не задан"), ("P2", "P2: участники сюжета"), ("P1", "P1: говорящие")]
    for j, (p, lab) in enumerate(P):
        y = np.arange(len(MODELS)) + (j - 1) * .26
        v = [v1.loc[(m, p)].F1 for m in MODELS]
        ax.barh(y, v, height=.24, color=BLUE[j], label=lab)
        for yy, x in zip(y, v):
            ax.text(x + .006, yy, num(x), va="center", fontsize=8.5)
    ax.set_yticks(range(len(MODELS)), [nm(m) for m in MODELS])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, .9)
    ax.xaxis.set_major_formatter(COMMA)
    ax.set_xlabel("F1 (таблица персонажей)")
    ax.set_title("F1 при разных критериях отбора персонажей", pad=30)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncol=3, borderaxespad=.2, columnspacing=1.4)
    save(fig, a.out, "02_criterion_f1.png")

    # 3. Точность и полнота: малые панели, по одной на конфигурацию
    fig, axs = plt.subplots(2, 3, figsize=(10, 6.6), sharex=True, sharey=True)
    for ax, m in zip(axs.flat, MODELS):
        for o in MODELS:
            q = [v1.loc[(o, p)] for p in ("P0", "P2", "P1")]
            ax.plot([r["полнота"] for r in q], [r["точность"] for r in q], color="#d5d5d5", lw=1, zorder=1)
        q = [v1.loc[(m, p)] for p in ("P0", "P2", "P1")]
        ax.plot([r["полнота"] for r in q], [r["точность"] for r in q], color=COLOR[m], lw=2, zorder=2)
        for p, r in zip(("P0", "P2", "P1"), q):
            ax.plot(r["полнота"], r["точность"], "o", ms=8, color=COLOR[m], mec="white", mew=1.5, zorder=3)
            ax.annotate(p, (r["полнота"], r["точность"]), xytext=(-6, -16) if p == "P0" else (8, 5), textcoords="offset points", fontsize=9)
        ax.set_title(nm(m), fontsize=10.5)
        ax.xaxis.set_major_formatter(COMMA)
        ax.yaxis.set_major_formatter(COMMA)
    axs[0, 0].xaxis.set_major_locator(MultipleLocator(.1))
    axs[0, 0].yaxis.set_major_locator(MultipleLocator(.1))
    axs[0, 0].set_xlim(.63, .98)
    axs[0, 0].set_ylim(.44, .82)
    fig.supxlabel("Полнота (таблица персонажей)", fontsize=10)
    fig.supylabel("Точность", fontsize=10)
    fig.suptitle("Явный критерий повышает точность, чаще всего ценой полноты", x=.07, ha="left",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    save(fig, a.out, "03_precision_recall.png")

    # 4. Все парные эффекты
    d = T["4а Эффекты (попарно)"].copy()
    groups = [("Критерий: P0 → P1", d["сравнение"].str.contains("P0 → P1")),
              ("Критерий: P0 → P2", d["сравнение"].str.contains("P0 → P2")),
              ("Рассуждение: выключено → включено", d["сравнение"].str.contains("рассужд")),
              ("Примеры: P1 → P1 с примерами", d["сравнение"].str.contains("примеры"))]
    rows, y, ticks, labs, heads = [], 0, [], [], []
    for title, mask in groups:
        heads.append((y, title))
        y += 1
        for _, r in d[mask].iterrows():
            m, p = r["A"].split(" · ")
            lab = {"P1fs": "P1 с примерами"}.get(p, p) if "рассужд" in title.lower() else nm(m)
            rows.append((y, r["ΔF1 (B−A)"], *ci(r["ДИ95"])))
            ticks.append(y)
            labs.append(("DeepSeek, " + lab) if "Рассужд" in title else lab)
            y += 1
        y += .4
    fig, ax = plt.subplots(figsize=(8.2, 8.4))
    ax.axvline(0, color=MUTED, lw=1)
    for yy, v, lo, hi in rows:
        sig = lo > 0 or hi < 0
        c = "#1a5fb0" if sig else "#9a9a9a"
        ax.plot([lo, hi], [yy, yy], color=c, lw=2, solid_capstyle="round")
        ax.plot(v, yy, "o", ms=7, color=c if sig else "white", mec=c, mew=2)
        ax.text(.19, yy, ("+" if v >= 0 else "−") + num(abs(v), 3), va="center", ha="left", fontsize=9)
    for yy, t in heads:
        ax.text(-.055, yy, t, fontweight="bold", va="center", fontsize=10,
                bbox=dict(fc="white", ec="none", pad=1.5))
    ax.set_yticks(ticks, labs)
    ax.set_ylim(y - .6, -.7)
    ax.set_xlim(-.055, .225)
    ax.grid(axis="y", visible=False)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: num(v).replace("-", "−")))
    ax.set_xlabel("Изменение F1 и 95% доверительный интервал")
    ax.set_title("Что дают критерий, рассуждение и примеры", pad=28)
    ax.legend(handles=[Line2D([], [], marker="o", color="#1a5fb0", lw=2, label="интервал не включает ноль"),
                       Line2D([], [], marker="o", color="#9a9a9a", mfc="white", mew=2, lw=2, label="включает ноль")],
              loc="lower left", bbox_to_anchor=(0, 1), ncol=2, borderaxespad=.2)
    save(fig, a.out, "04_effects.png")

    # 5. Периоды: линия на конфигурацию, малые панели
    d = T["5б Разрезы (F1, P1 vs P1v2)"]
    d = d[d["разрез"] == "период"]
    fig, axs = plt.subplots(2, 3, figsize=(10, 5.6), sharex=True, sharey=True)
    for ax, m in zip(axs.flat, MODELS):
        for o in MODELS:
            ax.plot(range(3), d[o], color="#d5d5d5", lw=1, zorder=1)
        ax.plot(range(3), d[m], "-o", color=COLOR[m], lw=2, ms=8, mec="white", mew=1.5, zorder=3)
        for x, v in enumerate(d[m]):
            ax.text(x, v + .017, num(v), ha="center", fontsize=9)
        ax.set_title(nm(m), fontsize=10.5)
        ax.set_xticks(range(3), ["I\n1900–1913", "II\n1914–1922", "III\n1923–1930"])
        ax.yaxis.set_major_formatter(COMMA)
    axs[0, 0].set_ylim(.55, .95)
    axs[0, 0].set_xlim(-.35, 2.35)
    fig.supylabel("F1 (промпт P1, разметка реплик)", fontsize=10)
    fig.suptitle("Рассказы III периода труднее для всех моделей", x=.07, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    save(fig, a.out, "05_periods.png")

    # 6. Атрибуты и базовая линия
    at = T["10б Атрибуты, точность (P2)"]
    at = at[at["режим"] == "ivanova"].set_index("атрибут")
    base = T["10д Атрибуты, базовая линия"].set_index("атрибут")["точность «всегда её»"]
    order = ["Пол", "Главный герой", "Профессия", "Семейное положение", "Возраст", "Соц. происхождение"]
    fig, ax = plt.subplots(figsize=(8.2, 6))
    for i, k in enumerate(order):
        b = float(base[k])
        ax.plot([b, b], [i - .42, i + .42], color=INK, lw=2.5, zorder=2)
        for j, m in enumerate(MODELS):
            ax.plot(float(at.loc[k, m]), i + (j - 2.5) * .14, MARK[m], ms=7.5, color=COLOR[m], mec="white", mew=.8, zorder=3)
    ax.set_yticks(range(len(order)), [k.replace("Соц.", "Социальное") for k in order])
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(COMMA)
    ax.set_xlabel("Доля верных ответов (промпт P2, таблица персонажей)")
    ax.set_title("Характеристики персонажей: модели и базовая линия")
    ax.legend(handles=[Line2D([], [], marker=MARK[m], ls="", ms=8, color=COLOR[m], label=nm(m)) for m in MODELS]
              + [Line2D([], [], color=INK, lw=2.5, label="базовая линия (всегда самая частая категория)")],
              loc="upper left", bbox_to_anchor=(-.02, -.11), ncol=2)
    save(fig, a.out, "06_attributes.png")

    # 7. Две экспертные разметки по периодам
    st = T["1а Выборка по рассказам"]
    gold = E.load_gold_v1(a.gold)
    n = {p: [0, 0, 0] for p in (1, 2, 3)}
    for _, r in st.iterrows():
        g = gold[gold.Scode == r["Scode"]]
        gl = [(q["Персонаж"], E.name_set(q["Персонаж"], q["Полное имя"])) for _, q in g.iterrows()]
        sl = [(s, E.name_set(s)) for s in E.load_speakers(a.speakers, r["Scode"])]
        pr, fn, fp, dup = E.match(gl, sl)
        for k, v in enumerate((len(pr), len(fp) + len(dup), len(fn))):
            n[int(r["период"])][k] += v
    rows = [("Вся выборка", [sum(n[p][k] for p in n) for k in range(3)])] + \
           [(f"{'I' * p} период", n[p]) for p in (1, 2, 3)]
    fig, ax = plt.subplots(figsize=(8.2, 3.3))
    cols = ["#1a5fb0", "#f47230", "#f2a600"]
    labs = ["есть в обеих", "говорит, но нет в таблице", "есть в таблице, но не говорит"]
    for k in range(3):
        left = [sum(v[:k]) for _, v in rows]
        ax.barh(range(4), [v[k] for _, v in rows], left=left, color=cols[k], height=.6, label=labs[k], ec="white", lw=1.5)
        for i, (l, (_, v)) in enumerate(zip(left, rows)):
            ax.text(l + v[k] / 2, i, v[k], ha="center", va="center", fontsize=9, color="white" if k == 0 else INK)
    ax.set_yticks(range(4), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Персонажей")
    ax.set_title("Две экспертные разметки совпадают не полностью", pad=30)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncol=3, borderaxespad=.2, columnspacing=1.4)
    save(fig, a.out, "07_two_annotations.png")
    print("   общих / нет в таблице / не говорят:", rows[0][1])

    # 8. Лишние персонажи по типам
    d = T["6б Лишние (FP) по моделям"].set_index("категория")
    short = {"дубль": "дубль", "коллективный": "коллективный голос", "не говорит": "не говорит прямой речью",
             "прочее": "нет в разметке реплик", "рассказчик": "рассказчик", "только": "только упоминается"}
    d.index = [next(v for k, v in short.items() if i.startswith(k)) for i in d.index]
    d = d.loc[["нет в разметке реплик", "не говорит прямой речью", "дубль", "коллективный голос", "только упоминается", "рассказчик"]]
    fig, ax = plt.subplots(figsize=(10.4, 4))
    M = d[MODELS].to_numpy(float)
    ax.imshow(M, cmap=LinearSegmentedColormap.from_list("b", ["#f3f8fe", "#1a5fb0"]), aspect="auto", vmin=0, vmax=110)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, int(M[i, j]), ha="center", va="center", color="white" if M[i, j] > 60 else INK)
    ax.set_xticks(range(6), [nm(m).replace(" ", "\n", 1) for m in MODELS], color=INK, fontsize=9)
    ax.set_yticks(range(len(d)), d.index)
    ax.grid(False)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    ax.set_title("Лишние персонажи в ответах на промпт P1, по типам")
    save(fig, a.out, "08_extra_characters.png")

    # 9. Согласие моделей
    g = T["7 Согласие моделей (P1)"]
    M = np.full((6, 6), np.nan)
    for _, r in g.iterrows():
        i, j = sorted((MODELS.index(r["A"]), MODELS.index(r["B"])))
        M[j, i] = r["F1 между моделями"]
    fig, ax = plt.subplots(figsize=(8.6, 5))
    ax.imshow(M[1:, :5], cmap=LinearSegmentedColormap.from_list("b", ["#e4effc", "#1a5fb0"]), vmin=.65, vmax=.87, aspect="auto")
    for i in range(1, 6):
        for j in range(5):
            if not np.isnan(M[i, j]):
                ax.text(j, i - 1, num(M[i, j]), ha="center", va="center", color="white" if M[i, j] > .775 else INK)
    ax.set_xticks(range(5), [nm(m).replace(" ", "\n", 1) for m in MODELS[:5]], color=INK, fontsize=9)
    ax.set_yticks(range(5), [nm(m) for m in MODELS[1:]])
    ax.grid(False)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    ax.set_title("Согласие моделей между собой (F1, промпт P1)")
    save(fig, a.out, "09_model_agreement.png")

    # 10. Сколько персонажей находят модели
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    key = "найдено (сред. на рассказ)"
    for i, m in enumerate(MODELS):
        v = [v1.loc[(m, p)][key] for p in ("P0", "P2", "P1")]
        ax.plot([min(v), max(v)], [i, i], color="#d0d0d0", lw=2, zorder=1)
        for k, x in enumerate(v):
            ax.plot(x, i, "o", ms=10, color=BLUE[k], mec="white", mew=1, zorder=2 + k)
            low = k == 0 and abs(v[0] - v[1]) < .3
            ax.text(x, i + (.36 if low else -.24), num(x, 1), ha="center", fontsize=8.5)
    for x, t, ha, dx in ((len(gold) / 70, "таблица персонажей", "right", -.08), (st["говорящих P1v2"].sum() / 70, "разметка реплик", "left", .08)):
        ax.axvline(x, color=INK, lw=1.2, ls=(0, (4, 3)), zorder=0)
        ax.text(x + dx, 5.75, f"{t}: {num(x, 1)}", ha=ha, va="center", fontsize=8.5)
    ax.set_yticks(range(6), [nm(m) for m in MODELS])
    ax.set_ylim(6.05, -.6)
    ax.set_xlim(3, 10.5)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Персонажей на рассказ, в среднем")
    ax.set_title("Сколько персонажей выделяют модели", pad=30)
    ax.legend(handles=[Line2D([], [], marker="o", ls="", ms=9, color=c, label=l) for c, (_, l) in zip(BLUE, P)],
              loc="lower left", bbox_to_anchor=(0, 1), ncol=3, borderaxespad=.2, columnspacing=1.4)
    save(fig, a.out, "10_characters_per_story.png")


if __name__ == "__main__":
    main()
