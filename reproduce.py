# -*- coding: utf-8 -*-
"""
  python reproduce.py            перестроить рисунки по сводным таблицам из results/
  python reproduce.py --full     пересчитать всё с нуля и сверить с results/

Для --full нужны экспертные разметки в папке data/private/. В репозиторий они не входят,
формат описан в docs/data.md.
"""
import os
import subprocess
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
FILES = "data/stories70.txt"
ENV = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}


def run(script, *args):
    print(f"— {script} {' '.join(args)}", flush=True)
    subprocess.run([sys.executable, os.path.join("src", script), *args], cwd=ROOT, env=ENV,
                   check=True, stdout=subprocess.DEVNULL)


def compare(a, b):
    """Число отличающихся ячеек в двух книгах."""
    x, y = pd.read_excel(a, sheet_name=None), pd.read_excel(b, sheet_name=None)
    bad = len(set(x) ^ set(y))
    for k in set(x) & set(y):
        if k == "Содержание":
            continue
        p, q = x[k], y[k]
        if p.shape != q.shape:
            bad += 1
            continue
        bad += int((~((p == q) | (p.isna() & q.isna()))).to_numpy().sum())
    return bad


NEED = ["characters_table.xlsx", "speakers_raw.csv", "speaker_decisions.csv", "profession_dictionary.csv"]


def full():
    miss = [n for n in NEED if not os.path.exists(os.path.join(ROOT, "data", "private", n))]
    if miss:
        sys.exit("Для полного пересчёта нужны файлы в data/private/: " + ", ".join(miss) + "\nСм. docs/data.md")
    out, pub = "results_private", os.path.join("results_private", "public")
    os.makedirs(os.path.join(ROOT, pub), exist_ok=True)
    p = lambda n: f"{out}/{n}"
    run("evaluate.py", "--files", FILES, "--out", p("evaluation.xlsx"))
    run("evaluate.py", "--files", FILES, "--refusals", "empty", "--out", p("evaluation_refusals_as_empty.xlsx"))
    run("attributes.py", "--files", FILES, "--out", p("attributes.xlsx"), "--dict-out", p("attribute_dictionary.xlsx"))
    run("article_stats.py", "--results", "data/model_answers.xlsx", "--eval", p("evaluation.xlsx"),
        "--eval-empty", p("evaluation_refusals_as_empty.xlsx"), "--attrs", p("attributes.xlsx"),
        "--files", FILES, "--out", p("tables.xlsx"))
    run("model_profiles.py", "--tables", p("tables.xlsx"), "--eval", p("evaluation.xlsx"), "--files", FILES,
        "--story", "S020", "--out", p("model_profiles.xlsx"))
    run("publish.py", "--src", out, "--out", pub)
    total = 0
    for n in ("tables.xlsx", "model_profiles.xlsx"):
        ref = os.path.join(ROOT, "results", n)
        if not os.path.exists(ref):
            continue
        bad = compare(ref, os.path.join(ROOT, pub, n))
        total += bad
        print(f"{n}: {'совпадает' if not bad else f'отличий: {bad}'}")
    return total


def main():
    bad = full() if "--full" in sys.argv else 0
    run("make_figures.py", "--tables", "results/tables.xlsx", "--out", "figures")
    print("Рисунки: figures/")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
