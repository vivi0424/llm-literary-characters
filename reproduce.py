# -*- coding: utf-8 -*-
"""
Пересчитывает все результаты по данным из папки data/ (без обращений к моделям).

  python reproduce.py            пересчитать в results_check/ и сверить с results/
  python reproduce.py --write    пересчитать прямо в results/ и figures/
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


def main():
    write = "--write" in sys.argv
    out = "results" if write else "results_check"
    figs = "figures" if write else os.path.join(out, "figures")
    os.makedirs(os.path.join(ROOT, out), exist_ok=True)
    p = lambda n: f"{out}/{n}"
    run("evaluate.py", "--files", FILES, "--out", p("evaluation.xlsx"))
    run("evaluate.py", "--files", FILES, "--refusals", "empty", "--out", p("evaluation_refusals_as_empty.xlsx"))
    run("attributes.py", "--files", FILES, "--out", p("attributes.xlsx"), "--dict-out", p("attribute_dictionary.xlsx"))
    run("article_stats.py", "--results", "data/model_answers.xlsx", "--eval", p("evaluation.xlsx"),
        "--eval-empty", p("evaluation_refusals_as_empty.xlsx"), "--attrs", p("attributes.xlsx"),
        "--files", FILES, "--out", p("tables.xlsx"))
    run("model_profiles.py", "--tables", p("tables.xlsx"), "--eval", p("evaluation.xlsx"), "--files", FILES,
        "--story", "S020", "--out", p("model_profiles.xlsx"))
    run("make_figures.py", "--tables", p("tables.xlsx"), "--out", figs)
    if write:
        return
    total = 0
    for n in ("evaluation.xlsx", "evaluation_refusals_as_empty.xlsx", "attributes.xlsx", "tables.xlsx", "model_profiles.xlsx"):
        bad = compare(os.path.join(ROOT, "results", n), os.path.join(ROOT, out, n))
        total += bad
        print(f"{n}: {'совпадает' if not bad else f'отличий: {bad}'}")
    sys.exit(1 if total else 0)


if __name__ == "__main__":
    main()
