# -*- coding: utf-8 -*-
"""Записывает полные тексты промптов в prompts/*.md:  python src/export_prompts.py"""
import os

import characters_pipeline as C
import fewshot_examples as F
import prompts as P

NAMES = {"P0": ("P0.md", "P0: критерий не задан"), "P1": ("P1.md", "P1: говорящие персонажи"),
         "P2": ("P2.md", "P2: участники сюжета"), "P1fs": ("P1_with_examples.md", "P1 с двумя разобранными примерами")}

if __name__ == "__main__":
    os.makedirs("prompts", exist_ok=True)
    for pid, (fn, title) in NAMES.items():
        system, user = [m["content"] for m in P.build_messages(pid, P.PLACEHOLDER)]
        version = F.PUBLISHED_VERSION if pid == "P1fs" else C.prompt_version(pid)
        note = "Тексты двух рассказов-примеров не публикуются, на их месте стоят пометки.\n\n" if pid == "P1fs" else ""
        if pid == "P1fs":                       # тексты примеров не попадают в файл, даже если они есть локально
            for ex in F.EXAMPLES:
                if ex["text"]:
                    user = user.replace(ex["text"], f"[ТЕКСТ РАССКАЗА: {ex['title']}]")
        with open(os.path.join("prompts", fn), "w", encoding="utf-8") as f:
            f.write(f"# {title}\n\nВерсия (хеш шаблона): `{version}`\n\n{note}"
                    f"## Системное сообщение\n\n```text\n{system}\n```\n\n"
                    f"## Сообщение пользователя\n\n```text\n{user}\n```\n")
        print("->", fn)
