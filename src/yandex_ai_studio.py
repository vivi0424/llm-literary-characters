#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Yandex AI Studio (Yandex Cloud) — надстройка над characters_pipeline.py.

Модели (по стартовому гранту, 4000 ₽ на 60 дней):
  yc-yandexgpt-5.1        YandexGPT Pro 5.1  (gpt://<каталог>/yandexgpt-5.1)
  yc-deepseek-think       DeepSeek V4.1 Flash 1017, рассуждение включено (по умолчанию)
  yc-deepseek-nothink     то же, рассуждение выключено ("reasoning_effort": "none")

Реестр, кэш, промпты и экспорт общие с основным скриптом.

Ключи (переменные окружения, .env или секреты Colab):
  YC_API_KEY      API-ключ сервисного аккаунта (роль ai.languageModels.user)
  YC_FOLDER_ID    идентификатор каталога
  YC_MAX_RUB      потолок трат за все прогоны, ₽ (по умолчанию 3500 — запас от гранта)

Команды:
  python yandex_ai_studio.py probe [имя_файла]   1 рассказ × все режимы, промпт P1:
                                                  токены, ₽, включилось ли рассуждение
  python yandex_ai_studio.py scan --texts texts texts_all
  python yandex_ai_studio.py run --models yc-yandexgpt-5.1 --files data/stories70.txt --limit 10
  python yandex_ai_studio.py costs               сколько потрачено (по ценам ниже)
  python yandex_ai_studio.py export | status     как в основном скрипте (все модели)
"""
import csv
import os
import sys
import threading
import time

import characters_pipeline as C
import prompts as P

BASE_URL = C.get_secret("YC_BASE_URL") or "https://ai.api.cloud.yandex.net/v1"
FOLDER = C.get_secret("YC_FOLDER_ID") or "<каталог>"
MAX_RUB = float(C.get_secret("YC_MAX_RUB") or 3500)

# Цены AI Studio, ₽ за 1000 токенов, синхронный режим, с НДС (на 10.12.2026).
# Траты считаются по ним: API стоимость не возвращает. Сверяйте с биллингом.
PRICES = {
    "yandexgpt-5.1": (0.8, 0.8),
    "deepseek-v4.1-flash": (0.3, 0.5),
}

_common = {"provider": "yandex", "tpm": None, "tpd": None, "chars_per_tok": 3.8,
           "schema_strict": False, "max_tokens_param": "max_tokens"}
YC_MODELS = {
    "yc-yandexgpt-5.1": dict(_common, model_id=f"gpt://{FOLDER}/yandexgpt-5.1",
                             price_key="yandexgpt-5.1", context=32_768,
                             max_output=8000, min_output=2000, extra={}),
    # По карточке модели в AI Studio: рассуждение включено по умолчанию,
    # отключается через "reasoning_effort": "none". Других уровней нет.
    "yc-deepseek-think": dict(_common, model_id=f"gpt://{FOLDER}/deepseek-v4.1-flash",
                              price_key="deepseek-v4.1-flash", context=524_288,
                              max_output=48_000, min_output=16_000, extra={}),
    "yc-deepseek-nothink": dict(_common, model_id=f"gpt://{FOLDER}/deepseek-v4.1-flash",
                                price_key="deepseek-v4.1-flash", context=524_288,
                                max_output=8000, min_output=2000,
                                extra={"reasoning_effort": "none"}),
}
C.MODELS.update(YC_MODELS)
_WORK = "work"


def cost_rub(cfg, usage):
    pin, pout = PRICES[cfg["price_key"]]
    return ((usage.get("prompt_tokens") or 0) * pin
            + (usage.get("completion_tokens") or 0) * pout) / 1000


def visible_tokens(content, cfg):
    """Грубая оценка токенов видимого ответа — чтобы понять, было ли рассуждение,
    если API не сообщает reasoning_tokens отдельно."""
    return int(len(content or "") / cfg["chars_per_tok"])


class YandexProvider(C.OpenAICompatProvider):
    _lock = threading.Lock()

    def __init__(self, work):
        key = C.get_secret("YC_API_KEY")
        if not key:
            sys.exit("Нет YC_API_KEY")
        if FOLDER == "<каталог>":
            sys.exit("Нет YC_FOLDER_ID")
        super().__init__(BASE_URL, key, send_seed=True)
        self.allow_drop = False   # не выбрасывать reasoning_effort молча
        os.makedirs(work, exist_ok=True)
        self.costs_path = os.path.join(work, "yandex_costs.csv")

    def headers(self):
        return {"Authorization": f"Api-Key {self.api_key}",
                "OpenAI-Project": FOLDER,
                "Content-Type": "application/json"}

    def spent(self):
        if not os.path.exists(self.costs_path):
            return 0.0
        with open(self.costs_path, encoding="utf-8-sig") as f:
            return sum(float(r["cost_rub"] or 0) for r in csv.DictReader(f))

    def chat(self, cfg, messages, max_tokens, mode):
        spent = self.spent()
        if spent >= MAX_RUB:
            print(f"  ! потрачено ≈{spent:.2f} ₽ из лимита {MAX_RUB:g} ₽ — Яндекс остановлен")
            raise C.RateLimited(10 ** 7, "бюджет исчерпан")
        try:
            res = super().chat(cfg, messages, max_tokens, mode)
        except C.ProviderError as e:
            if str(e).startswith(("402", "403")):
                print(f"  ! Yandex: {str(e)[:200]} — проверьте грант/баланс и права ключа")
                raise C.RateLimited(10 ** 7, "доступ/баланс")
            raise
        u = res.get("usage") or {}
        rt = (u.get("completion_tokens_details") or {}).get("reasoning_tokens")
        vis = visible_tokens(res["content"], cfg)
        row = {"time": C.now_iso(), "model_id": cfg["model_id"].split("/")[-1],
               "reasoning_effort": cfg["extra"].get("reasoning_effort", "-"),
               "prompt_tokens": u.get("prompt_tokens"),
               "completion_tokens": u.get("completion_tokens"),
               "reasoning_tokens": rt, "visible_tokens_est": vis,
               "cost_rub": round(cost_rub(cfg, u), 4)}
        with self._lock:
            new = not os.path.exists(self.costs_path)
            with open(self.costs_path, "a", encoding="utf-8-sig", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(row))
                if new:
                    w.writeheader()
                w.writerow(row)
        # проверка режима рассуждения
        eff = cfg["extra"].get("reasoning_effort", "default" if "deepseek" in cfg["model_id"] else None)
        hidden = (u.get("completion_tokens") or 0) - vis
        thought = (rt or 0) > 0 or hidden > max(300, vis)
        if eff == "none" and thought:
            print(f"  ! reasoning_effort=none, но похоже, модель рассуждала "
                  f"(ответ ≈{vis} ток., списано {u.get('completion_tokens')})")
        if eff == "default" and not thought:
            print(f"  ! рассуждение должно быть включено, но его следов нет "
                  f"(ответ ≈{vis} ток., списано {u.get('completion_tokens')})")
        return res


_orig = C.make_provider


def make_provider(model, mock=False):
    if not mock and C.MODELS[model]["provider"] == "yandex":
        return YandexProvider(_WORK)
    return _orig(model, mock)


C.make_provider = make_provider


def cmd_probe(argv):
    paths = C.Paths(_WORK)
    reg = [r for r in C.read_registry(paths)
           if not r["duplicate_of"] and os.path.exists(r.get("path", ""))]
    if not reg:
        sys.exit("Сначала: python yandex_ai_studio.py scan --texts texts texts_all")
    name = argv[0] if argv else None
    rec = (next((r for r in reg if r["file_name"].startswith(name)), None) if name
           else sorted(reg, key=lambda r: int(r["n_chars"]))[len(reg) // 2])
    if not rec:
        sys.exit(f"Нет файла {name} в реестре")
    text = C.read_text(rec["path"])
    prov = YandexProvider(_WORK)
    print(f"Рассказ: {rec['file_name']} ({rec['n_words']} слов), промпт P1\n")
    print(f"{'режим':22s} {'вход':>6s} {'выход':>6s} {'рассужд.':>9s} {'ответ≈':>7s} "
          f"{'₽':>6s} {'перс.':>5s} {'сек':>4s}")
    for m, cfg in YC_MODELS.items():
        t0 = time.time()
        try:
            res = prov.chat(cfg, P.build_messages("P1", text), cfg["max_output"], None)
        except C.RateLimited as e:
            sys.exit(str(e))
        except C.ProviderError as e:
            print(f"{m:22s} ошибка: {str(e)[:150]}")
            continue
        u = res.get("usage") or {}
        rt = (u.get("completion_tokens_details") or {}).get("reasoning_tokens")
        chars, _, _ = C.parse_characters(res["content"], res.get("finish_reason") == "length")
        print(f"{m:22s} {u.get('prompt_tokens') or 0:6d} {u.get('completion_tokens') or 0:6d} "
              f"{str(rt if rt is not None else '—'):>9s} {visible_tokens(res['content'], cfg):7d} "
              f"{cost_rub(cfg, u):6.2f} {len(chars) if chars else 0:5d} {time.time() - t0:4.0f}")
    print(f"\nВсего по журналу: ≈{prov.spent():.2f} ₽ (сверьте с биллингом Yandex Cloud)")


def cmd_costs():
    p = os.path.join(_WORK, "yandex_costs.csv")
    if not os.path.exists(p):
        sys.exit("Трат пока нет.")
    by = {}
    with open(p, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            k = (r["model_id"], r["reasoning_effort"])
            d = by.setdefault(k, [0, 0.0, 0])
            d[0] += 1
            d[1] += float(r["cost_rub"] or 0)
            d[2] += int(r["completion_tokens"] or 0)
    tot = 0.0
    for (mid, eff), (n, rub, out) in sorted(by.items()):
        tot += rub
        print(f"{mid:22s} {eff:5s} запросов {n:4d}  ≈{rub:8.2f} ₽  ср. выход {out // max(n, 1):6d} ток.")
    print(f"Итого ≈{tot:.2f} ₽ из лимита {MAX_RUB:g} ₽")


if __name__ == "__main__":
    argv = sys.argv[1:]
    if "--work" in argv:
        _WORK = argv[argv.index("--work") + 1]
    cmd = next((a for a in argv if not a.startswith("-") and a != _WORK), None)
    if cmd == "probe":
        cmd_probe(argv[argv.index("probe") + 1:])
    elif cmd == "costs":
        cmd_costs()
    else:
        C.main()
