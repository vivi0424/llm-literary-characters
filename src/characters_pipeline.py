#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Извлечение персонажей из рассказов с помощью LLM.

Команды:
  scan    реестр текстов: хеш содержимого, дубликаты (в т.ч. под другими
          именами файлов), длина, оценка токенов, помещается ли в лимит
          каждой модели
  run     прогон «модели × промпты × рассказы» с кэшем (повторно ничего
          не отправляется), с учётом минутных и суточных лимитов
  export  сборка результатов в CSV и XLSX (первая колонка — имя файла)
  status  сколько готово / ошибок / осталось по каждой модели и промпту

Примеры:
  python characters_pipeline.py scan --texts texts/
  python characters_pipeline.py run --files data/stories70.txt
  python characters_pipeline.py run --models gigachat-2-max --prompts P1 P2
  python characters_pipeline.py export
  python characters_pipeline.py status

Ключи берутся из переменных окружения (или из секретов Colab):
  GROQ_API_KEY
  GIGACHAT_AUTH_KEY      ключ авторизации (Basic) из личного кабинета
  GIGACHAT_SCOPE         по умолчанию GIGACHAT_API_PERS
  GIGACHAT_CA_BUNDLE     путь к сертификату НУЦ Минцифры (рекомендуется)
  GIGACHAT_VERIFY_SSL=0  отключить проверку сертификата (если нет файла)
"""
import argparse
import collections
import csv
import datetime as dt
import glob
import hashlib
import json
import os
import re
import sys
import threading
import time
import unicodedata
import uuid
import zlib

import prompts as P

# ============================================================================
# 1. КОНФИГУРАЦИЯ МОДЕЛЕЙ
# ============================================================================
# Общие параметры генерации — одинаковые для всех моделей (сопоставимость).
GEN = {
    "temperature": 0.1,   # GigaChat не принимает 0, поэтому 0.1 для всех
    "seed": 42,           # где провайдер поддерживает
}

# tpm            — лимит токенов в минуту (free-план): запрос (вход + резерв
#                  на ответ) обязан в него поместиться целиком
# tpd            — лимит токенов в сутки (для планирования, информативно)
# context        — контекстное окно
# max_output     — потолок max_tokens для ответа
# min_output     — меньше этого на ответ оставлять бессмысленно -> «не помещается»
#                  (табличный ответ ≈ 90 ток. на персонажа + рассуждение gpt-oss
#                  до ~1000; максимум в тестах — 1 945 ток. на 23 персонажа;
#                  обычно 600–1000)
# chars_per_tok  — консервативная оценка, пока нет калибровки по факту
# extra          — параметры, специфичные для модели (уровень рассуждения и т.п.)
MODELS = {
    # gpt-oss-20b в статье не используется
    "gpt-oss-20b": {
        "provider": "groq", "model_id": "openai/gpt-oss-20b",
        "tpm": 8000, "tpd": 200_000, "context": 131_072,
        "max_output": 8000, "min_output": 1600, "chars_per_tok": 3.3,
        "schema_strict": True,
        "extra": {"reasoning_effort": "low", "include_reasoning": False},
    },
    "gpt-oss-120b": {
        "provider": "groq", "model_id": "openai/gpt-oss-120b",
        "tpm": 8000, "tpd": 200_000, "context": 131_072,
        "max_output": 8000, "min_output": 1600, "chars_per_tok": 3.3,
        "schema_strict": True,
        "extra": {"reasoning_effort": "low", "include_reasoning": False},
    },
    "qwen3.8-27b": {
        # qwen/qwen3-32b снят с Groq 17.07.2026; это его замена (статус Preview)
        "provider": "groq", "model_id": "qwen/qwen3.8-27b",
        "tpm": 8000, "tpd": 200_000, "context": 131_072,
        "max_output": 8000, "min_output": 1600, "chars_per_tok": 3.0,
        "schema_strict": False,
        "extra": {"reasoning_effort": "none"},
    },
    "gigachat-2-max": {
        "provider": "gigachat", "model_id": "GigaChat-2-Max",
        "tpm": None, "tpd": None, "context": 128_000,
        "max_output": 8000, "min_output": 2500, "chars_per_tok": 3.8,
        "schema_strict": True,
        "extra": {},
    },

    # ---- на будущее (раскомментировать и проверить model_id у провайдера) ----
    # "qwen3.8-27b-think": {   # то же, с рассуждением — сравнение think / no-think
    #     "provider": "groq", "model_id": "qwen/qwen3.8-27b",
    #     "tpm": 8000, "tpd": 200_000, "context": 131_072,
    #     "max_output": 8000, "min_output": 4000, "chars_per_tok": 3.0,
    #     "schema_strict": False, "extra": {"reasoning_effort": "default"},
    # },
    # "deepseek-chat": {       # платный API, OpenAI-совместимый
    #     "provider": "openai_compat", "base_url": "https://api.deepseek.com/v1",
    #     "api_key_env": "DEEPSEEK_API_KEY", "model_id": "deepseek-chat",
    #     "max_tokens_param": "max_tokens",
    #     "tpm": None, "tpd": None, "context": 128_000,
    #     "max_output": 8000, "min_output": 2500, "chars_per_tok": 3.3,
    #     "schema_strict": False, "extra": {},
    # },
    # "deepseek-reasoner": {...  "model_id": "deepseek-reasoner" ...},
}
DEFAULT_MODELS = ["gpt-oss-120b", "qwen3.8-27b", "gigachat-2-max"]
DEFAULT_PROMPTS = ["P0", "P1", "P2"]

SAFETY = 0.93            # запас от лимита (оценка токенов неточна)
SHORT_WAIT_LIMIT = 180   # если провайдер просит ждать дольше — считаем,
                         # что исчерпан суточный лимит, и останавливаем модель

# Колонки как в листе «Персонажи» исходной инструкции (до нормализации) + служебные
GOLD_COLUMNS = ["Персонаж", "Полное имя", "Главный герой", "Кто он", "Профессия",
                "Семейное положение", "Характеристика автора", "Пол", "Возраст",
                "Соц. происхождение", "Прочее"]
AUX_COLUMNS = ["Уровень", "Речь", "Участие", "Варианты именования",
               "Цитата", "Цитата найдена", "Разбор строки"]

# ============================================================================
# 2. УТИЛИТЫ
# ============================================================================
def now_iso():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def short_hash(s: str, n=10) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:n]


def read_text(path: str) -> str:
    raw = open(path, "rb").read()
    for enc in ("utf-8-sig", "utf-8", "cp1251", "koi8-r"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def normalize_for_match(t: str) -> str:
    """Для хеша и сравнения: регистр, ё/е, пунктуация, пробелы не важны."""
    t = unicodedata.normalize("NFKC", t).lower().replace("ё", "е")
    t = re.sub(r"[^\w]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def shingle_sample(norm_text: str, k=5, keep_mod=8):
    """Выборка хешей k-словных шинглов (каждый ~8-й) для поиска почти-дубликатов."""
    w = norm_text.split()
    out = set()
    for i in range(max(0, len(w) - k + 1)):
        h = zlib.crc32(" ".join(w[i:i + k]).encode("utf-8"))
        if h % keep_mod == 0:
            out.add(h)
    return out


_DOTENV = None
_DOTENV_LOCK = threading.Lock()


def _dotenv():
    """Ключи из файла .env (рядом со скриптом или в текущей папке): удобно в VS Code."""
    global _DOTENV
    with _DOTENV_LOCK:
        if _DOTENV is None:
            found = {}
            here = os.path.dirname(os.path.abspath(__file__))
            for d in (os.getcwd(), here):
                p = os.path.join(d, ".env")
                if os.path.exists(p):
                    for line in open(p, encoding="utf-8-sig"):
                        line = line.strip()
                        if line and not line.startswith("#") and "=" in line:
                            k, v = line.split("=", 1)
                            found.setdefault(k.strip(), v.strip().strip('"').strip("'"))
            _DOTENV = found   # публикуем только заполненный словарь
    return _DOTENV


def get_secret(name):
    v = os.environ.get(name) or _dotenv().get(name)
    if v:
        return v
    try:  # Google Colab: «Секреты» на левой панели
        from google.colab import userdata  # type: ignore
        return userdata.get(name)
    except Exception:
        return None


def model_cfg_hash(key):
    cfg = MODELS[key]
    sig = json.dumps({"model_id": cfg["model_id"], "gen": GEN,
                      "extra": cfg.get("extra", {})}, sort_keys=True)
    return short_hash(sig, 6)


def prompt_version(pid):
    return short_hash(P.template_fingerprint(pid), 6)


class Paths:
    def __init__(self, work):
        self.work = work
        self.registry = os.path.join(work, "registry.csv")
        self.shingles = os.path.join(work, "registry_shingles.json")
        self.cache = os.path.join(work, "cache")
        self.log = os.path.join(work, "runs_log.csv")
        self.calib = os.path.join(work, "calibration.json")
        self.formats = os.path.join(work, "response_formats.json")
        self.results = os.path.join(work, "results")
        for d in (work, self.cache, self.results):
            os.makedirs(d, exist_ok=True)

    def cache_file(self, model, pid, text_hash, rep):
        d = os.path.join(self.cache, model,
                         f"{pid}-p{prompt_version(pid)}-m{model_cfg_hash(model)}")
        os.makedirs(d, exist_ok=True)
        return os.path.join(d, f"{text_hash}_r{rep}.json")


def load_json(path, default):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def save_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


# ============================================================================
# 3. ОЦЕНКА ТОКЕНОВ
# ============================================================================
_TIKTOKEN = None


def _tiktoken_enc():
    global _TIKTOKEN
    if _TIKTOKEN is None:
        try:
            import tiktoken  # type: ignore
            _TIKTOKEN = tiktoken.get_encoding("o200k_base")
        except Exception:
            _TIKTOKEN = False
    return _TIKTOKEN


def chars_per_token(model, calib):
    """Калибровка по фактическим usage.prompt_tokens, если накоплено ≥3 наблюдений."""
    obs = calib.get(model, [])
    if len(obs) >= 3:
        s = sorted(obs)
        return s[len(s) // 2]  # медиана; общий запас задаёт SAFETY
    return MODELS[model]["chars_per_tok"]


def estimate_tokens(model, text, calib):
    cfg = MODELS[model]
    enc = _tiktoken_enc()
    if enc and cfg["model_id"].startswith("openai/gpt-oss") and not calib.get(model):
        return len(enc.encode(text)) + 20
    return int(len(text) / chars_per_token(model, calib)) + 20


def prompt_chars(pid, story):
    return sum(len(m["content"]) for m in P.build_messages(pid, story))


# модерация: content_filter — Яндекс/OpenAI-совместимые, blacklist — GigaChat
REFUSAL_REASONS = ("content_filter", "blacklist")


def budget(model, pid, story, calib, text_hash=None):
    """-> (est_prompt_tokens, max_output_tokens или None, если не помещается)."""
    cfg = MODELS[model]
    full = "".join(m["content"] for m in P.build_messages(pid, story))
    est = estimate_tokens(model, full, calib)
    # точнее: если этот рассказ уже отправлялся этой модели с другим промптом,
    # берём реальный вход оттуда и добавляем разницу длины инструкций
    known = calib.get("_known", {}).get(f"{model}|{text_hash}", {}) if text_hash else {}
    if pid in known:
        est = known[pid]
    elif known:
        other, tok = next(iter(known.items()))
        diff = len(P.template_fingerprint(pid)) - len(P.template_fingerprint(other))
        est = tok + int(diff / chars_per_token(model, calib)) + 10
    ceiling = min(x for x in (cfg["tpm"], cfg["context"]) if x)
    room = int(ceiling * SAFETY) - est
    out = min(cfg["max_output"], room)
    return est, (out if out >= cfg["min_output"] else None)


# ============================================================================
# 4. РЕЕСТР ТЕКСТОВ (scan)
# ============================================================================
REG_FIELDS = ["file_name", "path", "text_hash", "n_chars", "n_words",
              "duplicate_of", "dup_similarity", "first_seen"]


def read_registry(paths):
    if not os.path.exists(paths.registry):
        return []
    with open(paths.registry, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_registry(paths, rows, extra_cols):
    cols = REG_FIELDS + extra_cols
    with open(paths.registry, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def cmd_scan(args, paths):
    files = []
    for d in args.texts:
        files += sorted(glob.glob(os.path.join(d, "**", "*.txt"), recursive=True))
    if not files:
        sys.exit(f"В {args.texts} нет .txt файлов")

    old = {r["file_name"]: r for r in read_registry(paths)}
    shingles = {h: set(v) for h, v in load_json(paths.shingles, {}).items()}
    calib = load_json(paths.calib, {})
    by_hash = {}  # text_hash -> канонический file_name (первый встреченный)
    for r in old.values():
        if not r.get("duplicate_of"):
            by_hash.setdefault(r["text_hash"], r["file_name"])

    rows, seen_names = [], set()
    for path in files:
        name = os.path.basename(path)
        if name in seen_names:
            print(f"  ! одинаковое имя файла в разных папках, пропускаю: {path}")
            continue
        seen_names.add(name)
        text = read_text(path)
        norm = normalize_for_match(text)
        h = short_hash(norm, 16)
        prev = old.get(name)
        if prev and prev["text_hash"] != h:
            print(f"  ! файл {name} изменился с прошлого сканирования "
                  f"(старые результаты останутся под старым хешем)")
        row = {"file_name": name, "path": path, "text_hash": h,
               "n_chars": len(text), "n_words": len(norm.split()),
               "duplicate_of": "", "dup_similarity": "",
               "first_seen": prev["first_seen"] if prev else now_iso()}

        # точный дубликат (тот же текст под другим именем)
        canon = by_hash.get(h)
        if canon and canon != name:
            row["duplicate_of"], row["dup_similarity"] = canon, "1.00"
        else:
            by_hash.setdefault(h, name)
            sh = shingle_sample(norm)
            best, best_sim = None, 0.0
            if sh:
                for oh, osh in shingles.items():
                    if oh == h or not osh:
                        continue
                    inter = len(sh & osh)
                    if not inter:
                        continue
                    # «вложенность»: ловит и разные редакции, и фрагменты
                    sim = inter / min(len(sh), len(osh))
                    if sim > best_sim:
                        best, best_sim = oh, sim
            if best and best_sim >= args.near_dup:
                other = by_hash.get(best)
                if other and other != name:
                    row["duplicate_of"] = other
                    row["dup_similarity"] = f"{best_sim:.2f}"
            shingles[h] = sh

        # бюджет токенов по моделям (по самому длинному промпту из набора)
        for m in MODELS:
            worst = None
            for pid in DEFAULT_PROMPTS:
                est, out = budget(m, pid, text, calib, h)
                worst = est if worst is None else max(worst, est)
                if out is None:
                    row[f"fits_{m}"] = "нет"
                    break
            else:
                row[f"fits_{m}"] = "да"
            row[f"tokens_{m}"] = worst
        rows.append(row)

    # строки из прошлых сканирований, файлов которых сейчас нет, сохраняем
    for name, r in old.items():
        if name not in seen_names:
            rows.append(r)

    extra = [c for m in MODELS for c in (f"tokens_{m}", f"fits_{m}")]
    write_registry(paths, rows, extra)
    save_json(paths.shingles, {h: sorted(v) for h, v in shingles.items()})

    cur = [r for r in rows if r["file_name"] in seen_names]
    dups = [r for r in cur if r["duplicate_of"]]
    print(f"Файлов: {len(cur)}; дубликатов: {len(dups)} -> {paths.registry}")
    for r in dups:
        print(f"  дубликат: {r['file_name']}  ≈ {r['duplicate_of']}  "
              f"(сходство {r['dup_similarity']})")
    uniq = [r for r in cur if not r["duplicate_of"]]
    print("Помещается в лимит (уникальные тексты):")
    for m in MODELS:
        n = sum(r.get(f"fits_{m}") == "да" for r in uniq)
        print(f"  {m:18s} {n:4d} из {len(uniq)}")
    n_all = sum(all(r.get(f"fits_{m}") == "да" for m in DEFAULT_MODELS) for r in uniq)
    print(f"  во все модели по умолчанию сразу: {n_all}")
    if not _tiktoken_enc():
        print("  (tiktoken не установлен — оценка по символам; после первых прогонов "
              "оценка калибруется по фактическому расходу токенов)")


# ============================================================================
# 5. ПРОВАЙДЕРЫ
# ============================================================================
class ProviderError(Exception):
    pass


class RateLimited(ProviderError):
    def __init__(self, wait, msg=""):
        super().__init__(msg)
        self.wait = wait


class TooLarge(ProviderError):
    pass


class FormatUnsupported(ProviderError):
    pass


class Transient(ProviderError):
    pass


def _parse_wait(resp, body_text):
    ra = resp.headers.get("retry-after")
    if ra:
        try:
            return float(ra)
        except ValueError:
            pass
    m = re.search(r"try again in ((?:\d+h)?(?:\d+m)?(?:[\d.]+s)?)", body_text)
    if m:
        s = m.group(1)
        sec = 0.0
        for val, unit in re.findall(r"([\d.]+)([hms])", s):
            sec += float(val) * {"h": 3600, "m": 60, "s": 1}[unit]
        return sec
    return 30.0


def _response_format(mode, strict):
    if mode == "json_object":
        return {"type": "json_object"}
    return None


_FORMAT_WORDS = ("response_format", "json_schema", "json_object", "schema")


class OpenAICompatProvider:
    """Groq и любые OpenAI-совместимые API (DeepSeek и др.)."""

    def __init__(self, base_url, api_key, send_seed=True):
        import requests
        self.requests = requests
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.send_seed = send_seed
        self.verify = True
        self.dropped = set()   # параметры, которые провайдер отверг

    def headers(self):
        return {"Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"}

    def build_payload(self, cfg, messages, max_tokens, mode):
        payload = {"model": cfg["model_id"], "messages": messages,
                   "temperature": GEN["temperature"],
                   cfg.get("max_tokens_param", "max_completion_tokens"): max_tokens}
        if self.send_seed and GEN.get("seed") is not None:
            payload["seed"] = GEN["seed"]
        payload.update(cfg.get("extra", {}))
        rf = _response_format(mode, cfg.get("schema_strict"))
        if rf:
            payload["response_format"] = rf
        for k in self.dropped:
            payload.pop(k, None)
        return payload

    def sent_params(self, cfg):
        p = {"temperature": GEN["temperature"]}
        if self.send_seed:
            p["seed"] = GEN.get("seed")
        p.update(cfg.get("extra", {}))
        return {k: v for k, v in p.items() if k not in self.dropped}

    def chat(self, cfg, messages, max_tokens, mode):
        payload = self.build_payload(cfg, messages, max_tokens, mode)
        url = self.base_url + "/chat/completions"
        try:
            r = self.requests.post(url, headers=self.headers(), json=payload,
                                   timeout=300, verify=self.verify)
        except self.requests.RequestException as e:
            raise Transient(str(e))
        body = r.text
        if r.status_code == 200:
            j = r.json()
            ch = j["choices"][0]
            return {"content": ch["message"].get("content") or "",
                    "finish_reason": ch.get("finish_reason"),
                    "usage": j.get("usage", {}),
                    "system_fingerprint": j.get("system_fingerprint")}
        if r.status_code == 429:
            raise RateLimited(_parse_wait(r, body), body[:500])
        if r.status_code == 413 or "Request too large" in body:
            raise TooLarge(body[:500])
        if r.status_code == 400 and "json_validate_failed" in body:
            # модель ответила, но не по схеме: забираем сгенерированное и
            # пробуем разобрать сами
            try:
                fg = r.json()["error"].get("failed_generation", "")
            except Exception:
                fg = ""
            return {"content": fg, "finish_reason": "json_validate_failed",
                    "usage": {}, "system_fingerprint": None}
        if r.status_code in (400, 422) and mode and any(w in body for w in _FORMAT_WORDS):
            raise FormatUnsupported(body[:500])
        if r.status_code >= 500 or r.status_code in (408, 409):
            raise Transient(f"{r.status_code}: {body[:300]}")
        if r.status_code in (400, 422) and getattr(self, "allow_drop", True):
            # параметр, который модель не принимает (reasoning_effort, seed…):
            # убираем его, громко сообщаем и повторяем
            for k in list(cfg.get("extra", {})) + ["seed"]:
                if k in payload and k not in self.dropped and k in body:
                    self.dropped.add(k)
                    print(f"  ! {cfg['model_id']}: провайдер отверг параметр {k!r} — "
                          f"он убран из запросов (это отражается в params записи)")
                    raise Transient("retry without " + k)
        raise ProviderError(f"{r.status_code}: {body[:500]}")


class GroqProvider(OpenAICompatProvider):
    def __init__(self):
        key = get_secret("GROQ_API_KEY")
        if not key:
            sys.exit("Нет GROQ_API_KEY")
        super().__init__("https://api.groq.com/openai/v1", key)


class GigaChatProvider(OpenAICompatProvider):
    OAUTH = "https://ngw.devices.sberbank.ru:9443/api/v2/oauth"

    def __init__(self):
        key = get_secret("GIGACHAT_AUTH_KEY")
        if not key:
            sys.exit("Нет GIGACHAT_AUTH_KEY")
        base = get_secret("GIGACHAT_BASE_URL") or "https://api.giga.chat/v1"
        super().__init__(base, None, send_seed=False)  # seed GigaChat не принимает
        self.auth_key = key
        self.scope = get_secret("GIGACHAT_SCOPE") or "GIGACHAT_API_PERS"
        ca = get_secret("GIGACHAT_CA_BUNDLE")
        if ca and not os.path.exists(ca):
            sys.exit(f"GIGACHAT_CA_BUNDLE указывает на несуществующий файл: {ca}. "
                     f"Скачайте сертификат НУЦ Минцифры или уберите эту строку из .env "
                     f"и поставьте GIGACHAT_VERIFY_SSL=0")
        if ca:
            self.verify = ca
        elif (get_secret("GIGACHAT_VERIFY_SSL") or "1") == "0":
            self.verify = False
            import urllib3
            urllib3.disable_warnings()
        else:
            self.verify = True
        self.token, self.expires = None, 0
        self.lock = threading.Lock()

    def _ensure_token(self):
        with self.lock:
            if self.token and time.time() < self.expires - 60:
                return
            try:
                r = self.requests.post(
                    self.OAUTH,
                    headers={"Authorization": f"Basic {self.auth_key}",
                             "RqUID": str(uuid.uuid4()),
                             "Content-Type": "application/x-www-form-urlencoded",
                             "Accept": "application/json"},
                    data={"scope": self.scope}, verify=self.verify, timeout=60)
            except (self.requests.RequestException, OSError) as e:
                raise ProviderError(f"GigaChat: не удалось получить токен: {e}")
            if r.status_code != 200:
                raise ProviderError(f"GigaChat OAuth {r.status_code}: {r.text[:300]}")
            j = r.json()
            self.token = j["access_token"]
            self.expires = j.get("expires_at", 0) / 1000 or time.time() + 1700

    def headers(self):
        self._ensure_token()
        return {"Authorization": f"Bearer {self.token}",
                "Content-Type": "application/json", "Accept": "application/json",
                "User-Agent": "characters-pipeline/1.0"}

    def build_payload(self, cfg, messages, max_tokens, mode):
        payload = {"model": cfg["model_id"], "messages": messages,
                   "temperature": GEN["temperature"], "max_tokens": max_tokens,
                   "stream": False}
        payload.update(cfg.get("extra", {}))
        rf = _response_format(mode, cfg.get("schema_strict"))
        if rf:
            payload["response_format"] = rf
        for k in self.dropped:
            payload.pop(k, None)
        return payload

    def chat(self, cfg, messages, max_tokens, mode):
        try:
            return super().chat(cfg, messages, max_tokens, mode)
        except RateLimited as e:
            # у GigaChat 429 = превышен лимит параллельных потоков (у физлиц 1)
            e.wait = min(e.wait, 20)
            raise

    def count_tokens(self, model_id, text):
        r = self.requests.post(self.base_url + "/tokens/count",
                               headers=self.headers(),
                               json={"model": model_id, "input": [text]},
                               verify=self.verify, timeout=60)
        r.raise_for_status()
        return r.json()[0]["tokens"]


class MockProvider:
    """Для проверки пайплайна без API: «персонажи» = частые слова с заглавной."""

    def chat(self, cfg, messages, max_tokens, mode):
        text = messages[-1]["content"].split("<<<", 1)[1]
        names = collections.Counter(re.findall(r"\b[А-ЯЁ][а-яё]{3,}\b", text))
        lines = [" | ".join(P.FIELD_ORDER)]
        for n, _ in names.most_common(4):
            m = re.search(r"[^.!?]*\b" + n + r"\b[^.!?]*", text)
            ev = m.group(0).strip()[:80] if m else n
            lines.append(" | ".join([n, "-", "-", "второстепенный", "нет", "участвует",
                                     "тест", "-", "-", "-", "м", "-", "-", "-", ev]))
        time.sleep(0.05)
        return {"content": "\n".join(lines), "finish_reason": "stop",
                "usage": {"prompt_tokens": int(len(messages[-1]["content"]) / 3.5),
                          "completion_tokens": 300}, "system_fingerprint": "mock"}


def make_provider(model, mock=False):
    if mock:
        return MockProvider()
    cfg = MODELS[model]
    if cfg["provider"] == "groq":
        return GroqProvider()
    if cfg["provider"] == "gigachat":
        return GigaChatProvider()
    if cfg["provider"] == "openai_compat":
        key = get_secret(cfg["api_key_env"])
        if not key:
            sys.exit(f"Нет {cfg['api_key_env']}")
        return OpenAICompatProvider(cfg["base_url"], key)
    raise ValueError(cfg["provider"])


# ============================================================================
# 6. РАЗБОР ОТВЕТА
# ============================================================================
def _balanced_objects(s, start):
    """Достаёт целые {...} верхнего уровня из массива, начиная с позиции start.
    Нужен для частичного спасения ответа, обрезанного по лимиту токенов."""
    out, depth, in_str, esc, obj_start = [], 0, False, False, None
    for i in range(start, len(s)):
        c = s[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
            continue
        if c == '"':
            in_str = True
        elif c == "{":
            if depth == 0:
                obj_start = i
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0 and obj_start is not None:
                try:
                    out.append(json.loads(s[obj_start:i + 1]))
                except json.JSONDecodeError:
                    pass
                obj_start = None
        elif c == "]" and depth == 0:
            break
    return out


def _parse_table(s):
    """Строки «a | b | …» -> (персонажи, битые строки).

    Если модель написала свой заголовок (другой порядок, пропущенные колонки),
    колонки сопоставляются по заголовку. Строка с неверным числом полей не
    выбрасывается: имя (первое поле) и цитата (последнее) сохраняются, чтобы
    персонаж учитывался в метриках включения; атрибуты такой строки помечаются
    как ненадёжные. Сама строка сохраняется для диагностики."""
    n = len(P.FIELD_ORDER)
    known = set(P.FIELD_ORDER)
    header = None
    chars, bad = [], []
    for raw in s.splitlines():
        line = raw.strip()
        if "|" not in line:
            continue
        if line.startswith("|"):
            line = line[1:]
        if line.endswith("|"):
            line = line[:-1]
        cells = [c.strip() for c in line.split("|")]
        if all(re.fullmatch(r":?-{2,}:?", c) for c in cells if c):
            continue                                   # разделитель markdown
        low = [c.lower() for c in cells]
        if sum(c in known for c in low) >= 5:          # заголовок модели
            header = low
            continue
        if low[0] in ("name", "имя", "персонаж", "персонажи") or "полное имя" in low:
            continue                                   # заголовок по-русски
        cols = header if header and len(header) == len(cells) else None
        if cols is None:
            if len(cells) == n + 1 and (cells[0].rstrip(".").isdigit() or cells[0] == ""):
                cells = cells[1:]
            elif len(cells) == n + 1 and cells[-1] == "":
                cells = cells[:-1]
            if len(cells) == n:
                cols = P.FIELD_ORDER
        if cols is not None:
            c = {k: v for k, v in zip(cols, cells) if k in known}
            parse_note = "полностью" if set(c) == known else "по заголовку модели"
        elif 7 <= len(cells) < n:
            # модели (GigaChat, gpt-oss-120b) пропускают поля в конце строки,
            # но сохраняют порядок и цитату последней: первые поля — по порядку,
            # последнее — цитата, пропущенные остаются пустыми
            bad.append(raw.strip()[:500])
            c = dict(zip(P.FIELD_ORDER[:len(cells) - 1], cells[:-1]))
            c["evidence"] = cells[-1]
            missing = [k for k in P.FIELD_ORDER if k not in c]
            parse_note = "без полей: " + ", ".join(missing)
        else:
            bad.append(raw.strip()[:500])
            if not cells or not cells[0] or cells[0] in ("-", "—"):
                continue
            c = {"name": cells[0], "evidence": cells[-1] if len(cells) > 1 else ""}
            parse_note = f"частично: {len(cells)} полей вместо {n}"
        c = {k: ("" if str(v) in ("-", "—", "–") else v) for k, v in c.items()}
        c["aliases"] = [a.strip() for a in str(c.get("aliases", "")).split(";") if a.strip()]
        c["_parse"] = parse_note
        chars.append(c)
    return chars, bad


def parse_characters(content, truncated=False):
    """-> (список персонажей или None, способ разбора, число битых строк)."""
    if not content:
        return None, "пустой ответ", []
    s = re.sub(r"<think>.*?</think>", "", content, flags=re.S).strip()
    s = re.sub(r"^```\w*\s*|\s*```$", "", s.strip())
    if "|" in s:
        if truncated:                      # последняя строка могла оборваться
            s = s.rsplit("\n", 1)[0] if "\n" in s else ""
        chars, bad = _parse_table(s)
        return chars, ("таблица" + (", обрезан" if truncated else "")), bad
    # запасной путь: модель всё-таки ответила JSON
    for cand in (s, s[s.find("{"): s.rfind("}") + 1] if "{" in s else ""):
        if not cand:
            continue
        try:
            j = json.loads(cand)
            if isinstance(j, dict) and isinstance(j.get("characters"), list):
                return j["characters"], "json", []
            if isinstance(j, list):
                return j, "json_list", []
        except json.JSONDecodeError:
            pass
    m = re.search(r'"characters"\s*:\s*\[', s)
    if m:
        objs = _balanced_objects(s, m.end())
        if objs:
            return objs, "json, обрезан", []
    return None, "не удалось разобрать", []


_LATIN_LOOKALIKES = str.maketrans("aeopcxyAEOPCXYKMHTB", "аеорсхуАЕОРСХУКМНТВ")
_SPEECH_FIX = {"прямой": "прямая", "прямую": "прямая", "крик": "прямая",
               "внутренняя": "мысли", "косвенный": "косвенная"}
_GENDER_FIX = {"мужской": "м", "муж": "м", "мужчина": "м", "женский": "ж",
               "жен": "ж", "женщина": "ж", "н": "неизвестно"}


def _str(v):
    if v is None:
        return ""
    if isinstance(v, list):
        return "; ".join(str(x) for x in v if x)
    return str(v).strip()


def normalize_quote(t: str) -> str:
    """Для сверки цитат: ещё и без ударений и прочих диакритик."""
    t = unicodedata.normalize("NFD", t)
    t = "".join(ch for ch in t if unicodedata.category(ch) != "Mn")
    return normalize_for_match(unicodedata.normalize("NFC", t))


def quote_status(quote, story_q, story_bigrams):
    q = normalize_quote(quote)
    if not q:
        return "нет цитаты"
    if q in story_q:
        return "да"
    w = q.split()
    bg = {(a, b) for a, b in zip(w, w[1:])}
    if bg and len(bg & story_bigrams) / len(bg) >= 0.6:
        return "близко"
    return "нет"


def to_rows(chars, story_text):
    story_q = normalize_quote(story_text)
    sw = story_q.split()
    story_bigrams = set(zip(sw, sw[1:]))
    rows = []
    for c in chars:
        if not isinstance(c, dict):
            continue
        g = {k: _str(c.get(k)) for k in P.FIELD_ORDER}
        for k in ("role_level", "speech", "participation", "gender"):
            g[k] = g[k].translate(_LATIN_LOOKALIKES).lower()
        g["gender"] = _GENDER_FIX.get(g["gender"].lower(), g["gender"])
        g["speech"] = _SPEECH_FIX.get(g["speech"], g["speech"])
        rows.append({
            "Персонаж": g["name"], "Полное имя": g["full_name"],
            "Главный герой": "да" if g["role_level"] == "главный" else "нет",
            "Кто он": g["who"], "Профессия": g["occupation"],
            "Семейное положение": g["marital_status"],
            "Характеристика автора": g["author_description"],
            "Пол": g["gender"], "Возраст": g["age"],
            "Соц. происхождение": g["social_origin"], "Прочее": g["other"],
            "Уровень": g["role_level"], "Речь": g["speech"],
            "Участие": g["participation"], "Варианты именования": g["aliases"],
            "Цитата": g["evidence"],
            "Цитата найдена": quote_status(g["evidence"], story_q, story_bigrams),
            "Разбор строки": c.get("_parse", "json"),
        })
    return rows


# ============================================================================
# 7. ПРОГОН (run)
# ============================================================================
LOG_FIELDS = ["time", "file_name", "text_hash", "model", "prompt", "prompt_version",
              "rep", "status", "n_characters", "prompt_tokens", "completion_tokens",
              "reasoning_tokens",
              "est_prompt_tokens", "max_tokens", "finish_reason", "bad_rows",
              "response_format", "latency_s", "error"]
_log_lock = threading.Lock()


def append_log(paths, row):
    with _log_lock:
        if os.path.exists(paths.log):
            with open(paths.log, encoding="utf-8-sig") as f:
                header = f.readline().strip().split(",")
            if header != LOG_FIELDS:
                # набор колонок поменялся — старый журнал откладываем, чтобы не съехали
                os.replace(paths.log, paths.log.replace(".csv", f"_до_{int(time.time())}.csv"))
        new = not os.path.exists(paths.log)
        with open(paths.log, "a", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=LOG_FIELDS, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow(row)


class TokenWindow:
    """Скользящее окно 60 с: не отправлять запрос, если превысим TPM."""

    def __init__(self, tpm):
        self.tpm, self.events = tpm, collections.deque()

    def wait_for(self, tokens):
        if not self.tpm:
            return
        while True:
            t = time.time()
            while self.events and t - self.events[0][0] > 60:
                self.events.popleft()
            used = sum(n for _, n in self.events)
            if used + tokens <= self.tpm or not self.events:
                return
            time.sleep(max(1.0, 61 - (t - self.events[0][0])))

    def add(self, tokens):
        self.events.append((time.time(), tokens))


def select_files(args, paths):
    reg = [r for r in read_registry(paths) if os.path.exists(r.get("path", ""))]
    if not reg:
        sys.exit("Реестр пуст — сначала: python characters_pipeline.py scan --texts <папка>")
    by_name = {r["file_name"]: r for r in reg}
    if args.files:
        names = []
        with open(args.files, encoding="utf-8-sig") as f:
            first = f.readline()
            rest = f.read().splitlines()
        lines = [first.rstrip("\n")] + rest
        if lines and lines[0].strip().lower() == "file_name":
            lines = lines[1:]
        for ln in lines:
            n = ln.split(",")[0].strip()
            if n:
                names.append(n)
        # можно указывать имя целиком или только начало (id): S014 -> S014_bentowin_...txt
        chosen, missing = [], []
        for n in names:
            if n in by_name:
                chosen.append(by_name[n])
                continue
            hits = [k for k in by_name
                    if k.startswith(n + "_") or os.path.splitext(k)[0] == n]
            if len(hits) == 1:
                chosen.append(by_name[hits[0]])
            elif len(hits) > 1:
                print(f"! {n}: подходит несколько файлов ({', '.join(hits[:3])}) — уточните имя")
            else:
                missing.append(n)
        if missing:
            print(f"! нет в реестре ({len(missing)}): {', '.join(missing[:10])}")
    else:
        chosen = reg
    out = []
    for r in chosen:
        if r["duplicate_of"] and not args.include_duplicates:
            continue
        out.append(r)
    return out


def run_one(paths, provider, model, pid, rec, rep, calib, formats, window, dry):
    cfg = MODELS[model]
    cache = paths.cache_file(model, pid, rec["text_hash"], rep)
    if os.path.exists(cache):
        old = load_json(cache, {})
        # «не помещается» по нашей оценке перепроверяется при каждом запуске
        # (оценка уточняется калибровкой); отказ самого провайдера — окончательный
        if old.get("status") in ("ok", "частично", "не помещается (провайдер)", "отказ (фильтр)"):
            return "cached"
    text = read_text(rec["path"])
    messages = P.build_messages(pid, text)
    est, max_out = budget(model, pid, text, calib, rec["text_hash"])
    base = {"time": now_iso(), "file_name": rec["file_name"],
            "text_hash": rec["text_hash"], "model": model, "prompt": pid,
            "prompt_version": prompt_version(pid), "rep": rep,
            "est_prompt_tokens": est, "max_tokens": max_out}
    if max_out is None:
        record = dict(base, status="не помещается", n_characters=0,
                      error=f"оценка входа {est} ток. при лимите {cfg['tpm'] or cfg['context']}")
        save_json(cache, record)
        append_log(paths, record)
        return "не помещается"
    if dry:
        print(f"  [dry] {model} {pid} {rec['file_name']}: ~{est} вход, {max_out} на ответ")
        return "dry"

    modes = [None]   # ответ — таблица в тексте, response_format не нужен
    attempt, mode_i = 0, 0
    while True:
        mode = modes[mode_i]
        window.wait_for(est + max_out)
        t0 = time.time()
        try:
            res = provider.chat(cfg, messages, max_out, mode)
        except FormatUnsupported as e:
            mode_i += 1
            if mode_i >= len(modes):
                raise ProviderError(str(e))
            print(f"  [{model}] формат {mode} не поддерживается -> {modes[mode_i] or 'text'}")
            continue
        except RateLimited as e:
            if e.wait > SHORT_WAIT_LIMIT:
                raise  # суточный лимит — модель останавливается
            print(f"  [{model}] 429, жду {e.wait:.0f} с")
            time.sleep(e.wait + 1)
            continue
        except TooLarge as e:
            record = dict(base, status="не помещается (провайдер)", n_characters=0,
                          error=str(e)[:300])
            m = re.search(r"Requested (\d+)", str(e))
            if m:
                record["error"] = f"провайдер: запрошено {m.group(1)} ток."
            save_json(cache, record)
            append_log(paths, record)
            return record["status"]
        except Transient as e:
            if str(e).startswith("retry without"):
                continue
            attempt += 1
            if attempt > 4:
                raise ProviderError(f"сеть/сервер: {e}")
            time.sleep(5 * 2 ** attempt)
            continue
        break

    formats[model] = mode
    usage = res.get("usage") or {}
    window.add(usage.get("total_tokens") or est + max_out)
    if usage.get("prompt_tokens"):
        calib.setdefault("_known", {}).setdefault(
            f"{model}|{rec['text_hash']}", {})[pid] = usage["prompt_tokens"]
        calib.setdefault(model, []).append(
            prompt_chars(pid, text) / usage["prompt_tokens"])
        calib[model] = calib[model][-50:]
    truncated = res.get("finish_reason") == "length"
    chars, how, bad = parse_characters(res["content"], truncated)
    status = "ok"
    if res.get("finish_reason") in REFUSAL_REASONS:
        status = "отказ (фильтр)"          # модерация провайдера: результат, не сбой
        chars = []
    elif chars is None:
        status = "ошибка разбора"
    elif "обрезан" in how:
        status = "частично"
    rows = to_rows(chars or [], text)
    record = dict(base, status=status, n_characters=len(rows), bad_rows=len(bad),
                  bad_lines=bad,
                  prompt_tokens=usage.get("prompt_tokens"),
                  completion_tokens=usage.get("completion_tokens"),
                  reasoning_tokens=(usage.get("completion_tokens_details") or {})
                  .get("reasoning_tokens"),
                  finish_reason=res.get("finish_reason"),
                  response_format=mode or "text", latency_s=round(time.time() - t0, 1),
                  parse=how, model_id=cfg["model_id"], params=(provider.sent_params(cfg) if hasattr(provider, "sent_params")
                          else dict(GEN, **cfg.get("extra", {}))),
                  system_fingerprint=res.get("system_fingerprint"),
                  raw_content=res["content"], characters=rows)
    save_json(cache, record)
    append_log(paths, record)
    return status


def model_worker(paths, model, tasks, args, calib, formats, summary):
    try:
        provider = make_provider(model, args.mock or args.dry_run)
    except SystemExit as e:
        print(f"[{model}] пропуск: {e}")
        summary[model] = {"пропущена": len(tasks)}
        return
    window = TokenWindow(MODELS[model]["tpm"] if not args.mock else None)
    cnt = collections.Counter()
    for i, (rec, pid, rep) in enumerate(tasks, 1):
        try:
            st = run_one(paths, provider, model, pid, rec, rep, calib, formats,
                         window, args.dry_run)
        except RateLimited as e:
            hrs = e.wait / 3600
            print(f"[{model}] исчерпан лимит провайдера (ждать ~{hrs:.1f} ч). "
                  f"Модель остановлена, остальные продолжают. Перезапустите позже — "
                  f"готовое возьмётся из кэша.")
            cnt["остановлено по лимиту"] += len(tasks) - i + 1
            break
        except (OSError, ValueError, KeyError) as e:
            print(f"[{model}] остановлена из-за ошибки: {e}")
            cnt["остановлено (ошибка)"] += len(tasks) - i + 1
            break
        except ProviderError as e:
            st = "ошибка"
            append_log(paths, {"time": now_iso(), "file_name": rec["file_name"],
                               "text_hash": rec["text_hash"], "model": model,
                               "prompt": pid, "prompt_version": prompt_version(pid),
                               "rep": rep, "status": "ошибка", "error": str(e)[:300]})
            print(f"[{model}] {pid} {rec['file_name']}: ошибка: {str(e)[:200]}")
        cnt[st] += 1
        if st not in ("cached", "dry"):
            print(f"[{model}] {i}/{len(tasks)} {pid} {rec['file_name']}: {st}")
    summary[model] = dict(cnt)


def cmd_run(args, paths):
    models = args.models
    for m in models:
        if m not in MODELS:
            sys.exit(f"Неизвестная модель {m}. Доступны: {', '.join(MODELS)}")
    files = select_files(args, paths)
    if args.fit != "any":
        need = models if args.fit == "all" else []
        before = len(files)
        calib0 = load_json(paths.calib, {})

        def fits(r, m):
            v = r.get(f"fits_{m}")
            if v in ("да", "нет"):
                return v == "да"
            # реестр сканировали без этой модели — проверяем лимит на месте
            text = read_text(r["path"])
            return all(budget(m, pid, text, calib0, r["text_hash"])[1] is not None
                       for pid in args.prompts)

        files = [r for r in files if all(fits(r, m) for m in need)]
        if before != len(files):
            print(f"Отобрано {len(files)} из {before}: только тексты, которые помещаются "
                  f"во ВСЕ выбранные модели (--fit any, чтобы каждая модель брала своё)")
    if args.limit:
        files = files[: args.limit]
    if not files:
        sys.exit("Нечего обрабатывать.")
    calib = load_json(paths.calib, {})
    formats = load_json(paths.formats, {})
    # порядок: рассказ за рассказом, внутри — все промпты (если лимит кончится,
    # у готовых рассказов будет полный набор P0/P1/P2)
    tasks = [(r, pid, rep) for r in files for pid in args.prompts
             for rep in range(1, args.repeats + 1)]
    print(f"Задач на модель: {len(tasks)} ({len(files)} рассказов × "
          f"{len(args.prompts)} промпта × {args.repeats} повтор.)")
    summary, threads = {}, []
    for m in models:
        t = threading.Thread(target=model_worker,
                             args=(paths, m, tasks, args, calib, formats, summary))
        t.start()
        threads.append(t)
    try:
        for t in threads:
            t.join()
    finally:
        save_json(paths.calib, calib)
        save_json(paths.formats, formats)
    print("\nИтог:")
    for m in models:
        print(f"  {m:18s} {summary.get(m)}")


# ============================================================================
# 8. ЭКСПОРТ И СТАТУС
# ============================================================================
def iter_records(paths, current_only=True):
    for path in glob.glob(os.path.join(paths.cache, "*", "*", "*.json")):
        rec = load_json(path, None)
        if not rec:
            continue
        if current_only:
            m, pid = rec.get("model"), rec.get("prompt")
            if pid not in P.INCLUSION:
                continue
            if rec.get("prompt_version") != prompt_version(pid):
                continue
            # модели из надстроек (Яндекс) берём, даже если экспорт запущен
            # из основного скрипта; для известных моделей проверяем версию параметров
            if m in MODELS and f"-m{model_cfg_hash(m)}" not in os.path.basename(os.path.dirname(path)):
                continue
        yield rec


def cmd_export(args, paths):
    import pandas as pd
    reg = {r["file_name"]: r for r in read_registry(paths)}
    hash2name = {}
    for r in reg.values():
        if not r["duplicate_of"]:
            hash2name.setdefault(r["text_hash"], r["file_name"])
    long_rows, status_rows, bad_rows_all = [], [], []
    for rec in iter_records(paths, current_only=not args.all_versions):
        fname = hash2name.get(rec["text_hash"], rec["file_name"])
        meta = {"file_name": fname, "model": rec["model"], "prompt": rec["prompt"],
                "rep": rec["rep"], "prompt_version": rec["prompt_version"]}
        status_rows.append(dict(meta, status=rec.get("status"),
                                n_characters=rec.get("n_characters"),
                                prompt_tokens=rec.get("prompt_tokens"),
                                completion_tokens=rec.get("completion_tokens"),
                                reasoning_tokens=rec.get("reasoning_tokens"),
                                max_tokens=rec.get("max_tokens"),
                                bad_rows=rec.get("bad_rows"),
                                finish_reason=rec.get("finish_reason"),
                                response_format=rec.get("response_format"),
                                error=rec.get("error", ""),
                                answer_start=("" if rec.get("status") in ("ok", "частично")
                                              else str(rec.get("raw_content") or "")[:300])))
        for ch in rec.get("characters", []):
            long_rows.append(dict(meta, **ch))
        for line in rec.get("bad_lines", []) or []:
            bad_rows_all.append([fname, rec["model"], rec["prompt"], line])
    if not status_rows:
        sys.exit("В кэше нет результатов.")
    cols = ["file_name", "model", "prompt", "rep", "prompt_version"] + GOLD_COLUMNS + AUX_COLUMNS
    df = pd.DataFrame(long_rows, columns=cols).sort_values(
        ["prompt", "file_name", "model", "rep"], kind="stable")
    st = pd.DataFrame(status_rows).sort_values(["file_name", "model", "prompt", "rep"])
    st_ok = st[(st["rep"] == 1) & st["status"].isin(["ok", "частично"])]
    counts = st_ok.pivot_table(index="file_name", columns=["prompt", "model"],
                                             values="n_characters", aggfunc="first")
    counts.columns = [f"{p} | {m}" for p, m in counts.columns]
    counts = counts.reset_index()

    df.to_csv(os.path.join(paths.results, "characters_long.csv"), index=False,
              encoding="utf-8-sig")
    st.to_csv(os.path.join(paths.results, "run_status.csv"), index=False,
              encoding="utf-8-sig")
    xlsx = os.path.join(paths.results, "characters.xlsx")
    with pd.ExcelWriter(xlsx, engine="openpyxl") as xw:
        for pid in sorted(df["prompt"].unique()):
            df[df["prompt"] == pid].to_excel(xw, sheet_name=pid, index=False)
        counts.to_excel(xw, sheet_name="Количество", index=False)
        st.to_excel(xw, sheet_name="Статусы", index=False)
        bl = pd.DataFrame(bad_rows_all, columns=["file_name", "model", "prompt", "строка ответа"])
        bl.to_excel(xw, sheet_name="Нестандартные строки", index=False)
        pd.DataFrame(list(reg.values())).to_excel(xw, sheet_name="Реестр", index=False)
        pd.DataFrame([{"prompt": pid, "version": prompt_version(pid),
                       "text": P.template_fingerprint(pid)} for pid in P.INCLUSION]
                     ).to_excel(xw, sheet_name="Промпты", index=False)
    print(f"Персонажей: {len(df)}; запусков: {len(st)}")
    print(f"-> {xlsx}\n-> {os.path.join(paths.results, 'characters_long.csv')}")


def cmd_reparse(args, paths):
    """Заново разобрать сохранённые ответы текущим разбором (без запросов к API)."""
    reg = {r["text_hash"]: r for r in read_registry(paths) if os.path.exists(r.get("path", ""))}
    n = changed = 0
    for path in glob.glob(os.path.join(paths.cache, "*", "*", "*.json")):
        rec = load_json(path, None)
        if not rec or "raw_content" not in rec:
            continue
        r = reg.get(rec.get("text_hash"))
        if not r:
            continue
        text = read_text(r["path"])
        truncated = rec.get("finish_reason") == "length"
        chars, how, bad = parse_characters(rec["raw_content"], truncated)
        rows = to_rows(chars or [], text)
        before = (rec.get("n_characters"), rec.get("bad_rows"))
        refused = rec.get("finish_reason") in REFUSAL_REASONS
        rec.update(characters=[] if refused else rows, n_characters=0 if refused else len(rows),
                   bad_rows=len(bad), bad_lines=bad, parse=how,
                   status=("отказ (фильтр)" if refused else
                           "ошибка разбора" if chars is None else
                           "частично" if "обрезан" in how else "ok"))
        save_json(path, rec)
        n += 1
        changed += before != (rec["n_characters"], rec["bad_rows"])
    print(f"Разобрано заново: {n}, изменилось: {changed}. Теперь: export")


def cmd_status(args, paths):
    reg = [r for r in read_registry(paths) if not r["duplicate_of"]]
    recs = list(iter_records(paths))
    c = collections.Counter((r["model"], r["prompt"], r.get("status")) for r in recs)
    used = collections.Counter()
    today = dt.datetime.now(dt.timezone.utc).date().isoformat()
    if os.path.exists(paths.log):
        with open(paths.log, encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                if row["time"].startswith(today) and row.get("prompt_tokens"):
                    used[row["model"]] += int(row["prompt_tokens"] or 0) + \
                        int(row["completion_tokens"] or 0)
    print(f"Уникальных текстов в реестре: {len(reg)}")
    for m in MODELS:
        line = []
        for pid in P.INCLUSION:
            parts = {s: n for (mm, pp, s), n in c.items() if mm == m and pp == pid}
            if parts:
                line.append(f"{pid}: " + ", ".join(f"{k} {v}" for k, v in parts.items()))
        tpd = MODELS[m]["tpd"]
        q = f"  | сегодня (UTC) ~{used[m]:,} ток." + (f" из {tpd:,}" if tpd else "")
        if line or used[m]:
            print(f"{m}:{q}\n   " + "\n   ".join(line))


# ============================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default="work", help="папка для реестра, кэша, результатов")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("scan")
    s.add_argument("--texts", nargs="+", required=True, help="папки с .txt")
    s.add_argument("--near-dup", type=float, default=0.6,
                   help="порог сходства для почти-дубликатов (0–1)")

    r = sub.add_parser("run")
    r.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    r.add_argument("--prompts", nargs="+", default=DEFAULT_PROMPTS,
                   choices=list(P.INCLUSION))
    r.add_argument("--files", help="список файлов (txt по строке или csv с file_name)")
    r.add_argument("--fit", choices=["all", "any"], default="all",
                   help="all: только тексты, помещающиеся во все выбранные модели")
    r.add_argument("--repeats", type=int, default=1, help="повторы для оценки стабильности")
    r.add_argument("--limit", type=int)
    r.add_argument("--include-duplicates", action="store_true")
    r.add_argument("--dry-run", action="store_true", help="только посчитать бюджет")
    r.add_argument("--mock", action="store_true", help="без API (проверка пайплайна)")

    e = sub.add_parser("export")
    e.add_argument("--all-versions", action="store_true",
                   help="включить результаты старых версий промптов/параметров")
    sub.add_parser("status")
    sub.add_parser("reparse", help="заново разобрать сохранённые ответы (без API)")

    args = ap.parse_args()
    paths = Paths(args.work)
    {"scan": cmd_scan, "run": cmd_run, "export": cmd_export,
     "status": cmd_status, "reparse": cmd_reparse}[args.cmd](args, paths)


if __name__ == "__main__":
    main()
