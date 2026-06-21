

from __future__ import annotations

import base64
import json
import os
import re
from typing import Any

import cv2
import numpy as np

MAX_EDGE = 2200
LOW_CONF = 0.4

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

PROVIDERS: dict[str, dict[str, Any]] = {
    "gemini": {"model": "gemini-2.5-flash",
               "key_env": ["GEMINI_API_KEY", "GOOGLE_API_KEY"]},
}


class VLMError(RuntimeError):
    pass


_PROMPT = (
    "Ты — OCR для заполненного от руки бланка на русском языке "
    "(буровой журнал документации скважин, золотодобыча). "
    "Распознай и верни АБСОЛЮТНО ВСЁ содержимое листа: и печатный текст "
    "(заголовки, подписи к полям, примечания), и рукописные значения, и таблицы.\n\n"
    "Если на листе есть таблица бурового журнала, графы идут слева-направо так:\n"
    "Левый лист: 1 № проходок (проб); 2 глубина скважины, м; 3 глубина обсадки трубами, м; "
    "4 литологический разрез; 5 описание разреза; 6 отметка о таликах/мерзлоте/водоносности; "
    "7 категория породы; 8 объём извлечённой породы, см³.\n"
    "Правый лист: 9 объём породы теоретический, см³; 10 диаметр скважины по манометру; "
    "11 опробование визуально, мг; 12 опробование лаборатория, вес; "
    "13 вес металла от доп. промывки; 14 вес металла к подсчёту; "
    "15 процент каменистости; 16 процент ледянистости; "
    "17 среднее содержание по промывке; 18 содержание металла на куб. м.\n"
    "Верни СТОЛЬКО столбцов в rows, сколько граф на листе, строго в этом порядке; "
    "пустые ячейки оставляй пустыми \"\". Каждой проходке — отдельная строка.\n\n"
    "Правила:\n"
    "• Ничего не выдумывай. Если фрагмент не читается — оставь \"\" "
    "или для строки текста поставь \"ok\": false.\n"
    "• Числа переписывай точно, с запятыми (например 3,6).\n"
    "• Повтор «то же» (значок -ll-, —«—», кавычки) переписывай буквально как \"-ll-\".\n"
    "• Координаты сомнительных ячеек указывай в low_conf парами [строка, столбец] "
    "(нумерация с 0 внутри rows).\n\n"
    "Верни СТРОГО один JSON-объект без пояснений и без ```:\n"
    "{\n"
    '  "lines": [ {"text": "строка текста", "ok": true}, ... ],\n'
    '  "tables": [ {"title": "название", "rows": [["c1","c2"], ...], '
    '"low_conf": [[r,c], ...]} ]\n'
    "}"
)


def _resize(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    long = max(h, w)
    if long <= MAX_EDGE:
        return img
    k = MAX_EDGE / long
    return cv2.resize(img, (int(w * k), int(h * k)), interpolation=cv2.INTER_AREA)


def _png_b64(img: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", _resize(img), [cv2.IMWRITE_PNG_COMPRESSION, 6])
    if not ok:
        raise VLMError("Не удалось закодировать изображение в PNG.")
    return base64.b64encode(buf).decode("ascii")


def _call_gemini(b64: str, model: str, api_key: str, timeout: int) -> str:
    import requests
    url = GEMINI_URL.format(model=model)
    headers = {"Content-Type": "application/json", "x-goog-api-key": api_key}
    body = {
        "contents": [{"parts": [
            {"inline_data": {"mime_type": "image/png", "data": b64}},
            {"text": _PROMPT},
        ]}],
        "generationConfig": {"temperature": 0, "maxOutputTokens": 8192},
    }
    r = requests.post(url, headers=headers, data=json.dumps(body), timeout=timeout)
    if r.status_code != 200:
        raise VLMError(f"Gemini API HTTP {r.status_code}: {r.text[:400]}")
    data = r.json()
    cands = data.get("candidates") or []
    if not cands:
        raise VLMError(f"Gemini не вернул ответа: {str(data)[:300]}")
    parts = cands[0].get("content", {}).get("parts", []) or []
    return "".join(p.get("text", "") for p in parts)


def recognize(img: np.ndarray, *, provider: str | None = None,
              model: str | None = None, api_key: str | None = None,
              timeout: int = 120, **_ignored) -> dict[str, Any]:
    provider = (provider or os.getenv("VLM_PROVIDER") or "gemini").lower()
    cfg = PROVIDERS.get(provider)
    if cfg is None:
        raise VLMError(f"Неизвестный движок «{provider}». Доступен: gemini.")
    mdl = model or os.getenv("VLM_MODEL") or cfg["model"]
    key = api_key
    for env in cfg.get("key_env", []):
        key = key or os.getenv(env)
    if not key:
        raise VLMError(f"Не задан ключ API для Gemini "
                       f"(переменные: {', '.join(cfg.get('key_env', []))}).")

    raw = _call_gemini(_png_b64(img), mdl, key, timeout)
    h, w = img.shape[:2]
    return normalize_vlm(raw, width=w, height=h)


def _extract_json(text: str) -> dict[str, Any]:
    t = text.strip()
    t = re.sub(r"^```(?:json)?", "", t).strip()
    t = re.sub(r"```$", "", t).strip()
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", t, re.DOTALL)
        if m:
            return json.loads(m.group(0))
        raise


def normalize_vlm(raw_text: str, *, width: int = 0, height: int = 0) -> dict[str, Any]:
    try:
        data = _extract_json(raw_text)
    except Exception as e:
        raise VLMError(f"Не удалось разобрать JSON из ответа модели: {e}\n"
                       f"Ответ начинался с: {raw_text[:200]!r}") from e

    lines = []
    for item in data.get("lines", []) or []:
        if isinstance(item, dict):
            text = (item.get("text") or "").strip()
            ok = item.get("ok", True)
        else:
            text, ok = str(item).strip(), True
        if not text:
            continue
        lines.append({"text": text, "bbox": None,
                      "conf": None if ok else LOW_CONF})

    tables = []
    for tbl in data.get("tables", []) or []:
        if not isinstance(tbl, dict):
            continue
        rows = list(tbl.get("rows") or [])
        head = tbl.get("header") or tbl.get("columns")
        if head and (not rows or rows[0] != head):
            rows = [list(head)] + rows
        rows = [r if isinstance(r, list) else [r] for r in rows]
        n_rows = len(rows)
        n_cols = max((len(r) for r in rows), default=0)
        low = {tuple(p) for p in (tbl.get("low_conf") or []) if isinstance(p, (list, tuple)) and len(p) == 2}
        cells = []
        for r, row in enumerate(rows):
            for c, val in enumerate(row):
                cells.append({"r": r, "c": c, "rs": 1, "cs": 1,
                              "text": "" if val is None else str(val),
                              "bbox": None,
                              "conf": LOW_CONF if (r, c) in low else None})
        tables.append({"rows": n_rows, "cols": n_cols, "bbox": None,
                       "cells": cells, "title": tbl.get("title", "")})

    full_text = "\n".join(l["text"] for l in lines)
    return {"width": width, "height": height,
            "full_text": full_text, "lines": lines, "tables": tables}
