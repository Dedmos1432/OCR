

from __future__ import annotations

import base64
import json
import os
from typing import Any

import cv2
import numpy as np

OCR_URL = "https://ocr.api.cloud.yandex.net/ocr/v1/recognizeText"

MAX_PIXELS = 18_000_000
MAX_BYTES = 9_500_000


class YandexOCRError(RuntimeError):
    pass


def _auth_headers(api_key: str | None, iam_token: str | None,
                  folder_id: str | None) -> dict[str, str]:
    api_key = api_key or os.getenv("YANDEX_API_KEY") or os.getenv("YC_API_KEY")
    iam_token = iam_token or os.getenv("YANDEX_IAM_TOKEN")
    folder_id = folder_id or os.getenv("YANDEX_FOLDER_ID") or os.getenv("YC_FOLDER_ID")

    if api_key:
        auth = f"Api-Key {api_key}"
    elif iam_token:
        auth = f"Bearer {iam_token}"
    else:
        raise YandexOCRError(
            "Нет ключа для Yandex Vision OCR. Задайте YANDEX_API_KEY "
            "(или YANDEX_IAM_TOKEN) и YANDEX_FOLDER_ID — см. .env.example."
        )
    headers = {
        "Authorization": auth,
        "Content-Type": "application/json",
        "x-data-logging-enabled": "false",
    }
    if folder_id:
        headers["x-folder-id"] = folder_id
    return headers


def _encode_png(img: np.ndarray) -> str:
    h, w = img.shape[:2]
    if h * w > MAX_PIXELS:
        k = (MAX_PIXELS / (h * w)) ** 0.5
        img = cv2.resize(img, (int(w * k), int(h * k)), interpolation=cv2.INTER_AREA)

    def enc(im, params):
        ok, buf = cv2.imencode(".png", im, params)
        if not ok:
            raise YandexOCRError("Не удалось закодировать изображение в PNG.")
        return buf

    buf = enc(img, [cv2.IMWRITE_PNG_COMPRESSION, 6])
    if buf.nbytes > MAX_BYTES:
        for q in (95, 90, 85, 75):
            ok, jb = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
            if ok and jb.nbytes <= MAX_BYTES:
                return base64.b64encode(jb).decode("ascii")
        buf = jb
    return base64.b64encode(buf).decode("ascii")


def recognize(img: np.ndarray, *, model: str = "handwritten",
              languages: list[str] | None = None,
              api_key: str | None = None, iam_token: str | None = None,
              folder_id: str | None = None, timeout: int = 60) -> dict[str, Any]:
    import requests

    headers = _auth_headers(api_key, iam_token, folder_id)
    body = {
        "mimeType": "image/png",
        "languageCodes": languages or ["ru", "en"],
        "model": model,
        "content": _encode_png(img),
    }
    try:
        resp = requests.post(OCR_URL, headers=headers,
                             data=json.dumps(body), timeout=timeout)
    except Exception as e:  # сетевые ошибки
        raise YandexOCRError(f"Сетевая ошибка при запросе к Yandex OCR: {e}") from e

    if resp.status_code != 200:
        raise YandexOCRError(
            f"Yandex OCR вернул HTTP {resp.status_code}: {resp.text[:500]}"
        )
    data = resp.json()
    ann = data.get("result", data).get("textAnnotation")
    if ann is None:
        raise YandexOCRError(f"В ответе нет textAnnotation: {str(data)[:500]}")
    return normalize_annotation(ann)


def _bbox(node: dict[str, Any]) -> list[int] | None:
    bb = (node or {}).get("boundingBox") or {}
    verts = bb.get("vertices") or []
    xs, ys = [], []
    for v in verts:
        try:
            xs.append(int(float(v.get("x", 0))))
            ys.append(int(float(v.get("y", 0))))
        except (TypeError, ValueError):
            pass
    if not xs or not ys:
        return None
    return [min(xs), min(ys), max(xs), max(ys)]


def _conf(node: dict[str, Any]) -> float | None:
    for key in ("confidence", "conf", "score"):
        if key in node:
            try:
                return float(node[key])
            except (TypeError, ValueError):
                return None
    return None


def normalize_annotation(ann: dict[str, Any]) -> dict[str, Any]:
    width = int(float(ann.get("width", 0) or 0))
    height = int(float(ann.get("height", 0) or 0))

    lines: list[dict[str, Any]] = []
    for block in ann.get("blocks", []) or []:
        for ln in block.get("lines", []) or []:
            text = (ln.get("text") or "").strip()
            if not text:
                # соберём из слов, если text пуст
                text = " ".join((w.get("text") or "")
                                for w in (ln.get("words") or [])).strip()
            if not text:
                continue
            lines.append({"text": text, "bbox": _bbox(ln), "conf": _conf(ln)})

    tables: list[dict[str, Any]] = []
    for tbl in ann.get("tables", []) or []:
        cells = []
        for cell in tbl.get("cells", []) or []:
            cells.append({
                "r": int(float(cell.get("rowIndex", 0) or 0)),
                "c": int(float(cell.get("columnIndex", 0) or 0)),
                "rs": int(float(cell.get("rowSpan", 1) or 1)),
                "cs": int(float(cell.get("columnSpan", 1) or 1)),
                "text": (cell.get("text") or "").strip(),
                "bbox": _bbox(cell),
                "conf": _conf(cell),
            })
        tables.append({
            "rows": int(float(tbl.get("rowCount", 0) or 0)),
            "cols": int(float(tbl.get("columnCount", 0) or 0)),
            "bbox": _bbox(tbl),
            "cells": cells,
        })

    full_text = ann.get("fullText")
    if not full_text:
        full_text = "\n".join(l["text"] for l in lines)

    return {"width": width, "height": height,
            "full_text": full_text, "lines": lines, "tables": tables}


DEFAULT_MODELS = ("handwritten", "table")
