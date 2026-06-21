

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from . import assemble, export, preprocess, render

ENGINES = [("Gemini (Google)", "gemini"),
           ("Yandex Vision OCR", "yandex")]

ENGINE_INFO = {
    "gemini": {
        "needs_folder": False,
        "model_default": "gemini-2.5-flash",
        "key_hint": "Ключ Gemini — aistudio.google.com",
        "key_env": ["GEMINI_API_KEY", "GOOGLE_API_KEY"],
        "folder_env": [],
    },
    "yandex": {
        "needs_folder": True,
        "model_default": "",
        "key_hint": "Yandex Cloud: API-ключ сервисного аккаунта + folder id. ",
        "key_env": ["YANDEX_API_KEY", "YC_API_KEY"],
        "folder_env": ["YANDEX_FOLDER_ID", "YC_FOLDER_ID"],
    },
}


def process_ocr(name: str, page: int, side: str, ocr: dict[str, Any],
                expand: bool) -> dict[str, Any]:
    lines = assemble.order_lines(ocr.get("lines") or [])
    tables_out = []
    for t in ocr.get("tables") or []:
        bt = assemble.build_table(t)
        bt["expanded"] = (assemble.expand_ditto(bt["grid"]) if expand
                          else [[False] * bt["cols"] for _ in range(bt["rows"])])
        tables_out.append(bt)
    full_text = ocr.get("full_text") or "\n".join(l["text"] for l in lines)
    return {"name": name, "page": page, "side": side,
            "full_text": full_text, "lines": lines, "tables": tables_out}


def _recognize_sheet(img, engine: str, model: str | None, api_key: str | None,
                     folder_id: str | None) -> dict[str, Any]:
    if engine == "yandex":
        from . import ocr_yandex
        merged: dict[str, Any] = {"width": 0, "height": 0,
                                  "full_text": "", "lines": [], "tables": []}
        rt = ocr_yandex.recognize(img, model="handwritten",
                                  api_key=api_key, folder_id=folder_id)
        merged.update(width=rt.get("width", 0), height=rt.get("height", 0))
        merged["lines"] = rt.get("lines") or []
        merged["full_text"] = rt.get("full_text", "")
        rb = ocr_yandex.recognize(img, model="table",
                                  api_key=api_key, folder_id=folder_id)
        merged["tables"] = rb.get("tables") or []
        if not merged["full_text"]:
            merged["full_text"] = "\n".join(l["text"] for l in merged["lines"])
        return merged
    from . import ocr_vlm
    return ocr_vlm.recognize(img, provider="gemini", model=model, api_key=api_key)


def process_file(input_path: str, out_base: str, *, engine: str = "gemini",
                 model: str | None = None, api_key: str | None = None,
                 folder_id: str | None = None, split: bool = True,
                 deskew: bool = True, enhance: bool = True, expand: bool = True,
                 dpi: int = 300, save_debug: str | None = None,
                 log: Callable[[str], None] = print) -> dict[str, str]:
    log(f"Движок: {engine}")
    log(f"Открываю файл: {Path(input_path).name}")
    spreads = render.render_input(input_path, dpi=dpi)
    log(f"Страниц/разворотов: {len(spreads)}")

    dbg = Path(save_debug) if save_debug else None
    if dbg:
        dbg.mkdir(parents=True, exist_ok=True)

    sheets: list[dict[str, Any]] = []
    for pi, spread in enumerate(spreads, 1):
        if split:
            halves = preprocess.split_spread(spread)
            parts = ([("Лево", halves[0]), ("Право", halves[1])] if halves
                     else [("Целиком", spread)])
        else:
            parts = [("Целиком", spread)]

        for side, img in parts:
            if deskew:
                img = preprocess.deskew(img)
            if enhance:
                img = preprocess.enhance(img)
            if dbg is not None:
                import cv2
                cv2.imwrite(str(dbg / f"p{pi}_{side}.png"), img)

            name = (f"Страница {pi}" if side == "Целиком"
                    else f"Разворот {pi} — {side}")
            log(f"Распознаю: {name} …")
            try:
                ocr = _recognize_sheet(img, engine, model, api_key, folder_id)
                log(f"   готово: строк {len(ocr.get('lines') or [])}, "
                    f"таблиц {len(ocr.get('tables') or [])}")
            except Exception as e:  # noqa: BLE001
                log(f"   [!] ошибка: {e}")
                ocr = {"width": 0, "height": 0, "full_text": "",
                       "lines": [], "tables": []}
            sheets.append(process_ocr(name, pi, side, ocr, expand))

    result = {"source": str(input_path), "engine": engine, "sheets": sheets}
    paths = export.export_all(result, out_base)
    log("Выгрузка готова:")
    for k in ("xlsx", "json", "csv", "txt"):
        if k in paths:
            log(f"   {k.upper()}: {paths[k]}")
    return paths
