
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

_THIN = Side(style="thin", color="999999")
BORDER = Border(left=_THIN, right=_THIN, top=_THIN, bottom=_THIN)
HEAD_FILL = PatternFill("solid", fgColor="D9E1F2")
SECT_FILL = PatternFill("solid", fgColor="BDD7EE")
DITTO_FILL = PatternFill("solid", fgColor="FFF2CC")
LOWCONF_FILL = PatternFill("solid", fgColor="FCE4D6")
BOLD = Font(bold=True)
TITLE_FONT = Font(bold=True, size=13)
WRAP = Alignment(wrap_text=True, vertical="top")
CENTER = Alignment(horizontal="center", vertical="center", wrap_text=True)

LOWCONF_THRESHOLD = 0.55


def export_all(result: dict[str, Any], out_base: str | Path) -> dict[str, str]:
    out_base = Path(out_base)
    out_base.parent.mkdir(parents=True, exist_ok=True)
    xlsx = out_base.with_suffix(".xlsx")
    js = out_base.with_suffix(".json")
    csvf = out_base.with_suffix(".csv")
    txt = out_base.with_suffix(".txt")

    _write_xlsx(result, xlsx)
    js.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_csv(result, csvf)
    _write_txt(result, txt)
    return {"xlsx": str(xlsx), "json": str(js), "csv": str(csvf), "txt": str(txt)}


def _write_xlsx(result: dict[str, Any], path: Path) -> None:
    from . import forms_layout
    wb = Workbook()
    _text_sheet(wb.active, result)
    used = {"Весь текст"}
    t_idx = 0
    for sh in result.get("sheets", []):
        for tbl in sh.get("tables", []):
            t_idx += 1
            name = _unique(f"Таблица {t_idx}", used)
            ws = wb.create_sheet(name)
            if not forms_layout.write_table(ws, tbl):
                _table_sheet(ws, sh.get("name", ""), tbl)
    wb.save(path)


def _text_sheet(ws, result: dict[str, Any]) -> None:
    ws.title = "Весь текст"
    ws["A1"] = "Распознанный текст — всё содержимое документа"
    ws["A1"].font = TITLE_FONT
    r = 3
    ws.cell(r, 1, "Текст").font = BOLD
    ws.cell(r, 2, "Уверенность").font = BOLD
    ws.cell(r, 1).fill = HEAD_FILL
    ws.cell(r, 2).fill = HEAD_FILL
    ws.cell(r, 1).border = BORDER
    ws.cell(r, 2).border = BORDER
    r += 1
    for sh in result.get("sheets", []):
        c = ws.cell(r, 1, sh.get("name", "лист"))
        c.font = BOLD
        c.fill = SECT_FILL
        c.border = BORDER
        ws.cell(r, 2).fill = SECT_FILL
        ws.cell(r, 2).border = BORDER
        r += 1
        for ln in sh.get("lines", []):
            tc = ws.cell(r, 1, ln.get("text", ""))
            tc.alignment = WRAP
            tc.border = BORDER
            cf = ln.get("conf")
            vc = ws.cell(r, 2, "" if cf is None else round(float(cf), 2))
            vc.alignment = CENTER
            vc.border = BORDER
            if cf is not None and float(cf) < LOWCONF_THRESHOLD:
                tc.fill = LOWCONF_FILL
            r += 1
    ws.column_dimensions["A"].width = 100
    ws.column_dimensions["B"].width = 13
    ws.freeze_panes = "A4"


def _table_sheet(ws, sheet_name: str, tbl: dict[str, Any]) -> None:
    ws.cell(1, 1, f"Таблица из листа: {sheet_name}").font = TITLE_FONT
    grid = tbl.get("grid") or []
    conf = tbl.get("conf") or []
    expanded = tbl.get("expanded") or []
    merges = tbl.get("merges") or []
    top = 3

    n_cols = tbl.get("cols") or (len(grid[0]) if grid else 0)
    col_maxlen = [0] * max(n_cols, 1)

    for i, row in enumerate(grid):
        for j, val in enumerate(row):
            cell = ws.cell(top + i, j + 1, val)
            cell.border = BORDER
            long = len(str(val)) > 16
            cell.alignment = WRAP if long else CENTER
            if i == 0:
                cell.font = BOLD
                cell.fill = HEAD_FILL
            if i < len(expanded) and j < len(expanded[i]) and expanded[i][j]:
                cell.fill = DITTO_FILL
            cf = conf[i][j] if i < len(conf) and j < len(conf[i]) else None
            if cf is not None and float(cf) < LOWCONF_THRESHOLD:
                cell.fill = LOWCONF_FILL
            if j < len(col_maxlen):
                col_maxlen[j] = max(col_maxlen[j], len(str(val)))

    for (r, c, rs, cs) in merges:
        if rs <= 1 and cs <= 1:
            continue
        sr, sc = top + r, c + 1
        er, ec = top + r + rs - 1, c + cs
        if er >= sr and ec >= sc:
            ws.merge_cells(start_row=sr, start_column=sc, end_row=er, end_column=ec)

    for j in range(n_cols):
        w = min(max(col_maxlen[j] + 2, 6), 40)
        ws.column_dimensions[get_column_letter(j + 1)].width = w
    if grid:
        ws.freeze_panes = f"A{top + 1}"


def _write_csv(result: dict[str, Any], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        wr = csv.writer(f, delimiter=";")
        t_idx = 0
        for sh in result.get("sheets", []):
            for tbl in sh.get("tables", []):
                t_idx += 1
                wr.writerow([f"# Таблица {t_idx} — {sh.get('name','')}"])
                for row in tbl.get("grid") or []:
                    wr.writerow(row)
                wr.writerow([])


def _write_txt(result: dict[str, Any], path: Path) -> None:
    parts = []
    for sh in result.get("sheets", []):
        parts.append("=" * 70)
        parts.append(sh.get("name", "лист"))
        parts.append("=" * 70)
        parts.append(sh.get("full_text", "") or
                     "\n".join(l.get("text", "") for l in sh.get("lines", [])))
        parts.append("")
    path.write_text("\n".join(parts), encoding="utf-8")


def _unique(name: str, used: set[str]) -> str:
    for ch in r'[]:*?/\\':
        name = name.replace(ch, "_")
    name = name[:31]
    base = name
    i = 2
    while name in used:
        suffix = f" {i}"
        name = base[:31 - len(suffix)] + suffix
        i += 1
    used.add(name)
    return name