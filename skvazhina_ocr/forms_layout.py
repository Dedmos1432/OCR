

from __future__ import annotations
from typing import Any

from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

_THIN = Side(style="thin", color="808080")
BORDER = Border(left=_THIN, right=_THIN, top=_THIN, bottom=_THIN)
HEAD_FILL = PatternFill("solid", fgColor="D9E1F2")
DITTO_FILL = PatternFill("solid", fgColor="FFF2CC")
LOWCONF_FILL = PatternFill("solid", fgColor="FCE4D6")
BOLD = Font(bold=True, size=9)
TITLE_FONT = Font(bold=True, size=12)
VERT = Alignment(textRotation=90, horizontal="center", vertical="center", wrap_text=True)
CTR = Alignment(horizontal="center", vertical="center", wrap_text=True)
LEFT = Alignment(horizontal="left", vertical="center", wrap_text=True)
LOWCONF = 0.55

JOURNAL_LEFT_SPEC = [
    ("single", "№ проходок (проб)", 5, True),
    ("group", "Глубина, м", [("скважины", 5, True), ("обсадки трубами", 5, True)]),
    ("single", "Литологический разрез", 5, True),
    ("single", "ОПИСАНИЕ РАЗРЕЗА", 36, False),
    ("single", "Отметка о таликах, мерзлоте и водоносности", 6, True),
    ("single", "Категория породы", 6, True),
    ("single", "Объём извлечённой породы, см³", 8, True),
]
JOURNAL_LEFT_NUMS = list(range(1, 9))

SAMPLING_RIGHT_SPEC = [
    ("single", "Объём породы теоретический, см³", 8, True),
    ("single", "Диаметр скважины по манометру", 6, True),
    ("group", "Результат опробования, мг",
     [("визуально", 5, True), ("лаборатория, вес", 5, True)]),
    ("single", "Вес металла, получен. от дополнит. промывки", 6, True),
    ("single", "Вес металла, привяз. к подсчёту", 6, True),
    ("group", "Процент", [("каменистости", 5, True), ("ледянистости", 5, True)]),
    ("single", "Среднее содержание по промывке", 6, True),
    ("single", "Содержание металла на куб. м с учётом приборности", 8, True),
]
SAMPLING_RIGHT_NUMS = list(range(9, 19))


def _looks_like_header(row: list[str]) -> bool:
    first = (row[0] if row else "").strip()
    return not (first.isdigit() or first in ("", "1"))


def detect_kind(table: dict[str, Any]) -> str | None:
    cols = table.get("cols") or 0
    grid = table.get("grid") or []
    head = " ".join(grid[0]).lower() if grid else ""
    if cols == 8 and ("описание" in head or "проходок" in head or "глубина" in head):
        return "journal_left"
    if cols == 10 and ("опроб" in head or "теоретичес" in head or "процент" in head):
        return "sampling_right"
    return None


def write_faithful(ws, title: str, spec, graph_nums, table: dict[str, Any],
                   extra_blank: int = 8) -> None:
    grid = table.get("grid") or []
    conf = table.get("conf") or []
    expanded = table.get("expanded") or []
    start = 1 if (grid and _looks_like_header(grid[0])) else 0
    data = grid[start:]

    ws.cell(1, 1, title).font = TITLE_FONT
    htop = 3
    nrow = htop + 2
    dtop = htop + 3

    widths: list[int] = []
    for seg in spec:
        if seg[0] == "single":
            widths.append(seg[2])
        else:
            widths.extend(w for (_, w, _) in seg[2])
    ncols = len(widths)
    for i, w in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(i)].width = w

    c = 1
    for seg in spec:
        if seg[0] == "single":
            _, label, _, rot = seg
            cell = ws.cell(htop, c, label)
            ws.merge_cells(start_row=htop, start_column=c, end_row=htop + 1, end_column=c)
            cell.font = BOLD
            cell.fill = HEAD_FILL
            cell.alignment = VERT if rot else CTR
            for rr in (htop, htop + 1):
                ws.cell(rr, c).border = BORDER
                ws.cell(rr, c).fill = HEAD_FILL
            c += 1
        else:
            _, glabel, subs = seg
            n = len(subs)
            gcell = ws.cell(htop, c, glabel)
            ws.merge_cells(start_row=htop, start_column=c, end_row=htop, end_column=c + n - 1)
            gcell.font = BOLD
            gcell.fill = HEAD_FILL
            gcell.alignment = CTR
            for j, (sub, _, rot) in enumerate(subs):
                sc = ws.cell(htop + 1, c + j, sub)
                sc.font = BOLD
                sc.fill = HEAD_FILL
                sc.alignment = VERT if rot else CTR
                sc.border = BORDER
            for jj in range(n):
                ws.cell(htop, c + jj).border = BORDER
            c += n
    ws.row_dimensions[htop].height = 120
    ws.row_dimensions[htop + 1].height = 70

    for i, num in enumerate(graph_nums[:ncols], 1):
        cell = ws.cell(nrow, i, num)
        cell.font = BOLD
        cell.alignment = CTR
        cell.border = BORDER
    ws.row_dimensions[nrow].height = 14

    wrap_cols = {i for i, w in enumerate(widths) if w >= 20}
    for di, row in enumerate(data):
        r = dtop + di
        gi = start + di
        for ci in range(ncols):
            val = row[ci] if ci < len(row) else ""
            cell = ws.cell(r, ci + 1, val)
            cell.border = BORDER
            cell.alignment = LEFT if ci in wrap_cols else CTR
            if gi < len(expanded) and ci < len(expanded[gi]) and expanded[gi][ci]:
                cell.fill = DITTO_FILL
            cf = conf[gi][ci] if gi < len(conf) and ci < len(conf[gi]) else None
            if cf is not None and float(cf) < LOWCONF:
                cell.fill = LOWCONF_FILL

    for k in range(extra_blank):
        r = dtop + len(data) + k
        for ci in range(ncols):
            ws.cell(r, ci + 1).border = BORDER

    ws.freeze_panes = ws.cell(dtop, 1)


def write_table(ws, table: dict[str, Any]) -> bool:
    kind = detect_kind(table)
    if kind == "journal_left":
        write_faithful(ws, "Буровой журнал — графы 1–8 (описание разреза)",
                       JOURNAL_LEFT_SPEC, JOURNAL_LEFT_NUMS, table)
        return True
    if kind == "sampling_right":
        write_faithful(ws, "Опробование — графы 9–18",
                       SAMPLING_RIGHT_SPEC, SAMPLING_RIGHT_NUMS, table)
        return True
    return False
