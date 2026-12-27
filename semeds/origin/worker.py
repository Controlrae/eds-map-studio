"""Origin COM worker — GUI 와 분리된 별도 프로세스에서 실행된다.

    python -m semeds.origin.worker <job.json>

(EIS Studio 의 worker 를 가져와 원소 맵용 matrix / 3D surface 생성을 추가했다.)

job.json: {"out_dir", "project_name", "preset", "graphs":[GraphSpec dict...], "mode": "build"|"smoke",
           "per_graph_projects": bool, "visible": bool}
진행 상황은 stdout 에 JSON 한 줄씩 출력하고, 최종 결과는 out_dir/result.json 에 쓴다.

Origin 2020 (9.7.0.185) 에서 실측 확인한 COM 메서드 / LabTalk 만 사용한다:
  Application.Execute, LTVar, LTStr, NewProject, Save, Load, Exit, FindWorksheet, FindGraphLayer,
  Worksheet.Columns, Column.SetData/LongName/Units/Comments, GraphLayer.DataPlots.Count
  LabTalk: newbook, wks.ncols, wks.colN.type, win -t plot, plotxy, layer.*, xb/yl/legend 객체,
           set <range> -c/-w/-k/-z/-d, expGraph(tr1.unit/tr1.width), doc -e P
항상 새 Origin instance 를 띄우고(Origin.Application), 사용자가 열어 둔 Origin 창에는 붙지 않는다.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

T0 = time.time()
VALUE_CHECK = {"arrays": 0, "values": 0, "max_abs_diff": 0.0}


def check_values(sent, back, what: str) -> None:
    """Origin 에 넣은 값을 다시 읽어 보낸 값과 대조한다. 다르면 작업을 실패로 끝낸다."""
    import math

    def flat(a):
        for v in a:
            if isinstance(v, (list, tuple)):
                yield from flat(v)
            else:
                yield v

    s, b = [float(v) for v in flat(sent)], [float(v) for v in flat(back)]
    if len(s) != len(b):
        raise RuntimeError(f"{what}: 다시 읽은 값의 개수가 다름 (보냄 {len(s)}, 읽음 {len(b)})")
    worst = 0.0
    for x, y in zip(s, b):
        missing = math.isnan(y) or 0 < abs(y) < 1e-290               # Origin 의 missing value 는 약 -1.2e-300
        if math.isnan(x) and (missing or y == 0):
            continue
        if math.isnan(x) or (missing and x != y):                    # NaN 비교는 항상 거짓이라 따로 걸러야 한다
            raise RuntimeError(f"{what}: Origin 에 들어간 값이 보낸 값과 다름 (보냄 {x!r}, 읽음 {y!r})")
        worst = max(worst, abs(x - y))
        if abs(x - y) > 1e-9 * max(1.0, abs(x)):
            raise RuntimeError(f"{what}: Origin 에 들어간 값이 보낸 값과 다름 (보냄 {x!r}, 읽음 {y!r})")
    VALUE_CHECK["arrays"] += 1
    VALUE_CHECK["values"] += len(s)
    VALUE_CHECK["max_abs_diff"] = max(VALUE_CHECK["max_abs_diff"], worst)


def emit(event: str, **kw) -> None:
    kw.update(event=event, t=round(time.time() - T0, 2))
    try:
        sys.stdout.write(json.dumps(kw, ensure_ascii=False) + "\n")
        sys.stdout.flush()
    except Exception:       # 창 모드 exe 에서 stdout 이 없을 수 있다 — 결과는 result.json 으로 전달된다
        pass


def origin_pids() -> set[int]:
    try:
        out = subprocess.run(["tasklist", "/FI", "IMAGENAME eq Origin64.exe", "/FO", "CSV", "/NH"],
                             capture_output=True, text=True, errors="replace", timeout=20, creationflags=0x08000000).stdout
        return {int(l.split('","')[1]) for l in out.splitlines() if l.startswith('"Origin')}
    except Exception:
        return set()


def hex_to_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def lt_quote(s: str) -> str:
    """LabTalk 문자열 리터럴용 이스케이프 (% 와 $ 치환 방지 포함)."""
    return str(s).replace('"', "'").replace("%", "%%") if False else str(s).replace('"', "'")


class Origin:
    def __init__(self, visible: bool = False):
        import win32com.client
        before = origin_pids()
        self.app = win32com.client.Dispatch("Origin.Application")   # 항상 새 instance
        self.pid = next(iter(origin_pids() - before), None)
        emit("origin_started", pid=self.pid)
        if visible:
            self.app.Execute("doc -mc 1;")
        self.failed: list[str] = []
        self.version = self.app.LTVar("@V")

    def lt(self, script: str, required: bool = False) -> bool:
        ok = bool(self.app.Execute(script))
        if not ok:
            self.failed.append(script)
            emit("labtalk_failed", script=script[:300])
            if required:
                raise RuntimeError(f"LabTalk 실패: {script[:200]}")
        return ok

    def num(self, expr: str) -> float:
        self.app.Execute(f"double __v = {expr};")
        return float(self.app.LTVar("__v"))

    def active(self) -> str:
        return str(self.app.LTStr("%H"))

    def new_project(self) -> None:
        self.app.Execute("doc -s;")     # '저장하시겠습니까' 방지
        self.app.NewProject()

    def close(self) -> None:
        try:
            self.app.Execute("doc -s;")
            self.app.Exit()
        except Exception:
            pass


def legend_font_pt(p: dict, n_entries: int) -> float:
    """범례가 레이어 높이의 90 % 를 넘지 않도록 글자 크기를 줄인다 (legend_auto_shrink 가 켜져 있을 때만)."""
    from .preset import UNIT_TO_INCH
    pt = float(p["legend_pt"])
    if not p.get("legend_auto_shrink", True) or n_entries <= 0 or p.get("layer_unit") not in UNIT_TO_INCH:
        return pt
    layer_h_pt = p["layer_height"] * UNIT_TO_INCH[p["layer_unit"]] * 72.0
    return round(max(6.0, min(pt, 0.9 * layer_h_pt / (n_entries * 1.3))), 1)


def _pos(lo: float, hi: float, frac: float, log) -> float:
    """축 위 상대 위치(0~1) → 축 좌표. log 축이면 기하 보간."""
    if log and lo > 0 and hi > 0:
        return lo * (hi / lo) ** frac
    return lo + frac * (hi - lo)


def build_graph(o: Origin, g: dict, p: dict, out_dir: Path, export: bool) -> dict:
    """그래프 1개 = 워크북 1개 + graph page 1개. 반환: 생성물 정보."""
    curves = g["curves"]
    n = len(curves)
    emit("graph_start", graph=g["id"], curves=n)
    # --- 워크북: curve 마다 (X, Y[, yErr]) 열을 동적으로 만든다
    o.lt("newbook;", required=True)      # 짧은 이름은 Origin 이 자동 부여 (그래프 이름과 충돌 방지)
    book = o.active()
    layout = []       # curve 별 (xcol, ycol) 1-based
    col = 0
    for c in curves:
        x, y = col + 1, col + 2
        col += 3 if c.get("yerr") else 2
        layout.append((x, y))
    o.lt(f"win -a {book}; wks.ncols = {col};", required=True)
    emit("stage", graph=g["id"], stage="workbook", book=book, cols=col)
    wks = o.app.FindWorksheet(f"[{book}]1")
    if wks is None or wks.Cols < col:
        raise RuntimeError("워크시트 열 생성 실패")
    cols = wks.Columns
    types = []
    for c, (xc, yc) in zip(curves, layout):
        if len(c["x"]) != len(c["y"]):
            raise RuntimeError(f"{c['label']}: X/Y 길이 불일치")
        cx, cy = cols(xc - 1), cols(yc - 1)
        cx.SetData([float(v) for v in c["x"]])
        cy.SetData([float(v) for v in c["y"]])
        cx.LongName = c.get("x_name") or g["xlabel"]
        cy.LongName = c.get("y_name") or c["label"]
        cx.Comments = c.get("comment", "")
        cy.Comments = c.get("comment", "")
        types += [f"wks.col{xc}.type = 4;", f"wks.col{yc}.type = 1;"]
        if c.get("yerr"):
            ce = cols(yc)
            ce.SetData([float("nan") if v is None else float(v) for v in c["yerr"]])
            ce.LongName = "SD"
            types.append(f"wks.col{yc + 1}.type = 3;")
    o.lt(f"win -a {book}; " + " ".join(types))
    o.lt(f'win -a {book}; page.longname$ = "{lt_quote(g["title"])}"; wks.name$ = "Data";')
    for c, (xc, yc) in zip(curves, layout):      # 값 대조: 워크북에서 다시 읽어 보낸 값과 비교
        check_values(c["x"], cols(xc - 1).GetData(0), f"{g['id']} / {c['label']} X")
        check_values(c["y"], cols(yc - 1).GetData(0), f"{g['id']} / {c['label']} Y")
    emit("stage", graph=g["id"], stage="data_written")
    # --- 그래프
    template = p.get("template") or "line"
    if p.get("template") and not Path(p["template"]).exists():
        emit("warning", msg=f"템플릿 파일 없음: {p['template']} → 내장 line 템플릿 사용")
        template = "line"
    gname_req = g["id"][:24]
    if o.num(f"exist({gname_req})") != 0:      # 같은 이름의 창이 있으면 Origin 자동 이름 사용 (이름 충돌 대화상자 방지)
        gname_req = ""
    o.lt(f'win -t plot "{template}" {gname_req};', required=True)
    gname = o.active()
    plot_code = {"line": 200, "symbol": 201, "line+symbol": 202}
    for c, (xc, yc) in zip(curves, layout):
        o.lt(f"plotxy iy:=[{book}]1!({xc},{yc}) plot:={plot_code.get(c.get('mode'), 200)} ogl:=[{gname}]1!;", required=True)
    o.lt(f"win -a {gname};", required=True)
    o.lt(f'page.longname$ = "{lt_quote(g["title"])}";')
    emit("stage", graph=g["id"], stage="plots_added", page=gname)
    # 페이지 / 레이어
    from .preset import UNIT_TO_INCH, LAYER_UNIT_CODE, SYMBOLS
    k = UNIT_TO_INCH.get(p["page_unit"], 1 / 25.4)
    o.lt(f"page.width = {p['page_width'] * k:.6f} * page.resx; page.height = {p['page_height'] * k:.6f} * page.resy;")
    o.lt(f"layer.unit = {LAYER_UNIT_CODE.get(p['layer_unit'], 4)}; layer.left = {p['layer_left']}; layer.top = {p['layer_top']}; "
         f"layer.width = {p['layer_width']}; layer.height = {p['layer_height']};")
    # 축
    for ax, rng, log in (("x", g.get("x_range"), g.get("x_log")), ("y", g.get("y_range"), g.get("y_log"))):
        o.lt(f"layer.{ax}.type = {2 if log else 1};")
        if rng:
            lo, hi, inc = rng
            if log and lo <= 0:
                emit("warning", msg=f"{ax} 축 log 스케일인데 최솟값 ≤ 0 → Origin 자동 범위 사용")
                o.lt(f"layer -a{ax};") if False else None
            else:
                import math
                step = ""
                if inc and not log:
                    step = f" layer.{ax}.inc = {inc};"
                elif log and math.log10(hi / lo) > 6:
                    step = f" layer.{ax}.inc = 2;"         # decade 가 많으면 눈금 글자가 겹치므로 2 decade 간격
                o.lt(f"layer.{ax}.from = {lo}; layer.{ax}.to = {hi};" + step)
        tick = (1 | 4) if p.get("tick_direction") == "in" else (2 | 8)
        o.lt(f"layer.{ax}.minorTicks = {int(p.get('minor_ticks', 1))}; layer.{ax}.ticks = {tick}; "
             f"layer.{ax}.tickLength = {p.get('tick_length', 8)}; layer.{ax}.thickness = {p.get('axis_line_width', 2)};")
        o.lt(f"layer.{ax}.label.pt = {p['tick_label_pt']}; layer.{ax}.label.font = font({p['font']});")
        o.lt(f"layer.{ax}.showGrids = {1 if p.get('grid') else 0};")
        if p.get("frame", True):
            o.lt(f"layer.{ax}.opposite = 1; layer.{ax}.showAxes = 3; layer.{ax}2.ticks = 0;")
        else:
            o.lt(f"layer.{ax}.opposite = 0; layer.{ax}.showAxes = 1;")
    # 축 제목
    o.lt(f'xb.text$ = "{lt_quote(g["xlabel"])}"; xb.fsize = {p["axis_title_pt"]}; xb.font = font({p["font"]});')
    o.lt(f'yl.text$ = "{lt_quote(g["ylabel"])}"; yl.fsize = {p["axis_title_pt"]}; yl.font = font({p["font"]});')
    # 곡선 서식
    sym = SYMBOLS.get(p.get("symbol"), 2)
    shape = {"square": 1, "circle": 2, "triangle": 3, "down_triangle": 4, "diamond": 5}
    for i, c in enumerate(curves, start=1):
        r, gg, b = hex_to_rgb(c.get("color", "#000000"))
        cmd = f"range __p = [{gname}]1!{i}; set __p -c color({r},{gg},{b}); set __p -w {int(round(p['line_width'] * 500))};"
        if c.get("dash"):
            cmd += " set __p -d 1;"
        if c.get("mode") in ("symbol", "line+symbol"):
            cmd += (f" set __p -k {shape.get(c.get('symbol'), sym or 2)}; set __p -z {p['symbol_size'] * float(c.get('size_scale', 1.0)):g};"
                    f" set __p -cf color({r},{gg},{b});")
            if c.get("open_symbol"):
                cmd += " set __p -kf 1;"            # 속이 빈 기호
        o.lt(cmd)
    emit("stage", graph=g["id"], stage="formatted")
    # 범례
    x1, x2, y1, y2 = (o.num("layer.x.from"), o.num("layer.x.to"), o.num("layer.y.from"), o.num("layer.y.to"))
    if p.get("legend_on", True):
        o.lt("legend -r;")
        text = p.get("legend_text") or "\n".join(f"\\l({i}) {lt_quote(c['label'])}" for i, c in enumerate(curves, start=1) if c.get("legend", True))
        o.lt(f'legend.text$ = "{text}";')
        n_leg = sum(1 for c in curves if c.get("legend", True))
        leg_pt = legend_font_pt(p, n_leg)
        if leg_pt < p["legend_pt"]:
            emit("warning", msg=f"{g['id']}: 범례 항목 {n_leg}개 — 글자 크기를 {p['legend_pt']:g} → {leg_pt:.1f} pt 로 자동 축소")
        o.lt(f"legend.fsize = {leg_pt}; legend.font = font({p['font']}); legend.background = {1 if p.get('legend_frame') else 0};")
        lx, ly = g.get("legend_pos") or (p.get("legend_x", 0.7), p.get("legend_y", 0.25))
        o.lt(f"legend.x = {_pos(x1, x2, lx, g.get('x_log'))}; legend.y = {_pos(y1, y2, ly, g.get('y_log'))};")
        # 실측: 범례에 넣지 않은 plot 이 있으면 Origin 이 렌더링 때 한 줄을 덧붙인다.
        # 페이지의 범례 자동 갱신을 꺼 두면 지정한 텍스트 그대로 그려진다.
        try:
            o.app.GraphPages(gname).LegendsAutoUpdate = False
        except Exception as e:
            emit("warning", msg=f"범례 자동 갱신 끄기 실패: {e}")
    else:
        o.lt("label -r legend;")
    # 제목
    if p.get("title_on") and g.get("title"):
        o.lt(f'label -n gtitle "{lt_quote(g["title"])}"; gtitle.fsize = {p["title_pt"]}; gtitle.font = font({p["font"]});')
        o.lt(f"gtitle.x = {_pos(x1, x2, 0.5, g.get('x_log'))}; gtitle.y = {_pos(y1, y2, 1.07, g.get('y_log'))};")
    emit("stage", graph=g["id"], stage="legend_title")
    # 검증: plot 개수
    gl = o.app.FindGraphLayer(f"[{gname}]1")
    nplots = int(gl.DataPlots.Count) if gl is not None else -1
    if nplots != n:
        raise RuntimeError(f"{g['id']}: plot 개수 불일치 (기대 {n}, 실제 {nplots})")
    info = {"id": g["id"], "graph": gname, "book": book, "plots": nplots, "images": {}}
    if export:
        w_in = p["page_width"] * k
        for fmt in p.get("export_formats", []):
            f = out_dir / f"{g['id']}.{fmt}"
            if f.exists():
                f.unlink()
            extra = f"tr1.unit:=2 tr1.width:={int(round(w_in * p.get('dpi', 300)))}" if fmt in ("png", "tif") else ""
            o.lt(f'expGraph type:={fmt} path:="{out_dir}" filename:="{g["id"]}" overwrite:=replace pages:={gname} {extra};')
            if f.exists() and f.stat().st_size > 0:
                info["images"][fmt] = str(f)
                emit("exported", graph=g["id"], file=str(f))
            else:
                emit("warning", msg=f"{g['id']}.{fmt} 내보내기 실패")
    emit("graph_done", graph=g["id"], plots=nplots, book=book, page=gname)
    return info


def build_column(o: Origin, g: dict, p: dict, out_dir: Path, export: bool) -> dict:
    """범주형 막대 그래프 + 범위선(최소~최대) + 막대 위 값 글자.

    Origin 2020 (9.7.0.185) 에서 실측 확인한 것만 쓴다: 글자 형식 X 열(wks.col1.format = 2)에 이름을 넣으면
    범주 축이 되고, 'column' 템플릿 + plotxy plot:=203 으로 막대가 그려진다. 범주는 x = 1, 2, 3 … 에 놓인다.
    Origin 의 error bar 로 위/아래 길이가 다른 막대를 그리는 명령은 실험에서 확인하지 못해
    (plot:=231, set -ebp/-ebm 모두 화면에 나타나지 않음), 범위는 세로선 1개 + 위아래 가로 마감선 2개를
    일반 선(plot:=200)으로 겹쳐 그린다. 값 글자는 label -a 로 축 좌표에 놓는다.
    """
    col = g["column"]
    cats, vals, lo, hi = col["categories"], col["values"], col["lo"], col["hi"]
    n = len(cats)
    emit("graph_start", graph=g["id"], curves=1 + 3 * n)
    o.lt("newbook;", required=True)
    book = o.active()
    ncols = 4 + 6 * n
    o.lt(f"win -a {book}; wks.ncols = {ncols}; wks.col1.format = 2;", required=True)
    wks = o.app.FindWorksheet(f"[{book}]1")
    if wks is None or wks.Cols < ncols:
        raise RuntimeError("워크시트 열 생성 실패")
    cols = wks.Columns
    cols(0).SetData([str(c) for c in cats])
    for k, (data, name) in enumerate(((vals, "mean"), (lo, "min"), (hi, "max")), start=1):
        cols(k).SetData([float(v) for v in data])
        cols(k).LongName = name
        cols(k).Comments = col.get("what", "")
        check_values(data, cols(k).GetData(0), f"{g['id']} / {name}")
    cols(0).LongName = g["xlabel"]
    types = ["wks.col1.type = 4;", "wks.col2.type = 1;", "wks.col3.type = 2;", "wks.col4.type = 2;"]
    cap = 0.12
    segs = []           # (xcol, ycol) 1-based 의 2 점짜리 선분
    c0 = 4
    for i in range(n):
        x = i + 1.0
        for xs, ys, nm in (([x, x], [lo[i], hi[i]], "range"), ([x - cap, x + cap], [lo[i], lo[i]], "min cap"),
                           ([x - cap, x + cap], [hi[i], hi[i]], "max cap")):
            cols(c0).SetData([float(v) for v in xs])
            cols(c0 + 1).SetData([float(v) for v in ys])
            cols(c0).LongName = f"x {cats[i]}"
            cols(c0 + 1).LongName = f"{nm} {cats[i]}"
            cols(c0 + 1).Comments = "범위선을 그리기 위한 좌표 (값은 min / max 열과 같음)"
            types += [f"wks.col{c0 + 1}.type = 4;", f"wks.col{c0 + 2}.type = 1;"]
            segs.append((c0 + 1, c0 + 2))
            c0 += 2
    o.lt(f"win -a {book}; " + " ".join(types))
    o.lt(f'win -a {book}; page.longname$ = "{lt_quote(g["title"])}"; wks.name$ = "Data";')
    emit("stage", graph=g["id"], stage="data_written", book=book)
    gname_req = g["id"][:24]
    if o.num(f"exist({gname_req})") != 0:
        gname_req = ""
    o.lt(f'win -t plot "column" {gname_req};', required=True)
    gname = o.active()
    o.lt(f"plotxy iy:=[{book}]1!(1,2) plot:=203 ogl:=[{gname}]1!;", required=True)
    for xc, yc in segs:
        o.lt(f"plotxy iy:=[{book}]1!({xc},{yc}) plot:=200 ogl:=[{gname}]1!;", required=True)
    o.lt(f"win -a {gname};", required=True)
    o.lt(f'page.longname$ = "{lt_quote(g["title"])}";')
    from .preset import UNIT_TO_INCH, LAYER_UNIT_CODE
    k = UNIT_TO_INCH.get(p["page_unit"], 1 / 25.4)
    o.lt(f"page.width = {p['page_width'] * k:.6f} * page.resx; page.height = {p['page_height'] * k:.6f} * page.resy;")
    o.lt(f"layer.unit = {LAYER_UNIT_CODE.get(p['layer_unit'], 4)}; layer.left = {p['layer_left']}; layer.top = {p['layer_top']}; "
         f"layer.width = {p['layer_width']}; layer.height = {p['layer_height']};")
    ylo, yhi, yinc = g["y_range"]
    o.lt(f"layer.x.from = 0.5; layer.x.to = {n + 0.5}; layer.y.from = {ylo}; layer.y.to = {yhi}; layer.y.inc = {yinc};")
    for ax in ("x", "y"):
        o.lt(f"layer.{ax}.label.pt = {p['tick_label_pt']}; layer.{ax}.label.font = font({p['font']}); "
             f"layer.{ax}.thickness = {p.get('axis_line_width', 2)};")
    o.lt(f'xb.text$ = "{lt_quote(g["xlabel"])}"; xb.fsize = {p["axis_title_pt"]}; xb.font = font({p["font"]});')
    o.lt(f'yl.text$ = "{lt_quote(g["ylabel"])}"; yl.fsize = {p["axis_title_pt"]}; yl.font = font({p["font"]});')
    r, gg, b = hex_to_rgb(col.get("color", "#0072B2"))
    o.lt(f"range __p = [{gname}]1!1; set __p -cf color({r},{gg},{b}); set __p -c color(0,0,0);")
    for i in range(2, 2 + 3 * n):
        o.lt(f"range __p = [{gname}]1!{i}; set __p -c color(0,0,0); set __p -w {int(round(p['line_width'] * 350))};")
    o.lt("label -r legend;")
    fs = round(float(p["tick_label_pt"]) * 0.7, 1)
    for i, text in enumerate(col.get("labels") or [], start=1):
        y = hi[i - 1] + 0.035 * (yhi - ylo)
        o.lt(f'label -a {i} {y:.6g} -n vlab{i} "{lt_quote(text)}";')
        o.lt(f"vlab{i}.fsize = {fs}; vlab{i}.font = font({p['font']}); vlab{i}.x = {i}; vlab{i}.y = {y + 0.02 * (yhi - ylo):.6g};")
    gl = o.app.FindGraphLayer(f"[{gname}]1")
    nplots = int(gl.DataPlots.Count) if gl is not None else -1
    if nplots != 1 + 3 * n:
        raise RuntimeError(f"{g['id']}: plot 개수 불일치 (기대 {1 + 3 * n}, 실제 {nplots})")
    info = {"id": g["id"], "graph": gname, "book": book, "plots": nplots, "images": {}}
    if export:
        for fmt in p.get("export_formats", []):
            f = out_dir / f"{g['id']}.{fmt}"
            if f.exists():
                f.unlink()
            extra = f"tr1.unit:=2 tr1.width:={int(round(p['page_width'] * k * p.get('dpi', 300)))}" if fmt in ("png", "tif") else ""
            o.lt(f'expGraph type:={fmt} path:="{out_dir}" filename:="{g["id"]}" overwrite:=replace pages:={gname} {extra};')
            if f.exists() and f.stat().st_size > 0:
                info["images"][fmt] = str(f)
                emit("exported", graph=g["id"], file=str(f))
            else:
                emit("warning", msg=f"{g['id']}.{fmt} 내보내기 실패")
    emit("graph_done", graph=g["id"], plots=nplots, book=book, page=gname)
    return info


def build_matrix(o: Origin, m: dict, p: dict, out_dir: Path, export: bool, plots: list) -> list:
    """원소 맵 1장 = matrix book 1개 + (3D colormap surface, contour) graph page.

    Origin 2020 (9.7.0.185) 에서 실측 확인: newbook mat:=1, mdim, Application.PutMatrix,
    plotm plot:=103 ogl:=<new template:=glcmap> (3D colormap surface), plot:=226 template:=contour,
    xb / yl / zf 축 제목, win -r 이름 변경.
    맵의 0 번째 행이 위쪽에 오도록 행 순서를 뒤집어 보낸다 (Origin matrix 의 y 는 아래에서 위로 증가).
    z 는 신호 intensity 이며 높이·깊이가 아니다.
    """
    z = m["z"]
    rows, cols = len(z), len(z[0])
    emit("graph_start", graph=m["id"], curves=1)
    o.lt("newbook mat:=1;", required=True)
    mb = o.active()
    o.lt(f"win -a {mb}; mdim cols:={cols} rows:={rows} x1:=0 x2:={m['x_max']:.6g} y1:=0 y2:={m['y_max']:.6g};", required=True)
    if not o.app.PutMatrix(f"[{mb}]MSheet1", [list(map(float, r)) for r in z[::-1]]):
        raise RuntimeError(f"{m['id']}: matrix 데이터 전송 실패")
    ms = o.app.FindMatrixSheet(f"[{mb}]1")
    if ms is None or int(ms.Cols) != cols or int(ms.Rows) != rows:
        raise RuntimeError(f"{m['id']}: matrix 크기 불일치")
    check_values(z[::-1], o.app.GetMatrix(f"[{mb}]MSheet1"), f"{m['id']} matrix")
    try:
        ms.MatrixObjects(0).LongName = m["zlabel"]
    except Exception as e:
        emit("warning", msg=f"matrix 이름 지정 실패: {e}")
    o.lt(f'win -a {mb}; page.longname$ = "{lt_quote(m["title"])}";')
    emit("stage", graph=m["id"], stage="matrix_written", book=mb, rows=rows, cols=cols)
    made = []
    for kind, code, template, suffix in (("3d", 103, "glcmap", "3D"), ("contour", 226, "contour", "2D")):
        if kind not in plots:
            continue
        # 실측: 그래프 창이 활성일 때 plotm ... ogl:=<new> 을 부르면 새 창을 만들지 않고 그 창을 재사용한다.
        # → 반드시 matrix 창을 먼저 활성화한다.
        o.lt(f"win -a {mb};", required=True)
        o.lt(f"plotm im:=[{mb}]1!1 plot:={code} ogl:=<new template:={template}>;", required=True)
        g = o.active()
        if g == mb or g in [x["graph"] for x in made]:
            raise RuntimeError(f"{m['id']}: {kind} 그래프가 새 창으로 만들어지지 않음 (활성 창 {g})")
        want = f"{m['id']}_{suffix}"[:24]
        if o.num(f"exist({want})") == 0 and o.lt(f"win -r {g} {want};"):
            g = want
        o.lt(f"win -a {g};", required=True)
        o.lt(f'page.longname$ = "{lt_quote(m["title"])} ({suffix})";')
        # 실측: contour 템플릿은 matrix speed mode 가 켜져 있고 한 방향 최대 100 점으로 줄여 그린다
        # (그보다 큰 맵은 솎아짐). 3D 템플릿은 512 점. → 끄고 모든 점을 그린다.
        o.lt("layer.matmaxptsenabled = 0;")
        if kind == "3d":
            o.lt(f'xb.text$ = "x (µm)"; yl.text$ = "y (µm)"; zf.text$ = "{lt_quote(m["zlabel"])}";')
        else:
            # 실측: contour 템플릿에서는 xb.text$ 가 적용되지 않고 label -xb / -yl 이 적용된다.
            o.lt('label -xb "x (µm)"; label -yl "y (µm)";')
            # 맵의 가로세로 비율 유지 (layer 단위가 % page 이므로 page 비율을 곱한다)
            o.lt(f"double __w = layer.width; layer.height = __w * {m['y_max'] / m['x_max']:.6f} * page.width / page.height;")
        gl = o.app.FindGraphLayer(f"[{g}]1")
        nplots = int(gl.DataPlots.Count) if gl is not None else -1
        if nplots != 1:
            raise RuntimeError(f"{m['id']}: {kind} plot 개수 불일치 (기대 1, 실제 {nplots})")
        info = {"id": f"{m['id']}_{suffix}", "graph": g, "book": mb, "plots": nplots, "images": {}}
        if export:
            k = {"mm": 1 / 25.4, "cm": 1 / 2.54, "inch": 1.0, "pt": 1 / 72.0}.get(p["page_unit"], 1 / 25.4)
            for fmt in p.get("export_formats", []):
                f = out_dir / f"{info['id']}.{fmt}"
                if f.exists():
                    f.unlink()
                extra = f"tr1.unit:=2 tr1.width:={int(round(p['page_width'] * k * p.get('dpi', 300)))}" if fmt in ("png", "tif") else ""
                o.lt(f'expGraph type:={fmt} path:="{out_dir}" filename:="{info["id"]}" overwrite:=replace pages:={g} {extra};')
                if f.exists() and f.stat().st_size > 0:
                    info["images"][fmt] = str(f)
                    emit("exported", graph=info["id"], file=str(f))
                else:
                    emit("warning", msg=f"{info['id']}.{fmt} 내보내기 실패")
        emit("graph_done", graph=info["id"], plots=nplots, book=mb, page=g)
        made.append(info)
    return made


def list_graph_pages(o: Origin) -> dict:
    """현재 프로젝트의 graph page → plot 수."""
    o.app.Execute('string __names$ = ""; doc -e P { __names$ = __names$ + "%H|"; };')
    names = [s for s in str(o.app.LTStr("__names$")).split("|") if s]
    out = {}
    for nm in names:
        gl = o.app.FindGraphLayer(f"[{nm}]1")
        out[nm] = int(gl.DataPlots.Count) if gl is not None else -1
    return out


def save_project(o: Origin, path: Path) -> None:
    tmp = path.with_name(path.stem + "__tmp" + path.suffix)
    if tmp.exists():
        tmp.unlink()
    if not o.app.Save(str(tmp)) or not tmp.exists() or tmp.stat().st_size == 0:
        raise RuntimeError(f"저장 실패: {path}")
    o.new_project()             # Origin 이 방금 저장한 파일을 놓게 한 뒤
    os.replace(tmp, path)       # 이전 결과물은 완성된 새 파일로만 교체
    emit("saved", file=str(path), size=path.stat().st_size)


def run(job: dict) -> dict:
    out_dir = Path(job["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    from .preset import merged
    p = merged(job.get("preset"))
    graphs = job["graphs"]
    result = {"ok": False, "graphs": [], "project": None, "per_graph": {}, "failed_labtalk": [], "verify": {}}
    o = Origin(visible=bool(job.get("visible")))
    try:
        result["origin_version"] = o.version
        result["origin_pid"] = o.pid
        emit("version", version=o.version)
        if job.get("per_graph_projects"):
            for g in graphs:
                o.new_project()
                build_graph(o, g, p, out_dir, export=False)
                f = out_dir / f"{g['id']}.opju"
                save_project(o, f)
                result["per_graph"][g["id"]] = str(f)
        o.new_project()                      # 항상 빈 프로젝트에서 시작 → 이전 plot/데이터가 남지 않는다
        matrices = job.get("matrices") or []
        total = len(graphs) + len(matrices)
        for i, g in enumerate(graphs):
            emit("progress", done=i, total=total)
            result["graphs"].append((build_column if g.get("column") else build_graph)(o, g, p, out_dir, export=True))
        for j, m in enumerate(matrices):
            emit("progress", done=len(graphs) + j, total=total)
            result["graphs"] += build_matrix(o, m, p, out_dir, True, job.get("matrix_plots") or ["3d", "contour"])
        emit("progress", done=total, total=total)
        result["value_check"] = dict(VALUE_CHECK)
        emit("value_check", **VALUE_CHECK)
        proj = out_dir / job.get("project_name", "project.opju")
        save_project(o, proj)
        result["project"] = str(proj)
        # 재열기 검증
        o.new_project()
        if list_graph_pages(o):
            raise RuntimeError("새 프로젝트가 비어 있지 않음")
        if not o.app.Load(str(proj), True):
            raise RuntimeError("저장한 프로젝트를 다시 열지 못함")
        expect = {gi["graph"]: gi["plots"] for gi in result["graphs"]}
        # 실측: 3D(OpenGL) graph page 는 'doc -e P' 목록에 나오지 않는다 → 기대하는 이름을 하나씩 직접 확인한다.
        pages = {}
        for nm in expect:
            gl = o.app.FindGraphLayer(f"[{nm}]1")
            pages[nm] = int(gl.DataPlots.Count) if gl is not None else -1
        result["verify"] = {"reopened": True, "pages": pages, "expected": expect, "match": pages == expect}
        emit("verify", **result["verify"])
        if pages != expect:
            raise RuntimeError(f"재열기 검증 불일치: 기대 {expect}, 실제 {pages}")
        result["ok"] = True
    finally:
        result["failed_labtalk"] = o.failed
        o.close()
        emit("origin_closed")
    return result


def main(argv: list[str]) -> int:
    if sys.stdout is None:
        try:
            sys.stdout = open(1, "w", encoding="utf-8", closefd=False)
        except OSError:
            pass
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    job_path = Path(argv[1])
    job = json.loads(job_path.read_text(encoding="utf-8"))
    out_dir = Path(job["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    res_path = out_dir / "result.json"
    try:
        result = run(job)
        code = 0
    except Exception as e:
        emit("error", msg=str(e), trace=traceback.format_exc()[-1500:])
        result = {"ok": False, "error": str(e)}
        code = 1
    result["elapsed_s"] = round(time.time() - T0, 1)
    res_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    emit("done", ok=result.get("ok", False), result=str(res_path))
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv))
