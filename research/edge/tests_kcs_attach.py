"""Checks for kcs_attach (A11, T1a-korea) on synthetic bytes only. Run: python -m research.edge.tests_kcs_attach

1. para_text(): UTF-16LE text with an 8-unit inline control, a tab and a line break decodes to the visible text.
2. section_paragraphs(): walks records, keeps only HWPTAG_PARA_TEXT, handles the extended (0xFFF) size field.
3. hwpx_text(): paragraphs of the OWPML sections in section order.
4. The HWP line layout (one table cell per line) is parsed by production's supply.kcs_table() unchanged: a synthetic
   1-20 day release gives the partial row (semis level and YoY, total level and YoY, working days).
5. kcs_backfill(): replaces a NO_PDF placeholder, keeps an existing parsed text, logs a missing board row.
"""
from __future__ import annotations

import io
import json
import struct
import tempfile
import zipfile
from pathlib import Path

from . import kcs_attach as A
from . import supply as S


def _u16(s: str) -> list[int]:
    return list(struct.unpack(f"<{len(s.encode('utf-16-le')) // 2}H", s.encode("utf-16-le")))


def _para(units: list[int]) -> bytes:
    return struct.pack(f"<{len(units)}H", *units)


def _rec(tag: int, payload: bytes, extended: bool = False) -> bytes:
    if extended or len(payload) >= 0xFFF:
        return struct.pack("<I", tag | (0xFFF << 20)) + struct.pack("<I", len(payload)) + payload
    return struct.pack("<I", tag | (len(payload) << 20)) + payload


def test_para_text():
    units = _u16("반도체") + [9] + [0] * 7 + _u16("7,267") + [11, 1, 2, 3, 4, 5, 6, 11] + _u16("x") + [13]
    assert A.para_text(_para(units)) == "반도체 7,267x", A.para_text(_para(units))


def test_section_records():
    p1 = _para(_u16("수출입 현황"))
    p2 = _para(_u16("반도체"))
    other = b"\x00" * 10
    d = _rec(66, other) + _rec(A.HWPTAG_PARA_TEXT, p1) + _rec(68, other) + _rec(A.HWPTAG_PARA_TEXT, p2, extended=True)
    assert A.section_paragraphs(d) == ["수출입 현황", "반도체"]
    assert A.section_paragraphs(d + b"\x01\x02") == ["수출입 현황", "반도체"]      # trailing garbage ignored


def _hwpx(sections: list[list[str]]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("mimetype", "application/hwp+zip")
        for i, paras in enumerate(sections):
            body = "".join(f'<hp:p id="{j}"><hp:run><hp:t>{t}</hp:t></hp:run></hp:p>' for j, t in enumerate(paras))
            z.writestr(f"Contents/section{i}.xml", f'<?xml version="1.0"?><hs:sec>{body}</hs:sec>')
    return buf.getvalue()


def test_hwpx_text():
    b = _hwpx([["A", "B"], ["C"]])
    assert A.hwpx_text(b) == "A\nB\nC"


RELEASE_LINES = [
    "보도자료", "’25년 5월 1일 ~ 5월 20일 수출입 현황", "< 요 약 >",
    "수출은 320억 달러로 전년동기대비 △2.4% 감소, 수입은 322억 달러로 전년동기대비 △2.5% 감소했으며,",
    "※조업일수[(’24)12.5일,(’25)12.5일]고려 시 일평균수출액 △2.4% 감소",
    "ㅇ (주요품목) 전년동기대비 반도체(17.3%) 등 증가", "- 반도체 수출 비중은 22.7%로 3.8%p 증가",
    "□ 주요품목", "주요품목", "금액", "증감률", "반도체", "7,267", "17.3", "원유", "4,820", "△9.5",
]


def test_production_parser_reads_hwp_layout():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "kcs" / "txt").mkdir(parents=True)
        row = "192 정보데이터 ’25년 5월 1일 ~ 5월 20일 수출입 현황 담당자 2025.05.21 4946"
        (root / "kcs" / "txt" / "20250521_10139956.txt").write_text(
            f"# {row}\n# file x.hwp\n# fetched 2026-12-11T21:25:41Z\n" + "\n".join(RELEASE_LINES), encoding="utf-8")
        raw, kd = S.RAW, S.KCS_DIR
        try:
            S.RAW, S.KCS_DIR = root, root / "kcs"
            t = S.kcs_table(refresh=True)
        finally:
            S.RAW, S.KCS_DIR = raw, kd
        p = t["partial"]
        assert len(p) == 1, p
        r = p.iloc[0]
        assert (r["month"], int(r["end_day"]), r["semis"], r["semis_yoy"]) == ("2025-05", 20, 7267.0, 17.3), r
        assert (r["total"], r["total_yoy"], r["wd_cy"], r["wd_ly"]) == (32000.0, -2.4, 12.5, 12.5), r


def test_backfill():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        att, kcs = root / "att", root / "kcs"
        att.mkdir()
        (kcs / "txt").mkdir(parents=True)
        (att / "20250521_1.hwpx").write_bytes(_hwpx([RELEASE_LINES]))
        (att / "20250521_1.hwpx.meta.json").write_text(json.dumps({"row": "’25년 5월 1일 ~ 5월 20일 수출입 현황",
                                                                   "title": "a.hwpx", "fetched_utc": "T"}))
        (kcs / "txt" / "20250521_1.txt").write_text("NO_PDF placeholder", encoding="utf-8")
        (att / "20250611_2.hwpx").write_bytes(_hwpx([["x"]]))
        (att / "20250611_2.hwpx.meta.json").write_text(json.dumps({"row": "r2"}))
        (kcs / "txt" / "20250611_2.txt").write_text("# r2\nparsed pdf text", encoding="utf-8")
        (att / "20250616_3.hwpx").write_bytes(_hwpx([["y"]]))
        log = {x["tag"]: x["status"] for x in A.kcs_backfill(att, kcs)}
        assert log == {"20250521_1": "written", "20250611_2": "kept_existing_text", "20250616_3": "no_board_row"}, log
        t = (kcs / "txt" / "20250521_1.txt").read_text(encoding="utf-8")
        assert t.startswith("# ’25년 5월 1일 ~ 5월 20일 수출입 현황\n# file a.hwpx\n# fetched T\n") and "7,267" in t
        assert (kcs / "txt" / "20250611_2.txt").read_text(encoding="utf-8").endswith("parsed pdf text")


def test_dispatch_by_content():
    """The reader follows the bytes, not the name (KCS posted an HWP 5.0 file titled '.hwpx')."""
    with tempfile.TemporaryDirectory() as td:
        z = Path(td) / "x.hwp"                       # zip content under an .hwp name -> HWPX reader
        z.write_bytes(_hwpx([["A"]]))
        assert A.attachment_text(z) == "A"
        o = Path(td) / "y.hwpx"                      # OLE content under an .hwpx name -> HWP reader
        o.write_bytes(A.OLE_MAGIC + b"\0" * 504)
        called = {}
        orig = A.hwp_text
        A.hwp_text = lambda b: called.setdefault("n", len(b)) and "ole"
        try:
            assert A.attachment_text(o) == "ole" and called["n"] == 512
        finally:
            A.hwp_text = orig


if __name__ == "__main__":
    fns = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for f in fns:
        f()
        print("ok", f.__name__)
    print(f"{len(fns)} tests passed")
