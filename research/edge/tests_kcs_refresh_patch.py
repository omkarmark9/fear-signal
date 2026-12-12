"""Offline check of supply.kcs_refresh after impl/a11_supply_kcs_refresh.patch (A11, T1a-korea). No network: supply._get
is replaced by a stub serving a synthetic board list, detail pages and attachments; KCS_DIR is a temporary folder.
Run: python -m research.edge.tests_kcs_refresh_patch   (prints 'skipped' on an unpatched supply.py)

1. A release with only an .hwpx attachment is saved under KCS_DIR/hwpx/ and its text is written to txt/<tag>.txt.
2. A release with only an .hwp attachment is not mistaken for .hwpx and is read by content (here a zip, as KCS has
   posted files whose name and content disagree).
3. A release with a PDF keeps the PDF path (saved under pdf/), as before the patch.
4. A release with no PDF/HWP/HWPX attachment is skipped.
"""
from __future__ import annotations

import inspect
import tempfile
from pathlib import Path

import pandas as pd

from . import supply as S
from .tests_kcs_attach import _hwpx

ROWS = {  # nttSn -> (board date, attachment title, attachment bytes)
    "9001": ("2026.12.11", "2026년 12월 1일~10일 수출입 현황.hwpx", _hwpx([["반도체 수출 100.0억 달러"]])),
    "9002": ("2026.12.01", "2026년 11월 수출입 현황(잠정).hwp", _hwpx([["반도체 수출 200.0억 달러"]])),
    "9003": ("2026.11.21", "2026년 11월 1일~20일 수출입 현황.pdf", b"%PDF-1.4 synthetic"),
    "9004": ("2026.11.11", "2026년 11월 1일~10일 수출입 현황.xlsx", b"PK not used"),
}


def _stub_get(url, *, params=None, data=None, headers=None, timeout=25, tries=3, pause=2.0, binary=False):
    if url.endswith("selectNttList.do"):
        return "<table>" + "".join(
            f'<tr><td><a data-id="{sn}" data-url="u{sn}">수출입 현황 {d}</a></td><td>{d}</td></tr>'
            for sn, (d, _, _) in ROWS.items()) + "</table>"
    if url.endswith("selectNttInfo.do"):
        sn = data["nttSn"]
        return f'<a href="/common/nttFileDownload.do?fileKey=ab{sn}" title="{ROWS[sn][1]}">file</a>'
    if url.endswith("nttFileDownload.do"):
        return ROWS[params["fileKey"][2:]][2]
    raise AssertionError(url)


def _patched() -> bool:
    return "kcs_attach.attachment_text" in inspect.getsource(S.kcs_refresh)


def test_refresh_saves_hancom_attachments():
    if not _patched():
        print("skipped: supply.kcs_refresh is not patched")
        return
    old_get, old_dir = S._get, S.KCS_DIR
    with tempfile.TemporaryDirectory() as td:
        try:
            S._get, S.KCS_DIR = _stub_get, Path(td) / "kcs"
            (S.KCS_DIR / "txt").mkdir(parents=True)
            got = S.kcs_refresh(pd.Timestamp("2026-12-11"), "force")
            txt = {p.name: p.read_text(encoding="utf-8") for p in (S.KCS_DIR / "txt").glob("*.txt")}
            assert (S.KCS_DIR / "hwpx" / "20261211_9001.hwpx").exists()
            assert "반도체 수출 100.0억 달러" in txt["20261211_9001.txt"]
            assert (S.KCS_DIR / "hwp" / "20261201_9002.hwp").exists()
            assert not (S.KCS_DIR / "hwpx" / "20261201_9002.hwpx").exists()
            assert "반도체 수출 200.0억 달러" in txt["20261201_9002.txt"]
            assert (S.KCS_DIR / "pdf" / "20261121_9003.pdf").exists()
            assert not list(S.KCS_DIR.glob("*/20261111_9004*"))
            assert "20261211_9001" in got and "20261201_9002" in got and "20261111_9004" not in got
        finally:
            S._get, S.KCS_DIR = old_get, old_dir


if __name__ == "__main__":
    fns = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for f in fns:
        f()
        print("ok", f.__name__)
    print(f"{len(fns)} tests passed")
