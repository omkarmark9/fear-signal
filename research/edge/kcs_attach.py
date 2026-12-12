"""Text from Korea Customs Service release attachments in Hancom formats (A11, track T1a-korea).

Production's KCS reader (supply.kcs_refresh) keeps only PDF attachments; the releases of 2022-08..2025-06 carry only
an HWP (HWP 5.0) file and were cached as NO_PDF placeholders, so the Korea nowcast had 15-16 past errors. This module
turns an HWP / HWPX attachment into the same plain text that supply.kcs_table() parses (it reads table cells line by
line: the regexes use \\s+, which also matches newlines), with no Hancom software:

* .hwp  = OLE compound file (olefile, pure Python, BSD). Streams BodyText/Section<N>; raw-deflate compressed when
          bit 0 of the FileHeader flags is set; password-protected files (bit 1) are refused. Each stream is a
          sequence of records: 32-bit header, tag = h & 0x3FF, size = (h >> 20) & 0xFFF (0xFFF -> the next 32 bits
          hold the size). HWPTAG_PARA_TEXT (tag 67) holds the paragraph text in UTF-16LE; control characters below
          32 are either single code units (0, 10, 13, 24-31) or inline/extended controls that occupy 8 code units
          (tab = 9 is kept as a space). Table cells come out as separate paragraphs in reading order.
* .hwpx = zip of OWPML XML; paragraphs <hp:p>, text runs <hp:t>.

Dependency: olefile (only for .hwp; imported lazily). Tests on synthetic bytes: tests_kcs_attach.py.

kcs_backfill() writes texts for downloaded attachments into supply.KCS_DIR/txt with production's header convention
('# <board row>', '# file <title>', '# fetched <utc>'), replacing NO_PDF placeholders only (never a parsed PDF text).
backfill() / `python -m research.edge.kcs_attach --backfill DIR` (A11) is the offline loader: it installs the fetched
attachments into the cache (hwp/, hwpx/; existing files kept), runs kcs_backfill and rebuilds supply.kcs_table.
A11 (D-T1a) merges it as code only: it has not been run on production's data, and the extended history stays out of
production's cache until a pre-registered comparison (K on the extended error pool vs the current pool, with an
interval-widening candidate) decides. In production this module is used only by kcs_refresh, for a release without a
PDF.
"""
from __future__ import annotations

import io
import json
import re
import struct
import zipfile
import zlib
from pathlib import Path

HWPTAG_PARA_TEXT = 67
OLE_MAGIC = bytes.fromhex("d0cf11e0a1b11ae1")
CHAR1 = frozenset({0, 10, 13, 24, 25, 26, 27, 28, 29, 30, 31})   # single-unit controls; other codes < 32 take 8 units


def para_text(data: bytes) -> str:
    """Decode one HWPTAG_PARA_TEXT payload (UTF-16LE with HWP control codes) to plain text."""
    n = len(data) // 2
    w = struct.unpack(f"<{n}H", data[: 2 * n])
    keep, i = [], 0
    while i < n:
        c = w[i]
        if c < 32:
            if c == 9:
                keep.append(32)
            i += 1 if c in CHAR1 else 8
            continue
        keep.append(c)
        i += 1
    return struct.pack(f"<{len(keep)}H", *keep).decode("utf-16-le", errors="replace")


def section_paragraphs(d: bytes) -> list[str]:
    """Paragraph texts of one decompressed BodyText section stream (record walk)."""
    out, pos = [], 0
    while pos + 4 <= len(d):
        h = struct.unpack("<I", d[pos:pos + 4])[0]
        tag, size = h & 0x3FF, (h >> 20) & 0xFFF
        pos += 4
        if size == 0xFFF:
            if pos + 4 > len(d):
                break
            size = struct.unpack("<I", d[pos:pos + 4])[0]
            pos += 4
        if tag == HWPTAG_PARA_TEXT:
            t = para_text(d[pos:pos + size]).strip()
            if t:
                out.append(t)
        pos += size
    return out


def hwp_text(b: bytes) -> str:
    """Plain text of an HWP 5.0 file (bytes)."""
    import olefile                                           # lazy: only .hwp needs it

    ole = olefile.OleFileIO(io.BytesIO(b))
    hdr = ole.openstream("FileHeader").read()
    flags = struct.unpack("<I", hdr[36:40])[0]
    if flags & 2:
        raise ValueError("password-protected HWP")
    secs = sorted([e for e in ole.listdir() if e[0] == "BodyText"], key=lambda e: int(re.findall(r"\d+", e[1])[0]))
    lines = []
    for e in secs:
        d = ole.openstream(e).read()
        if flags & 1:
            d = zlib.decompress(d, -15)
        lines += section_paragraphs(d)
    return "\n".join(lines)


def hwpx_text(b: bytes) -> str:
    """Plain text of an HWPX (OWPML zip) file (bytes)."""
    z = zipfile.ZipFile(io.BytesIO(b))
    names = sorted([n for n in z.namelist() if re.match(r"Contents/section\d+\.xml$", n)],
                   key=lambda n: int(re.findall(r"\d+", n)[0]))
    lines = []
    for n in names:
        x = z.read(n).decode("utf-8", "replace")
        for p in re.findall(r"<hp:p\b.*?</hp:p>", x, flags=re.S):
            t = "".join(re.findall(r"<hp:t\b[^>]*>(.*?)</hp:t>", p, flags=re.S))
            t = re.sub(r"<[^>]+>", "", t).strip()
            if t:
                lines.append(t)
    return "\n".join(lines)


def attachment_text(path: Path) -> str:
    """Plain text of a Hancom attachment, by content: an OLE compound file is HWP 5.0 and a zip is HWPX, whatever the
    file name says (KCS posted the 2022-08 확정치 as '.hwpx' with HWP 5.0 content); else by extension."""
    p = Path(path)
    b = p.read_bytes()
    if b[:8] == OLE_MAGIC or (p.suffix.lower() == ".hwp" and b[:2] != b"PK"):
        return hwp_text(b)
    if b[:2] == b"PK" or p.suffix.lower() == ".hwpx":
        return hwpx_text(b)
    raise ValueError(f"not a Hancom attachment: {p.name}")


def kcs_backfill(att_dir: Path, kcs_dir: Path, rows: dict | None = None) -> list[dict]:
    """Write <kcs_dir>/txt/<tag>.txt for every <att_dir>/<tag>.hwp|.hwpx whose cached text is missing or a NO_PDF
    placeholder. <tag> = YYYYMMDD_<nttSn> as in production. The header row comes from <att>.meta.json ('row',
    'title', 'fetched_utc') or `rows` (nttSn -> board row). Returns one log record per attachment."""
    att_dir, kcs_dir = Path(att_dir), Path(kcs_dir)
    (kcs_dir / "txt").mkdir(parents=True, exist_ok=True)
    log = []
    for fp in sorted(att_dir.iterdir()):
        if fp.suffix.lower() not in (".hwp", ".hwpx"):
            continue
        tag = fp.stem
        dst = kcs_dir / "txt" / f"{tag}.txt"
        old = dst.read_text(encoding="utf-8", errors="replace") if dst.exists() else ""
        if old and not old.startswith("NO_PDF"):
            log.append(dict(tag=tag, status="kept_existing_text"))
            continue
        mp = Path(str(fp) + ".meta.json")
        meta = json.loads(mp.read_text()) if mp.exists() else {}
        row = meta.get("row") or (rows or {}).get(tag.split("_", 1)[-1], "")
        if not row:
            log.append(dict(tag=tag, status="no_board_row"))
            continue
        try:
            txt = attachment_text(fp)
        except Exception as e:  # noqa: BLE001 - record and continue
            log.append(dict(tag=tag, status="parse_failed", error=f"{type(e).__name__}: {e}"))
            continue
        dst.write_text(f"# {row}\n# file {meta.get('title', fp.name)}\n# fetched {meta.get('fetched_utc', '')}\n" + txt,
                       encoding="utf-8")
        log.append(dict(tag=tag, status="written", n_chars=len(txt)))
    return log


def install_attachments(att_dir: Path, kcs_dir: Path) -> list[dict]:
    """Copy every <att_dir>/<tag>.hwp|.hwpx (and its .meta.json) into <kcs_dir>/hwp|hwpx/ unless a file of that name
    is already there (production's own downloads are never overwritten). The folder follows the file name, as
    supply.kcs_refresh stores them. Returns one record per attachment."""
    import shutil
    att_dir, kcs_dir = Path(att_dir), Path(kcs_dir)
    out = []
    for fp in sorted(att_dir.iterdir()):
        ext = fp.suffix.lower()
        if ext not in (".hwp", ".hwpx"):
            continue
        dst = kcs_dir / ext[1:] / fp.name
        if dst.exists():
            out.append(dict(tag=fp.stem, file=f"{ext[1:]}/{fp.name}", status="kept_existing_file"))
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(fp, dst)
        mp = Path(str(fp) + ".meta.json")
        if mp.exists():
            shutil.copy2(mp, Path(str(dst) + ".meta.json"))
        out.append(dict(tag=fp.stem, file=f"{ext[1:]}/{fp.name}", status="copied"))
    return out


def backfill(att_dir: Path, kcs_dir: Path | None = None) -> dict:
    """Offline backfill (A11, T1a data path; no network): install the fetched attachments into production's KCS cache
    (supply.KCS_DIR unless kcs_dir is given), write their texts where the cache holds only a NO_PDF placeholder or
    nothing (kcs_backfill: a parsed text is never replaced; the header row comes from the attachment's .meta.json,
    else from the cache's own board list list.json), then rebuild supply.kcs_table(refresh=True). Returns the logs
    and the table's row counts before and after."""
    from . import supply as S
    kcs_dir = Path(kcs_dir) if kcs_dir is not None else S.KCS_DIR
    old_dir = S.KCS_DIR
    try:
        S.KCS_DIR = kcs_dir
        before = {k: int(len(v)) for k, v in S.kcs_table(refresh=True).items()}
        lst = kcs_dir / "list.json"           # production's board list: the header row when a .meta.json has none
        rows = {sn: it.get("row", "") for sn, it in json.loads(lst.read_text()).items()} if lst.exists() else {}
        inst = install_attachments(att_dir, kcs_dir)
        log = kcs_backfill(att_dir, kcs_dir, rows)
        after = {k: int(len(v)) for k, v in S.kcs_table(refresh=True).items()}
    finally:
        S.KCS_DIR = old_dir
    st = {}
    for x in log:
        st[x["status"]] = st.get(x["status"], 0) + 1
    return {"kcs_dir": str(kcs_dir), "att_dir": str(att_dir), "rows_before": before, "rows_after": after,
            "texts": st, "files": {s: sum(1 for x in inst if x["status"] == s) for s in ("copied", "kept_existing_file")},
            "log": log}


def main(argv=None) -> int:
    """python -m research.edge.kcs_attach --backfill DIR [--kcs-dir KCS_DIR] [--json OUT]: DIR holds <tag>.hwp|.hwpx
    files (tag = YYYYMMDD_<nttSn>) with <file>.meta.json ('row', 'title', 'fetched_utc'), as fetched by track T1a."""
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--backfill", required=True, help="folder of fetched KCS attachments")
    ap.add_argument("--kcs-dir", default=None, help="KCS cache folder (default: supply.KCS_DIR)")
    ap.add_argument("--json", default=None, help="write the full log here")
    a = ap.parse_args(argv)
    res = backfill(Path(a.backfill), Path(a.kcs_dir) if a.kcs_dir else None)
    if a.json:
        Path(a.json).write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "log"}, ensure_ascii=False))
    bad = [x for x in res["log"] if x["status"] in ("parse_failed", "no_board_row")]
    for x in bad:
        print("WARN", x)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
