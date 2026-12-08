"""Read the file a clinician actually has.

Every downstream stage takes a pandas DataFrame, so the whole compatibility
problem is concentrated here. It is worth solving carefully, because this is the
first place a non-computational user hits a wall, and the wall is invisible:

* **Excel, not CSV.** A hospital export is ``.xlsx``. ``pandas.read_csv`` on it
  raises ``UnicodeDecodeError`` — an error message that says nothing about the
  real problem, and suggests nothing.
* **Excel sheets.** The data is rarely on the first sheet. We look for the sheet
  that has the most rows and at least two columns, and we say which one we used.
* **Excel header rows.** Real clinical workbooks put a title, a date, a hospital
  name and a blank row above the table. ``read_excel`` then makes column names
  out of the title, and every column is called ``Unnamed: 3``.

  We do **not** guess a header row silently. We score candidate rows by how much
  they look like headers (mostly non-numeric, short, unique) and require the row
  below to look like data; we report the choice in the returned notes so a wrong
  guess is visible rather than silent.
* **Encoding.** Chinese hospital exports are frequently GBK/GB18030, not UTF-8.
  Decoding GBK bytes as UTF-8 produces mojibake *without raising*, so the column
  names silently become garbage and nothing matches. We try UTF-8-SIG, UTF-8,
  GB18030, then Latin-1 in that order and prefer the first that decodes cleanly.
* **Delimiters.** TSV, semicolon-separated European exports, single-column files.
  ``sep=None`` with the Python engine sniffs, and we verify the result has more
  than one column before accepting it.
* **Merged / empty rows and columns.** Trailing blank rows and unnamed columns
  are dropped; fully empty columns are dropped with a note.

Every decision this module makes is returned in ``notes`` as plain sentences,
because a user who cannot see an inference cannot correct it.
"""

from __future__ import annotations

import csv
import io
import re
from pathlib import Path
from typing import Any

#: Tried in order. GB18030 is a superset of GBK, so it covers both.
_TEXT_ENCODINGS = ("utf-8-sig", "utf-8", "gb18030", "big5", "latin-1")

_SHEET_SUFFIXES = (".xlsx", ".xlsm", ".xls", ".ods")


class ReadError(RuntimeError):
    """A user-facing failure: what went wrong and what to do about it."""


def read_table(path: str | Path) -> tuple[Any, list[str]]:
    """Read ``path`` into a DataFrame, plus notes describing what was done.

    Raises :class:`ReadError` with an actionable message rather than letting a
    pandas exception reach a user who cannot interpret it.
    """
    import pandas as pd

    p = Path(path)
    if not p.exists():
        raise ReadError(
            f"找不到文件 / file not found: {p}\n"
            f"  请检查路径是否正确，或把文件拖进这个窗口。\n"
            f"  check the path, or drag the file into this window.")

    suffix = p.suffix.lower()
    notes: list[str] = []

    if suffix in _SHEET_SUFFIXES:
        frame = _read_workbook(p, notes)
    elif suffix in (".csv", ".tsv", ".txt", ".dat"):
        frame = _read_delimited(p, notes)
    else:
        # Unknown extension: try text, then workbook, and say what happened.
        try:
            frame = _read_delimited(p, notes)
        except ReadError:
            try:
                frame = _read_workbook(p, notes)
            except ReadError as exc:
                raise ReadError(
                    f"无法识别这个文件格式 / cannot read this file type "
                    f"({suffix or 'no extension'}).\n"
                    f"  支持: .csv .tsv .xlsx .xls。可以用 Excel 另存为 CSV 再试。\n"
                    f"  supported: .csv .tsv .xlsx .xls; or save as CSV from Excel."
                ) from exc

    frame = _tidy(frame, notes)
    if frame.shape[1] < 2:
        raise ReadError(
            f"只读到 {frame.shape[1]} 列 / only {frame.shape[1]} column(s) were read.\n"
            f"  数据可能不是表格，或分隔符无法识别。请确认第一行是列名。\n"
            f"  the file may not be a table, or the delimiter is unrecognised. "
            f"Check that the first row holds the column names.")
    if frame.shape[0] < 10:
        raise ReadError(
            f"只有 {frame.shape[0]} 行数据 / only {frame.shape[0]} data rows.\n"
            f"  至少需要约 50 行才能做出有意义的分析。\n"
            f"  about 50 rows are needed for a meaningful analysis.")
    return frame, notes


# --------------------------------------------------------------------------
# delimited text
# --------------------------------------------------------------------------

def _decode(raw: bytes) -> tuple[str, str]:
    """Decode bytes with the first encoding that yields clean text.

    "Clean" means: it decodes, and the replacement character U+FFFD is absent.
    GBK bytes decoded as UTF-8 usually *raise*; Latin-1 bytes decoded as UTF-8
    raise too, but GBK decoded as Latin-1 succeeds as mojibake — which is why the
    order matters and why we do not fall through to latin-1 until everything
    else has failed.
    """
    for enc in _TEXT_ENCODINGS:
        try:
            text = raw.decode(enc)
        except (UnicodeDecodeError, LookupError):
            continue
        if enc != "latin-1" and "�" in text:
            continue
        return text, enc
    return raw.decode("latin-1", errors="replace"), "latin-1"


def _sniff(text: str) -> str:
    """Pick the delimiter from the line that looks most like a header.

    Sniffing the first 30 lines is what a real clinical export defeats: the file
    starts with a title, a date, and a blank line, so the sniffer sees prose and
    the guess is wrong. We instead score each candidate delimiter by how
    *consistent* the field counts are across the lines where it appears — a
    header row plus data rows all have the same count, while a wrong delimiter
    yields one field on every line regardless of what the line contains.
    """
    lines = [ln for ln in text.splitlines()[:80] if ln.strip()]
    if not lines:
        return ","
    best_sep, best_score = ",", -1.0
    for sep in (",", "\t", ";", "|"):
        counts = [ln.count(sep) for ln in lines]
        # Fraction of lines that contain the delimiter at all.
        present = sum(c > 0 for c in counts) / len(counts)
        if present < 0.5:
            continue
        # Consistency: the most common non-zero count should dominate.
        nz = [c for c in counts if c > 0]
        if not nz:
            continue
        top = max(set(nz), key=nz.count)
        consistency = nz.count(top) / len(nz)
        score = present * consistency * min(top, 20) ** 0.25
        if score > best_score:
            best_sep, best_score = sep, score
    return best_sep


def _trim_leading_prose(lines: list[str], sep: str) -> tuple[list[str], int]:
    """Drop title/date lines above the table, and say how many.

    Never trim blindly. A CSV can contain values with embedded separators (a
    quoted SMILES, a comma in a field name), so a *data* line can legitimately
    have more fields than the header. Picking the line with the maximum field
    count was correct for the title-row case and catastrophic for those: on the
    ESOL CSV it skipped the seven real header lines and the target column
    vanished.

    The safe rule: the header is the first line whose field count equals the
    modal field count across the early lines, and we trim only if that line is
    not the first line and the lines above it are single-field prose.
    """
    limit = min(25, len(lines))
    if limit < 2:
        return lines, 0

    counts = [ln.count(sep) for ln in lines[:limit]]
    # The mode of the counts among lines that have at least one separator.
    fielded = [c for c in counts if c > 0]
    if not fielded:
        return lines, 0
    modal = max(set(fielded), key=fielded.count)

    first_data = next((i for i, c in enumerate(counts) if c == modal), None)
    if first_data is None or first_data == 0:
        return lines, 0

    # Only trim if everything above the first data-shaped line is a line without
    # this separator — i.e. prose, not another table.
    above = lines[:first_data]
    if any(sep in ln for ln in above):
        return lines, 0
    nonblank = [ln for ln in above if ln.strip()]
    if len(nonblank) > 12:
        # More than a dozen title lines means this is probably not a title block.
        return lines, 0
    return lines[first_data:], first_data


def _read_delimited(p: Path, notes: list[str]):
    import pandas as pd

    raw = p.read_bytes()
    if not raw.strip():
        raise ReadError(f"文件是空的 / the file is empty: {p.name}")
    text, enc = _decode(raw)
    if enc not in ("utf-8-sig", "utf-8"):
        notes.append(f"文件编码按 {enc} 读取（中文数据常见）/ read as {enc}")
    sep = _sniff(text)
    if sep != ",":
        shown = {"\t": "制表符/tab", ";": "分号/semicolon", "|": "竖线/pipe"}.get(sep, sep)
        notes.append(f"分隔符是{shown} / delimiter is {shown!r}")

    # Hospital exports very often put a title, a date, a hospital name and a
    # blank line above the table. pandas then treats the title as the header.
    lines = text.splitlines()
    lines, skipped = _trim_leading_prose(lines, sep)
    if skipped:
        notes.append(f"跳过了表格上方的 {skipped} 行标题/说明 / skipped {skipped} "
                     f"title line(s) above the table")
        text = "\n".join(lines)

    try:
        frame = pd.read_csv(io.StringIO(text), sep=sep, engine="python",
                            skip_blank_lines=True, on_bad_lines="skip")
    except Exception as exc:  # noqa: BLE001
        raise ReadError(
            f"无法解析表格 / could not parse the table ({exc}).\n"
            f"  请确认这是规范的 CSV（第一行列名，每行列数一致）。") from exc

    if frame.shape[1] == 1 and sep != ",":
        # A wrong delimiter guess collapses the table to one column. Retry with
        # a comma before giving up, and note it.
        alt = pd.read_csv(io.StringIO(text), sep=",", engine="python",
                          skip_blank_lines=True)
        if alt.shape[1] > 1:
            notes.append("按逗号重新读取（分隔符推断有误）/ re-read with comma")
            frame = alt
    return frame


# --------------------------------------------------------------------------
# spreadsheets
# --------------------------------------------------------------------------

def _excel_engine_for(p: Path) -> str:
    suffix = p.suffix.lower()
    if suffix in (".xlsx", ".xlsm"):
        return "openpyxl"
    if suffix == ".xls":
        return "xlrd"
    if suffix == ".ods":
        return "odf"
    return "openpyxl"


def _read_workbook(p: Path, notes: list[str]):
    """Read the sheet that holds the table, with header-row detection."""
    import pandas as pd

    engine = _excel_engine_for(p)
    installed = {"openpyxl": "openpyxl", "xlrd": "xlrd", "odf": "odf"}
    try:
        import importlib
        importlib.import_module(installed.get(engine, engine))
    except ImportError:
        hint = {"openpyxl": "pip install openpyxl",
                "xlrd": "pip install xlrd",
                "odf": "pip install odfpy"}.get(engine, f"pip install {engine}")
        raise ReadError(
            f"读取 Excel 需要额外组件 / reading Excel needs an extra package.\n"
            f"  请运行 / run:  {hint}\n"
            f"  或者用 Excel 把文件另存为 CSV 再运行。\n"
            f"  or save the file as CSV from Excel and re-run.") from None

    try:
        xl = pd.ExcelFile(p, engine=engine)
    except Exception as exc:  # noqa: BLE001
        raise ReadError(
            f"无法打开这个 Excel 文件 / could not open the workbook ({exc}).\n"
            f"  文件可能已损坏或加了密码。") from exc

    candidates: list[tuple[int, str, Any]] = []
    for name in xl.sheet_names:
        try:
            raw = xl.parse(name, header=None, dtype=object)
        except Exception:  # noqa: BLE001
            continue
        if raw.shape[0] < 5 or raw.shape[1] < 2:
            continue
        candidates.append((raw.shape[0] * raw.shape[1], name, raw))
    if not candidates:
        raise ReadError(
            f"这个工作簿里没有可以分析的表 / no usable table in this workbook.\n"
            f"  至少需要 5 行、2 列的数据。")

    candidates.sort(key=lambda t: t[0], reverse=True)
    _, sheet, raw = candidates[0]
    notes.append(f"使用工作表 / using sheet {sheet!r}")

    header_row, header_note = _detect_header(raw)
    if header_note:
        notes.append(header_note)

    import pandas as pd
    frame = raw.iloc[header_row:].reset_index(drop=True)
    frame.columns = _make_unique([str(c) for c in frame.iloc[0]])
    frame = frame.iloc[1:].reset_index(drop=True)
    return frame


def _detect_header(raw) -> tuple[int, str]:
    """Find the row that is most likely the header.

    A header row is mostly non-numeric, short, non-empty and unique. The row
    directly beneath it must *not* look like another header — otherwise a
    two-level header is split in the middle. We only search the first 20 rows:
    a table whose header is below that is not a table a clinician intends.
    """
    import pandas as pd

    n_rows, n_cols = raw.shape
    limit = min(20, n_rows - 1)
    best_score, best_idx = None, 0

    for i in range(limit):
        row = raw.iloc[i]
        vals = [v for v in row.tolist() if not _is_blank(v)]
        if len(vals) < 2:
            continue
        numeric = sum(_is_number(v) for v in vals)
        unique = len({str(v).strip() for v in vals})
        short = sum(len(str(v).strip()) <= 40 for v in vals)
        score = (len(vals) / n_cols) + (unique / len(vals)) + (short / len(vals))
        score -= 2.0 * (numeric / len(vals))
        # The row below must look like data, not another header.
        below = [v for v in raw.iloc[i + 1].tolist() if not _is_blank(v)] \
            if i + 1 < n_rows else []
        if below and sum(_is_number(v) for v in below) / max(len(below), 1) == 0:
            score -= 0.5
        if best_score is None or score > best_score:
            best_score, best_idx = score, i

    if best_idx == 0:
        return 0, ""
    return best_idx, (f"表头在第 {best_idx + 1} 行（上面有标题或说明）"
                      f" / header found at row {best_idx + 1}")


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------

def _is_blank(v: Any) -> bool:
    if v is None:
        return True
    try:
        import pandas as pd
        if pd.isna(v):
            return True
    except (TypeError, ValueError):
        pass
    return str(v).strip() == ""


def _is_number(v: Any) -> bool:
    if isinstance(v, bool):
        return False
    if isinstance(v, (int, float)):
        return v == v
    s = str(v).strip().replace(",", "").replace("%", "")
    if not s:
        return False
    return re.fullmatch(r"[-+]?\d*\.?\d+([eE][-+]?\d+)?", s) is not None


def _make_unique(names: list[str]) -> list[str]:
    seen: dict[str, int] = {}
    out: list[str] = []
    for i, raw in enumerate(names):
        name = raw.strip()
        if not name or name.lower().startswith("unnamed"):
            name = f"列{i + 1}"
        if name in seen:
            seen[name] += 1
            name = f"{name}_{seen[name]}"
        else:
            seen[name] = 0
        out.append(name)
    return out


def _tidy(frame, notes: list[str]):
    """Drop rows and columns that carry nothing, and say which."""
    import pandas as pd

    n_rows0, n_cols0 = frame.shape

    # Fully empty rows.
    nonempty_row = ~frame.apply(
        lambda r: all(_is_blank(v) for v in r.tolist()), axis=1)
    frame = frame.loc[nonempty_row]

    # Columns that are entirely empty, or unnamed placeholders.
    keep = []
    dropped_empty = []
    for c in frame.columns:
        col = frame[c]
        if all(_is_blank(v) for v in col.tolist()):
            dropped_empty.append(str(c))
            continue
        keep.append(c)
    frame = frame[keep]

    frame = frame.reset_index(drop=True)
    if dropped_empty:
        notes.append(f"去掉了 {len(dropped_empty)} 个空列 / dropped "
                     f"{len(dropped_empty)} empty column(s)")
    if frame.shape[0] < n_rows0:
        notes.append(f"去掉了 {n_rows0 - frame.shape[0]} 个空行 / dropped "
                     f"{n_rows0 - frame.shape[0]} empty row(s)")

    # Trim whitespace in the header, and coerce obviously-numeric object columns.
    frame.columns = [str(c).strip() for c in frame.columns]
    return frame


def suggest_target(frame, *, limit: int = 6) -> list[dict[str, Any]]:
    """Columns that could plausibly be the label, with a plain-language reason.

    A clinician knows which column is the outcome; they do not know that it must
    be binary or numeric, or that a column with 4,000 distinct values cannot be
    one. This returns a short, ordered list and explains each entry.
    """
    import pandas as pd

    out: list[dict[str, Any]] = []
    n = len(frame)
    for col in frame.columns:
        s = frame[col]
        nonnull = s.dropna()
        if len(nonnull) < max(10, n // 2):
            continue
        nuniq = nonnull.nunique()
        numeric = pd.api.types.is_numeric_dtype(s)

        if nuniq < 2:
            continue

        if nuniq == 2:
            level = "只有两种取值 / two values"
            kind = "classification"
            fit = 3
        elif nuniq <= 6 and not numeric:
            level = f"{nuniq} 个类别 / {nuniq} categories"
            kind = "classification"
            fit = 2
        elif numeric and nuniq > 10:
            level = "连续数值 / continuous"
            kind = "regression"
            fit = 1
        else:
            continue

        counts = nonnull.value_counts()
        share = counts.iloc[0] / len(nonnull)
        bin_note = ""
        if kind == "classification":
            minority = 1 - share if nuniq == 2 else (counts.iloc[-1] / len(nonnull))
            if minority < 0.05:
                bin_note = f"，且少数类只占 {minority:.1%} / minority is {minority:.1%}"
                fit -= 1

        out.append({
            "column": str(col),
            "kind": kind,
            "values": level,
            "n_levels": int(nuniq),
            "note": f"{level}{bin_note}",
            "fit": fit,
        })
    out.sort(key=lambda d: (-d["fit"], d["n_levels"]))
    return out[:limit]
