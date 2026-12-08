"""The beginner path: a clinician's file must open, and the report must be honest.

These tests use files shaped like real hospital exports, not tidy CSVs: a GBK
encoding, title lines above the table, a cover worksheet, a header on the fifth
row. Every one of those broke ``pandas.read_csv`` and every one of them is
something a clinician will hand you.

The report tests assert *wording*, because the failure mode here is not a crash
— it is a sentence that a doctor reads and acts on wrongly.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rsi_bio.core.plain import STRINGS, explain_veto, missing_keys, t
from rsi_bio.core.readers import ReadError, read_table, suggest_target


# --------------------------------------------------------------------------
# Reading real-shaped files
# --------------------------------------------------------------------------

def _clinical_frame(n: int = 300, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    age = rng.integers(35, 85, n)
    size = rng.normal(3.0, 1.2, n).round(1)
    grade = rng.choice(["I", "II", "III"], n)
    risk = 0.06 * (age - 55) / 10 + 0.5 * (size - 3) + rng.normal(0, 0.5, n)
    return pd.DataFrame({
        "住院号": [f"H{100000 + i}" for i in range(n)],
        "年龄": age, "肿瘤大小": size, "分级": grade,
        "是否复发": (risk > 0.8).astype(int),
    })


def test_gbk_file_with_title_lines_is_read(tmp_path):
    df = _clinical_frame()
    lines = ["某某医院 乳腺外科 随访数据", "导出日期 2026-11-30", ""]
    lines.append(",".join(df.columns))
    lines += [",".join(str(v) for v in row) for row in df.to_numpy()]
    p = tmp_path / "gbk.csv"
    p.write_bytes("\n".join(lines).encode("gb18030"))

    frame, notes = read_table(p)
    assert list(frame.columns) == list(df.columns)
    assert len(frame) == len(df)
    assert any("gb18030" in n for n in notes)
    assert any("标题" in n or "title" in n for n in notes)


def test_utf8_file_is_unchanged(tmp_path):
    df = _clinical_frame(80)
    p = tmp_path / "plain.csv"
    df.to_csv(p, index=False, encoding="utf-8")
    frame, _ = read_table(p)
    assert list(frame.columns) == list(df.columns)


def test_semicolon_delimited_file(tmp_path):
    df = _clinical_frame(80)
    p = tmp_path / "semi.csv"
    df.to_csv(p, index=False, sep=";")
    frame, notes = read_table(p)
    assert frame.shape[1] == df.shape[1]
    assert any("分号" in n or "semicolon" in n for n in notes)


def test_excel_with_cover_sheet_and_header_on_row_five(tmp_path):
    openpyxl = pytest.importorskip("openpyxl")
    from openpyxl import Workbook

    df = _clinical_frame(200)
    wb = Workbook()
    cover = wb.active
    cover.title = "说明"
    cover["A1"] = "研究说明"

    ws = wb.create_sheet("患者数据")
    ws["A1"] = "某某医院 肿瘤内科"
    ws["A2"] = "数据提取日期 2026-12-01"
    for j, c in enumerate(df.columns, 1):
        ws.cell(row=5, column=j, value=c)
    for i, row in enumerate(df.itertuples(index=False), 6):
        for j, v in enumerate(row, 1):
            ws.cell(row=i, column=j, value=v)
    p = tmp_path / "trial.xlsx"
    wb.save(p)

    frame, notes = read_table(p)
    assert list(frame.columns) == list(df.columns)
    assert len(frame) == len(df)
    assert any("患者数据" in n for n in notes)
    assert any("第 5 行" in n for n in notes)


def test_empty_columns_and_rows_are_dropped_and_reported(tmp_path):
    df = _clinical_frame(80)
    df["备注"] = None
    p = tmp_path / "blanks.csv"
    df.to_csv(p, index=False)
    with p.open("a") as fh:
        fh.write("\n\n")
    frame, notes = read_table(p)
    assert "备注" not in frame.columns
    assert any("空列" in n or "empty column" in n for n in notes)


def test_a_file_with_too_few_rows_is_refused_with_a_human_message(tmp_path):
    p = tmp_path / "tiny.csv"
    pd.DataFrame({"a": range(5), "label": [0, 1, 0, 1, 0]}).to_csv(p, index=False)
    with pytest.raises(ReadError) as exc:
        read_table(p)
    assert "行" in str(exc.value)


def test_a_missing_file_says_which_path(tmp_path):
    with pytest.raises(ReadError) as exc:
        read_table(tmp_path / "nope.csv")
    assert "nope.csv" in str(exc.value)


# --------------------------------------------------------------------------
# Outcome suggestions
# --------------------------------------------------------------------------

def test_target_suggestions_rank_binary_columns_first():
    df = _clinical_frame(200)
    cands = suggest_target(df)
    assert cands[0]["column"] == "是否复发"
    assert cands[0]["kind"] == "classification"
    # The identifier has 200 distinct values and must not be offered as an outcome.
    assert all(c["column"] != "住院号" for c in cands)


def test_target_suggestions_explain_the_imbalance():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"y": [1] * 8 + [0] * 192, "x": rng.normal(size=200)})
    cands = suggest_target(df)
    assert any("少数类" in c["note"] or "minority" in c["note"] for c in cands)


# --------------------------------------------------------------------------
# Language completeness
# --------------------------------------------------------------------------

def test_every_string_exists_in_every_language():
    gaps = missing_keys()
    assert gaps == {"zh": [], "en": []}, gaps


def test_every_placeholder_is_a_real_field():
    """``{rows}`` is fine; ``{rwo}`` is a rendering crash waiting for a user.

    The set of placeholders must be identical in both languages, so a translation
    cannot silently drop a field the caller passes (which would render the value
    nowhere) or invent one (which would raise at format time).
    """
    import re

    pattern = re.compile(r"\{([a-z_]+)\}")
    for key, entry in STRINGS.items():
        if "zh" not in entry or "en" not in entry:
            continue
        zh = set(pattern.findall(entry["zh"]))
        en = set(pattern.findall(entry["en"]))
        assert zh == en, (key, zh, en)


def test_chinese_and_english_are_both_renderable():
    assert "已读取 5 行" in t("data_summary", "zh", rows=5, cols=3)
    assert "Read 5 rows" in t("data_summary", "en", rows=5, cols=3)


# --------------------------------------------------------------------------
# Vetoes explained to a clinician
# --------------------------------------------------------------------------

def test_restated_column_veto_names_the_column_in_chinese():
    msg = explain_veto("label_restatement", "technical text",
                       {"columns": {"clinical_significance": {}}}, "zh")
    assert "clinical_significance" in msg
    assert "答案" in msg


def test_perfect_score_veto_gives_the_number_not_the_jargon():
    msg = explain_veto("perfect_score", "technical", {"score": 1.0}, "zh")
    assert "1.000" in msg
    assert "重复行" in msg


def test_effective_n_veto_gives_advice_not_a_p_value():
    msg = explain_veto("effective_n", "technical", {"n_test": 20}, "en")
    assert "20" in msg
    assert "sample size" in msg


# --------------------------------------------------------------------------
# End-to-end: the number and the wording must agree
# --------------------------------------------------------------------------

def test_end_to_end_produces_both_reports_and_honest_wording(tmp_path):
    from rsi_bio.beginner import Plan, run

    df = _clinical_frame(400, seed=3)
    p = tmp_path / "cohort.csv"
    df.to_csv(p, index=False)

    plan = Plan(data=p, target="是否复发", lang="zh", generations=4,
                run_dir=tmp_path / "run")
    out = run(plan)

    assert out["summary_md"].endswith("总结.md")
    assert out["report_html"].endswith("报告.html")
    md = (tmp_path / "run" / "总结.md").read_text(encoding="utf-8")
    html_text = (tmp_path / "run" / "报告.html").read_text(encoding="utf-8")

    # The conclusion must be present and must not be an empty promise.
    assert "## 结论" in md
    assert len(md) > 400
    assert html_text.lstrip().startswith("<!doctype")
    assert "http://" not in html_text and "https://" not in html_text, \
        "the HTML report must be self-contained"

    # No untranslated technical blocker in the plain report.
    assert "identity_blinding" not in md
    assert "tier_drift" not in md


def test_blocked_result_leads_with_the_veto(tmp_path):
    """The banner is the first thing after the title, before any score."""
    from rsi_bio.beginner import Plan, run

    rng = np.random.default_rng(0)
    n = 400
    verdict = np.array(["benign"] * (n // 2) + ["pathogenic"] * (n // 2))
    df = pd.DataFrame({
        "结论文字": verdict,
        "测量值": rng.normal(size=n),
        "标签": (verdict == "pathogenic").astype(int),
    })
    p = tmp_path / "leaky.csv"
    df.to_csv(p, index=False)

    plan = Plan(data=p, target="标签", lang="zh", generations=2,
                run_dir=tmp_path / "run")
    out = run(plan)
    assert out["blocked"]

    md = (tmp_path / "run" / "总结.md").read_text(encoding="utf-8")
    banner_at = md.index("不能直接使用")
    score_at = md.index("## 主要结果")
    assert banner_at < score_at, "the banner must precede the score"
    assert "结论文字" in md, "the veto must name the offending column in plain language"


def test_comma_inside_a_field_does_not_make_the_reader_skip_the_header(tmp_path):
    """A CSV whose data rows have more delimiters than its header must not be
    trimmed. The ESOL dataset has quoted compounds containing commas; an earlier
    version picked the maximum field count, treated real header lines as titles,
    and the target column disappeared."""
    p = tmp_path / "quoted.csv"
    p.write_text(
        'Compound ID,measured value,smiles\n'
        '"2,2,4,6,6\'-PCB",-6.545,ClC1=CC=C(C=C1)C1=CC=CC=C1\n'
        '"1,2-xylene",-2.9,Cc1ccccc1C\n'
        + "\n".join(f'"a,{i}",{i}.5,C' for i in range(60)) + "\n",
        encoding="utf-8")
    frame, notes = read_table(p)
    assert list(frame.columns) == ["Compound ID", "measured value", "smiles"]
    assert not any("标题" in n or "title" in n for n in notes)
