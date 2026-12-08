"""Reports a clinician can read: one plain-language summary, one HTML page.

The technical ``TASK_REPORT.md`` is written for an analyst — it is complete, and
that completeness is the point. But a doctor opening it sees ``AUC 0.9404``,
``identity_blinding: veto`` and ``behaviour cells: 16`` and cannot tell whether
the answer is trustworthy.

This module renders two artefacts from the same :class:`TaskRSIResult`:

* ``总结.md`` / ``SUMMARY.md`` — a short bilingual summary in plain language,
* ``报告.html`` / ``report.html`` — the same content as a single self-contained
  page with no external assets, so it can be emailed, opened offline, or printed
  to PDF and attached to a case discussion.

Both lead with the answer to the user's actual question, then the number *and
what it means*, then the trust status, then the caveats. A result that a probe
blocked is shown as blocked, at the top, in the largest type on the page — not as
a footnote.
"""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any

from .plain import explain_metric, explain_veto, grade, t


# --------------------------------------------------------------------------
# Shared: turn a result into a structured, language-neutral summary
# --------------------------------------------------------------------------

def summarise(r, lang: str = "zh") -> dict[str, Any]:
    """Everything a report needs, already in the user's language."""
    task = r.task.task
    metric = task.metric
    blocked = bool(getattr(r, "blocked", False))
    probes = getattr(r, "probes", {}) or {}

    veto_items = []
    for name, v in probes.items():
        if v.get("severity") == "veto" and not v.get("passed"):
            veto_items.append({
                "name": name,
                "plain": explain_veto(name, v.get("statement", ""),
                                      v.get("measurement"), lang),
                "technical": v.get("statement", ""),
            })
    # A veto the probes did not raise but the science layer did.
    known = {v["technical"] for v in veto_items}
    for statement in getattr(r, "vetoes", []) or []:
        if statement not in known:
            veto_items.append({"name": "science", "plain": statement,
                               "technical": statement})

    warn_items = []
    for name, v in probes.items():
        if not v.get("passed") and v.get("severity") != "veto":
            warn_items.append({
                "name": name,
                "plain": explain_veto(name, v.get("statement", ""),
                                      v.get("measurement"), lang),
                "technical": v.get("statement", ""),
            })

    delta = float(r.improvement)
    base = float(r.seed_objective)
    best = float(r.best_objective)
    rel = (delta / base) if base else 0.0
    higher_better = metric not in ("rmse", "ece")

    if abs(delta) < 1e-9 and sum(1 for h in r.history if h.get("accepted")) == 0:
        # Not a failure: the search found nothing better, and said so. Calling
        # that "no reliable improvement" reads as if the tool gave up.
        verdict = t("result_baseline_suffices", lang)
    elif delta <= 0 or (higher_better and delta < 0.005) or (not higher_better and delta > -0.005):
        verdict = t("result_no_improve", lang)
    elif rel < 0.02:
        verdict = t("result_improve_small", lang,
                    delta=_fmt_signed(delta))
    else:
        verdict = t("result_improved", lang, delta=_fmt_signed(delta),
                    pct=f"{rel:+.1%}")

    return {
        "lang": lang,
        "task_id": task.task_id,
        "metric": metric,
        "metric_explanation": explain_metric(metric, lang),
        "metric_grade": grade(metric, best),
        "baseline": base,
        "best": best,
        "delta": delta,
        "relative": rel,
        "higher_better": higher_better,
        "verdict": verdict,
        "blocked": blocked,
        "vetoes": veto_items,
        "warnings": warn_items,
        "question": getattr(r, "question", "") or "",
        "n_rows": _n_rows(r),
        "n_test": _n_test(r),
        "accepted": sum(1 for h in r.history if h.get("accepted")),
        "n_trials": len(r.history),
        "elapsed_s": float(r.elapsed_s),
        "best_genome": r.best_genome.short(),
        "scores": {k: float(v) for k, v in (r.best_scores or {}).items()
                   if isinstance(v, (int, float)) and v == v},
        "notes": list(r.task.notes),
        "archive": r.archive_summary or {},
    }


def _n_rows(r) -> int:
    d = r.audit or {}
    for key in ("dataset", "summary"):
        v = d.get(key)
        if isinstance(v, dict) and "n" in v:
            return int(v["n"])
    return 0


def _n_test(r) -> int:
    for name, v in (r.probes or {}).items():
        if name == "effective_n":
            return int((v.get("measurement") or {}).get("n_test", 0))
    return 0


def _fmt_signed(x: float) -> str:
    return f"{x:+.4f}" if abs(x) < 1 else f"{x:+.2f}"


# --------------------------------------------------------------------------
# Markdown
# --------------------------------------------------------------------------

def summary_markdown(r, lang: str = "zh") -> str:
    s = summarise(r, lang)
    zh = s["lang"] == "zh"
    L: list[str] = []

    L.append(f"# {t('title', s['lang'])}")
    L.append("")
    if s["blocked"]:
        # Only the genuinely blocking items belong in the top banner; a small
        # test set is a qualification, not a reason to withhold the result.
        L.append(f"> ## {t('trust_blocked', s['lang'], n=len(s['vetoes']))}")
        L.append(">")
        for v in s["vetoes"]:
            L.append(f"> - {v['plain']}")
        L.append("")
    if s["question"]:
        L.append(f"**{('你的问题' if zh else 'Your question')}:** {s['question']}")
        L.append("")

    # --- the answer, in words -------------------------------------
    L.append(f"## {('结论' if zh else 'Conclusion')}")
    L.append("")
    L.append(s["verdict"])
    L.append("")

    # --- the number and what it means -----------------------------
    L.append(f"## {('主要结果' if zh else 'Main result')}")
    L.append("")
    if zh:
        L.append("| | 分数 |")
        L.append("|---|---:|")
        L.append(f"| {t('result_baseline', s['lang'])} | {s['baseline']:.4f} |")
        L.append(f"| {t('result_best', s['lang'])} | **{s['best']:.4f}** |")
        if s["metric_grade"]:
            L.append(f"| 等级 | {s['metric_grade']} |")
    else:
        L.append("| | Score |")
        L.append("|---|---:|")
        L.append(f"| {t('result_baseline', s['lang'])} | {s['baseline']:.4f} |")
        L.append(f"| {t('result_best', s['lang'])} | **{s['best']:.4f}** |")
        if s["metric_grade"]:
            L.append(f"| Grade | {s['metric_grade']} |")
    L.append("")
    L.append(f"> **{s['metric'].upper()}** — {s['metric_explanation']}")
    L.append("")
    if s["n_test"]:
        L.append(t("trust_holdout", s["lang"]))
        L.append("")

    # --- other measures -------------------------------------------
    extra = {k: v for k, v in s["scores"].items()
             if k not in ("primary", s["metric"])}
    if extra:
        L.append(f"### {('其他指标' if zh else 'Other measures')}")
        L.append("")
        L.append("| " + ("指标" if zh else "measure") + " | "
                 + ("分数" if zh else "score") + " |")
        L.append("|---|---:|")
        for k in sorted(extra):
            L.append(f"| {k} | {extra[k]:.4f} |")
        L.append("")

    # --- trust ----------------------------------------------------
    L.append(f"## {('可信度' if zh else 'Trustworthiness')}")
    L.append("")
    if not s["vetoes"] and not s["warnings"]:
        L.append(t("trust_ok", s["lang"]))
    elif s["vetoes"]:
        L.append(t("trust_blocked", s["lang"], n=len(s["vetoes"])))
        for v in s["vetoes"]:
            L.append(f"- ⛔ {v['plain']}")
    else:
        L.append(t("trust_warn", s["lang"], n=len(s["warnings"])))
    for w in s["warnings"]:
        L.append(f"- ⚠ {w['plain']}")
    L.append("")

    # --- how it was done ------------------------------------------
    L.append(f"## {('做了什么' if zh else 'What was done')}")
    L.append("")
    elapsed = (f"全过程 {s['elapsed_s']:.0f} 秒。" if zh
               else f"Total time: {s['elapsed_s']:.0f} s.")
    L.append(f"{_what_was_done(s, zh)} {elapsed}")
    L.append("")

    # --- next steps -----------------------------------------------
    L.append(f"## {t('next_steps_title', s['lang'])}")
    L.append("")
    L.append(f"- {t('next_external', s['lang'])}")
    L.append(f"- {t('next_clinical', s['lang'])}")
    L.append(f"- {t('next_ask_again', s['lang'])}")
    L.append("")
    return "\n".join(L) + "\n"


def _what_was_done(s: dict[str, Any], zh: bool) -> str:
    """One sentence describing what the search did, in plain language.

    The naive phrasing ("tried N variations, kept M") is actively misleading when
    M is 0 and the final score equals the baseline: it reads as "the tool failed
    and still reported a number". In that case the truthful statement is that the
    simple method was already as good as anything the search found.
    """
    n, acc = s["n_trials"], s["accepted"]
    if acc == 0 and abs(s["delta"]) < 1e-9:
        if zh:
            return (f"用最简单的线性方法直接得到 {s['best']:.4f}。程序又尝试了 {n} "
                    f"种更复杂的方案，没有一个能稳定超过它，所以最终采用这个简单方案。"
                    f"这说明：你提供的数据本身已经很有信息量。")
        return (f"The simplest linear method already reaches {s['best']:.4f}. The "
                f"tool tried {n} more complex variations; none beat it reliably, so "
                f"the simple one is used. It means the data you supplied is already "
                f"informative.")
    if acc == 0:
        if zh:
            return (f"程序尝试了 {n} 种建模方案，没有一个能稳定超过起点，"
                    f"因此保留了起点方案。")
        return (f"The tool tried {n} variations; none beat the starting point "
                f"reliably, so the starting point is kept.")
    if zh:
        return (f"程序尝试了 {n} 种建模方案，其中 {acc} 种通过了统计学检验而被采用，"
                f"其余被拒绝。")
    return (f"The tool tried {n} modelling variations; {acc} passed the statistical "
            f"checks and were kept, the rest were rejected.")


# --------------------------------------------------------------------------
# HTML (self-contained, no external assets)
# --------------------------------------------------------------------------

_CSS = """
:root { --ink:#1a1a1a; --muted:#5b6570; --line:#e3e6ea; --bg:#ffffff;
        --ok:#0f7b4f; --warn:#a86400; --bad:#b3261e; --accent:#1f5fa8; }
* { box-sizing: border-box; }
body { margin:0; padding:40px 20px; background:#f6f7f9; color:var(--ink);
       font: 16px/1.65 -apple-system, BlinkMacSystemFont, "Segoe UI",
             "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", sans-serif; }
.page { max-width: 820px; margin:0 auto; background:var(--bg);
        border:1px solid var(--line); border-radius:12px; padding:40px 44px;
        box-shadow:0 1px 3px rgba(0,0,0,.05); }
h1 { font-size:26px; line-height:1.3; margin:0 0 6px; }
h2 { font-size:19px; margin:34px 0 10px; padding-top:18px;
     border-top:1px solid var(--line); }
h3 { font-size:16px; margin:22px 0 8px; color:var(--muted); }
p { margin: 8px 0; }
.sub { color:var(--muted); font-size:14px; margin-bottom:22px; }
.banner { border-radius:10px; padding:16px 18px; margin:18px 0 26px;
          border:1px solid; }
.banner.bad { background:#fdf0ef; border-color:#f3c6c2; color:var(--bad); }
.banner.ok  { background:#f0f8f4; border-color:#c6e6d5; color:var(--ok); }
.banner.warn{ background:#fff8ec; border-color:#f0dcb5; color:var(--warn); }
.banner strong { display:block; font-size:17px; margin-bottom:6px; }
.banner ul { margin:6px 0 0 18px; padding:0; }
.verdict { font-size:19px; line-height:1.5; margin:14px 0 4px; }
.scores { display:flex; gap:14px; flex-wrap:wrap; margin:18px 0 6px; }
.card { flex:1 1 200px; border:1px solid var(--line); border-radius:10px;
        padding:16px 18px; }
.card .k { color:var(--muted); font-size:13px; }
.card .v { font-size:30px; font-weight:650; font-variant-numeric:tabular-nums;
           letter-spacing:-.02em; margin-top:2px; }
.card.best .v { color:var(--accent); }
.card .g { font-size:13px; color:var(--muted); margin-top:4px; }
table { border-collapse:collapse; width:100%; margin:10px 0; font-size:15px; }
th,td { text-align:left; padding:8px 10px; border-bottom:1px solid var(--line); }
td.n { text-align:right; font-variant-numeric:tabular-nums; }
th { color:var(--muted); font-weight:600; font-size:13px;
     text-transform:uppercase; letter-spacing:.04em; }
.note { background:#f6f8fa; border-left:3px solid var(--accent); padding:12px 16px;
        margin:16px 0; border-radius:0 8px 8px 0; color:#25303a; }
ul.steps { padding-left:20px; }
ul.steps li { margin:6px 0; }
details { margin-top:10px; }
summary { cursor:pointer; color:var(--muted); font-size:14px; }
pre { background:#f6f8fa; padding:12px 14px; border-radius:8px; overflow-x:auto;
      font-size:12.5px; line-height:1.5; white-space:pre-wrap; word-break:break-word; }
.foot { margin-top:34px; padding-top:16px; border-top:1px solid var(--line);
        color:var(--muted); font-size:13px; }
@media print { body { background:#fff; padding:0; } .page { border:0;
  box-shadow:none; padding:0; } details { display:none; } }
@media (max-width:640px) { .page { padding:26px 20px; } h1 { font-size:22px; } }
"""


def report_html(r, lang: str = "zh") -> str:
    s = summarise(r, lang)
    zh = s["lang"] == "zh"
    e = html.escape

    def esc(x: Any) -> str:
        return e(str(x))

    banner_class = "bad" if s["blocked"] else ("warn" if s["warnings"] else "ok")
    if s["blocked"]:
        banner_title = t("trust_blocked", s["lang"], n=len(s["vetoes"]))
        banner_items = [v["plain"] for v in s["vetoes"]]
    elif s["warnings"]:
        banner_title = t("trust_warn", s["lang"], n=len(s["warnings"]))
        banner_items = [w["plain"] for w in s["warnings"]]
    else:
        banner_title = t("trust_ok", s["lang"])
        banner_items = []

    parts: list[str] = []
    parts.append("<!doctype html>")
    parts.append(f'<html lang="{"zh-CN" if zh else "en"}">')
    parts.append("<head>")
    parts.append('<meta charset="utf-8">')
    parts.append('<meta name="viewport" content="width=device-width, initial-scale=1">')
    parts.append(f"<title>{esc(s['task_id'])} · RSI-Bio</title>")
    parts.append(f"<style>{_CSS}</style>")
    parts.append("</head><body><main class='page'>")

    parts.append(f"<h1>{esc(t('title', s['lang']))}</h1>")
    meta_bits = [esc(s["task_id"])]
    if s["n_rows"]:
        meta_bits.append(f"{s['n_rows']} {('行' if zh else 'rows')}")
    if s["n_test"]:
        meta_bits.append(f"{s['n_test']} {('例测试' if zh else 'test cases')}")
    meta_bits.append(f"{s['elapsed_s']:.0f} s")
    parts.append(f"<p class='sub'>{' · '.join(meta_bits)}</p>")

    if s["question"]:
        parts.append(f"<div class='note'>{esc(s['question'])}</div>")

    items_html = "".join(f"<li>{esc(x)}</li>" for x in banner_items)
    parts.append(
        f"<div class='banner {banner_class}'><strong>{esc(banner_title)}</strong>"
        f"{('<ul>' + items_html + '</ul>') if items_html else ''}</div>")

    parts.append(f"<h2>{('结论' if zh else 'Conclusion')}</h2>")
    parts.append(f"<p class='verdict'>{esc(s['verdict'])}</p>")

    parts.append(f"<h2>{('主要结果' if zh else 'Main result')}</h2>")
    parts.append("<div class='scores'>")
    parts.append(f"<div class='card'><div class='k'>{esc(t('result_baseline', s['lang']))}</div>"
                 f"<div class='v'>{s['baseline']:.4f}</div></div>")
    grade_html = f"<div class='g'>{esc(s['metric_grade'])}</div>" if s["metric_grade"] else ""
    parts.append(f"<div class='card best'><div class='k'>{esc(t('result_best', s['lang']))}</div>"
                 f"<div class='v'>{s['best']:.4f}</div>{grade_html}</div>")
    parts.append("</div>")
    parts.append(f"<div class='note'>{esc(s['metric_explanation'])}</div>")
    if s["n_test"]:
        parts.append(f"<p class='sub'>{esc(t('trust_holdout', s['lang']))}</p>")

    extra = {k: v for k, v in s["scores"].items()
             if k not in ("primary", s["metric"])}
    if extra:
        parts.append(f"<h3>{('其他指标' if zh else 'Other measures')}</h3>")
        parts.append("<table><thead><tr><th>"
                     + ("指标" if zh else "measure") + "</th><th class='n'>"
                     + ("分数" if zh else "score") + "</th></tr></thead><tbody>")
        for k in sorted(extra):
            parts.append(f"<tr><td>{esc(k)}</td><td class='n'>{extra[k]:.4f}</td></tr>")
        parts.append("</tbody></table>")

    parts.append(f"<h2>{('做了什么' if zh else 'What was done')}</h2>")
    parts.append(f"<p>{esc(_what_was_done(s, zh))}</p>")
    if s["notes"]:
        parts.append("<details><summary>"
                     + ("读取数据时的处理" if zh else "How the file was read")
                     + "</summary><ul class='steps'>")
        for n in s["notes"]:
            parts.append(f"<li>{esc(n)}</li>")
        parts.append("</ul></details>")
    if s["best_genome"]:
        parts.append(f"<details><summary>{('技术细节' if zh else 'Technical detail')}"
                     f"</summary><pre>{esc(s['best_genome'])}</pre></details>")

    parts.append(f"<h2>{esc(t('next_steps_title', s['lang']))}</h2><ul class='steps'>")
    parts.append(f"<li>{esc(t('next_external', s['lang']))}</li>")
    parts.append(f"<li>{esc(t('next_clinical', s['lang']))}</li>")
    parts.append(f"<li>{esc(t('next_ask_again', s['lang']))}</li>")
    parts.append("</ul>")

    parts.append(f"<div class='foot'>RSI-Bio · {esc(s['best_genome'])}</div>")
    parts.append("</main></body></html>")
    return "\n".join(parts) + "\n"


# --------------------------------------------------------------------------
# Write both
# --------------------------------------------------------------------------

def write_plain_reports(r, run_dir: str | Path, *, lang: str = "zh") -> dict[str, str]:
    d = Path(run_dir)
    d.mkdir(parents=True, exist_ok=True)
    zh = lang == "zh"
    md_path = d / ("总结.md" if zh else "SUMMARY.md")
    html_path = d / ("报告.html" if zh else "report.html")

    md_path.write_text(summary_markdown(r, lang), encoding="utf-8")
    html_path.write_text(report_html(r, lang), encoding="utf-8")
    return {"summary_md": str(md_path), "report_html": str(html_path)}
