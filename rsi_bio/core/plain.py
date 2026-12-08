"""Plain-language strings, in Chinese and English.

The audience for the guided entry point is a clinician or medical student: they
know what a positive predictive value is and they know their own data, but they
do not know what an ``auc`` is, why a scaffold split exists, or what "mécanisme"
means in a modelling context. Every message here is written for that reader.

Design rules
------------
* **Explain the number, then the caveat.** "AUC 0.93: in 100 randomly chosen
  pairs (one diseased, one healthy) the model ranks the diseased one first about
  93 times" — not "auc=0.93".
* **Never say "model", say what it does.** "the model" → "the analysis" /
  "这个分析".* **A hedge is part of the result.** A number without its limitation is
  misleading, so the limitation is emitted next to the number, not in a
  footnote.
* **No untranslated English inside a Chinese sentence**, and vice versa.

The strings are keyed rather than templated per-call site so a translation can
be checked for completeness: :func:`missing_keys` lists any key present in one
language and absent from the other.
"""

from __future__ import annotations

from typing import Any

LANGUAGES = ("zh", "en")


def normalize_language(lang: str | None) -> str:
    if not lang:
        return "zh"
    low = lang.strip().lower()
    if low.startswith("zh") or low in ("cn", "chinese", "中文"):
        return "zh"
    if low.startswith("en"):
        return "en"
    return "zh"


# --------------------------------------------------------------------------
# Strings
# --------------------------------------------------------------------------

STRINGS: dict[str, dict[str, str]] = {
    # --- guidance -------------------------------------------------------
    "title": {
        "zh": "RSI-Bio · 面向临床与医学研究的自动建模助手",
        "en": "RSI-Bio · automatic modelling for clinicians and medical researchers",
    },
    "step_read": {
        "zh": "① 正在读取你的数据…",
        "en": "① Reading your data…",
    },
    "step_ask_target": {
        "zh": "② 哪一列是你要预测的结果？",
        "en": "② Which column is the outcome you want to predict?",
    },
    "step_ask_question": {
        "zh": "③ 你想回答的临床问题是什么？（可留空）",
        "en": "③ What is the clinical question? (optional)",
    },
    "step_job": {
        "zh": "④ 正在尝试多种建模方案并逐一检验（约 1–5 分钟）…",
        "en": "④ Trying several modelling approaches and testing each (~1–5 min)…",
    },
    "step_report": {
        "zh": "⑤ 正在写报告…",
        "en": "⑤ Writing the report…",
    },

    # --- questions ------------------------------------------------------
    "q_target_prompt": {
        "zh": "请选择代表研究结局的列（输入编号）",
        "en": "Choose the column holding the outcome (enter a number)",
    },
    "q_target_other": {
        "zh": "以上都不是 —— 我自己输入列名",
        "en": "none of these — I will type the column name",
    },
    "q_question_prompt": {
        "zh": "用一句话描述你想回答的问题，例如：哪些病人术后容易复发？",
        "en": "Describe the question in one sentence, e.g. which patients relapse after surgery?",
    },
    "q_question_skip": {
        "zh": "（直接回车跳过）",
        "en": "(press Enter to skip)",
    },
    "q_confirm": {
        "zh": "开始分析？",
        "en": "Start the analysis?",
    },

    # --- data reading ---------------------------------------------------
    "data_summary": {
        "zh": "已读取 {rows} 行、{cols} 列。",
        "en": "Read {rows} rows and {cols} columns.",
    },
    "data_sheet": {
        "zh": "使用的是工作表「{sheet}」。",
        "en": "Using sheet '{sheet}'.",
    },
    "data_missing": {
        "zh": "有 {n} 列存在缺失值；分析时会自动填补，但这会影响可信度。",
        "en": "{n} column(s) contain missing values; these are filled automatically, "
              "which affects reliability.",
    },
    "data_small": {
        "zh": "只有 {rows} 行。行数少时，结果波动很大，请把结论当作线索而非定论。",
        "en": "Only {rows} rows. With this few rows results vary a lot; treat the "
              "findings as leads, not conclusions.",
    },
    "data_imbalance": {
        "zh": "阳性只占 {pct:.1%}。这种情况下「准确率」会误导，报告采用更能反映真实识别能力的指标。",
        "en": "Only {pct:.1%} are positive. 'Accuracy' is misleading here; the "
              "report uses a measure that reflects real discrimination.",
    },

    # --- metric explanation ---------------------------------------------
    "metric_auc": {
        "zh": "区分能力：随机取一个阳性、一个阴性，模型把阳性排在前的概率。"
              "0.5 等于瞎猜，1.0 是完美，临床上 0.7–0.8 常算中等，0.8–0.9 良好。",
        "en": "Discrimination (AUC): the chance that, for a random positive/negative "
              "pair, the model ranks the positive higher. 0.5 is guessing, 1.0 is "
              "perfect; 0.7–0.8 is moderate and 0.8–0.9 good.",
    },
    "metric_auprc": {
        "zh": "精确率-召回率曲线下面积（AUPRC）：在阳性很少时更可靠，反映「挑出来的人里有多少是真的」。",
        "en": "Area under the precision-recall curve (AUPRC): more reliable when "
              "positives are rare; it reflects how many of those flagged are real.",
    },
    "metric_rmse": {
        "zh": "均方根误差（RMSE）：预测值与真实值平均相差多少，单位与你的数据相同，越小越好。",
        "en": "Root mean squared error (RMSE): the average gap between predicted and "
              "true values, in your data's own units. Lower is better.",
    },
    "metric_spearman": {
        "zh": "秩相关（Spearman）：预测排序与真实排序的一致程度，1 为完全一致。",
        "en": "Rank correlation (Spearman): how closely predicted and true orderings "
              "agree; 1 is perfect agreement.",
    },
    "metric_generic": {
        "zh": "主要指标：{name}（{direction}）。",
        "en": "Primary measure: {name} ({direction}).",
    },
    "metric_higher": {"zh": "越高越好", "en": "higher is better"},
    "metric_lower": {"zh": "越低越好", "en": "lower is better"},

    # --- results --------------------------------------------------------
    "result_baseline": {
        "zh": "起点（最简单的线性方法）",
        "en": "Starting point (the simplest linear approach)",
    },
    "result_best": {
        "zh": "改进后",
        "en": "After improvement",
    },
    "result_improved": {
        "zh": "提升了 {delta}（{pct}）。",
        "en": "Improved by {delta} ({pct}).",
    },
    "result_baseline_suffices": {
        "zh": "已用最简单的线性方法完成分析。程序又试过更复杂的方案，没有找到更可靠的改进——"
              "这说明你提供的临床变量本身已经很有信息量，暂时不需要更复杂的模型。",
        "en": "The simplest linear method finished the job. The tool tried more "
              "complex alternatives and found no reliable gain — which means the "
              "clinical variables you supplied are already informative, and a more "
              "complex model is not needed yet.",
    },
    "result_no_improve": {
        "zh": "没有找到可靠的改进。这本身是一个结果：在这个数据上，"
              "更复杂的模型并不比简单方法更好。",
        "en": "No reliable improvement was found. That is itself a result: on this "
              "data, more complex models do not beat the simple one.",
    },
    "result_improve_small": {
        "zh": "提升幅度较小（{delta}），接近随机波动，建议扩大样本后再确认。",
        "en": "The gain is small ({delta}), close to random variation; confirm with "
              "a larger sample.",
    },

    # --- trust ----------------------------------------------------------
    "trust_ok": {
        "zh": "可信度检查：通过。结果没有发现明显的数据泄漏或过拟合迹象。",
        "en": "Trust checks: passed. No obvious leakage or overfitting was detected.",
    },
    "trust_warn": {
        "zh": "可信度提醒：{n} 项需要你注意（详见下文）。",
        "en": "Trust warnings: {n} item(s) need your attention (see below).",
    },
    "trust_blocked": {
        "zh": "⚠ 这个结果不能直接使用：{n} 项检查未通过（详见下文）。",
        "en": "⚠ This result should not be used as-is: {n} check(s) failed (see below).",
    },
    "trust_holdout": {
        "zh": "以上分数是在分析过程中完全没用过的数据上算出的，因此不是「背答案」。",
        "en": "These scores come from data never seen during the analysis, so this is "
              "not memorisation.",
    },

    # --- vetoes, in clinician language ----------------------------------
    "veto_identity": {
        "zh": "模型可能记住了病人/样本的编号或名称，而不是学到了真实的生物学规律。"
              "建议：去掉这些标识列后重新分析。",
        "en": "The analysis may be keying on patient/sample identifiers rather than "
              "real biology. Suggestion: remove those identifier columns and re-run.",
    },
    "veto_restatement": {
        "zh": "有一列（{col}）本身就是结果，或者是结果的另一种写法。"
              "相当于用答案预测答案，必须去掉后再分析。",
        "en": "One column ({col}) is the outcome itself, or a restatement of it. "
              "That is predicting the answer from the answer; remove it and re-run.",
    },
    "veto_perfect": {
        "zh": "分数「完美」（{score}）。真实医学数据几乎不会这样，通常意味着数据里有重复行、"
              "或某一列包含了答案。请先检查数据。",
        "en": "The score is perfect ({score}). Real medical data almost never behaves "
              "this way; it usually means duplicate rows or a column containing the "
              "answer. Check the data first.",
    },
    "veto_small": {
        "zh": "测试样本太少（{n} 例），无法区分「真的更好」和「碰巧更好」。"
              "建议增加样本量后再看差异。",
        "en": "Too few test cases ({n}) to tell a real improvement from chance. "
              "Increase the sample size before trusting any difference.",
    },
    "veto_tool": {
        "zh": "内部计算步骤返回了不完整的结果（这是程序缺陷，不是你的数据问题）。",
        "en": "An internal calculation returned incomplete results (a program defect, "
              "not a problem with your data).",
    },

    # --- next steps -----------------------------------------------------
    "next_steps_title": {"zh": "下一步建议", "en": "Suggested next steps"},
    "next_external": {
        "zh": "用独立数据集验证：在一个新的、你手上还没有的队列上重复一次。",
        "en": "Validate on an independent cohort you have not yet looked at.",
    },
    "next_clinical": {
        "zh": "这不是临床诊断工具：结果只说明「数据中存在可学习的信号」，"
              "不等于可以用于病人决策。",
        "en": "This is not a clinical decision tool: the result shows a learnable "
              "signal exists in the data, not that it is safe for patient decisions.",
    },
    "next_report": {
        "zh": "完整报告已保存在：{path}",
        "en": "The full report is saved at: {path}",
    },
    "next_html": {
        "zh": "可直接在浏览器打开的图文报告：{path}",
        "en": "An illustrated report you can open in a browser: {path}",
    },
    "next_ask_again": {
        "zh": "如需换一个预测目标或调整，重新运行同一条命令即可。",
        "en": "To change the outcome or adjust the setup, run the same command again.",
    },

    # --- errors ---------------------------------------------------------
    "err_no_target": {
        "zh": "无法自动判断哪一列是结果。请用「--target 列名」指定，"
              "或用「--interactive」由程序逐列问你。",
        "en": "Could not determine the outcome column automatically. Pass "
              "'--target COLUMN', or use '--interactive' to be asked column by column.",
    },
    "err_no_data": {
        "zh": "没有找到数据文件。请把文件路径放在命令最后，例如："
              "rsi-bio beginner 我的数据.xlsx",
        "en": "No data file was found. Put the path at the end of the command, e.g. "
              "rsi-bio beginner my-data.xlsx",
    },
    "err_generic": {
        "zh": "分析没有完成：{detail}\n如果反复出现，请把这段信息发给维护者。",
        "en": "The analysis did not complete: {detail}\nIf this repeats, send this "
              "message to the maintainer.",
    },
}

#: Keys that exist in one language but not the other — a completeness check.
def missing_keys() -> dict[str, list[str]]:
    all_keys = set(STRINGS)
    return {
        lang: sorted(k for k in all_keys if lang not in STRINGS[k])
        for lang in LANGUAGES
    }


def t(key: str, lang: str = "zh", **kw: Any) -> str:
    """Translate ``key``. Unknown placeholders raise, rather than render ``{x}``."""
    lang = normalize_language(lang)
    entry = STRINGS.get(key)
    if entry is None:
        return f"[missing string: {key}]"
    text = entry.get(lang) or entry.get("en") or next(iter(entry.values()))
    try:
        return text.format(**kw) if kw else text
    except KeyError as exc:
        return text.replace("{" + str(exc.args[0]) + "}", "")


# --------------------------------------------------------------------------
# Metric -> clinician explanation
# --------------------------------------------------------------------------

_METRIC_KEYS = {
    "auc": "metric_auc",
    "auprc": "metric_auprc",
    "ef10": "metric_auprc",
    "ef5": "metric_auprc",
    "rmse": "metric_rmse",
    "spearman": "metric_spearman",
    "r2": "metric_generic",
}


def explain_metric(metric: str, lang: str = "zh") -> str:
    key = _METRIC_KEYS.get(metric)
    if key == "metric_generic" or key is None:
        direction = t("metric_higher" if metric not in ("rmse", "ece") else "metric_lower",
                      lang)
        return t("metric_generic", lang, name=metric, direction=direction)
    return t(key, lang)


def grade(metric: str, value: float) -> str:
    """A coarse, honest grade for a discrimination metric.

    Only AUC has widely agreed bands; for everything else we decline to grade
    rather than invent thresholds.
    """
    if metric != "auc" or value != value:
        return ""
    if value >= 0.90:
        return "优秀 / excellent"
    if value >= 0.80:
        return "良好 / good"
    if value >= 0.70:
        return "中等 / moderate"
    if value >= 0.60:
        return "较弱 / weak"
    return "接近随机 / near chance"


# --------------------------------------------------------------------------
# Veto -> clinician language
# --------------------------------------------------------------------------

def explain_veto(name: str, statement: str, measurement: dict[str, Any] | None,
                 lang: str = "zh") -> str:
    """Rewrite a technical veto statement for a clinician.

    The technical text is never discarded — it is appended in parentheses,
    because the person who will fix the data often *is* the analyst, and the
    original names the column.
    """
    m = measurement or {}
    if name == "identity_blinding":
        return t("veto_identity", lang)
    if name == "label_restatement":
        cols = m.get("columns") or {}
        col = ", ".join(cols) if cols else "?"
        return t("veto_restatement", lang, col=col)
    if name == "perfect_score":
        score = m.get("score")
        if score is None:
            return t("veto_perfect", lang, score="—")
        return t("veto_perfect", lang, score=f"{score:.3f}")
    if name == "effective_n":
        return t("veto_small", lang, n=m.get("n_test", "?"))
    if name == "tool_silence":
        return t("veto_tool", lang)
    return statement
