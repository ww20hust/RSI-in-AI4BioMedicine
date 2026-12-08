"""Check that the machine can run the analysis, *before* it tries.

A clinician who installs this with ``pip install rsi-bio`` and gets
``ModuleNotFoundError: No module named 'pandas'`` traced to a line inside
``cmd_plan`` has no way to act on it. The message names a module they have never
heard of and a function they did not call.

This module turns that into one sentence and one command. It is called first by
the guided entry point and by the CLI ``main`` so *every* command benefits.
"""

from __future__ import annotations

import importlib
import sys
from dataclasses import dataclass

#: (import name, package name to install, why it is needed, in plain words)
REQUIRED = (
    ("numpy", "numpy", "数值计算 / numerical computation"),
    ("pandas", "pandas", "读取表格 / reading tables"),
    ("sklearn", "scikit-learn", "建模 / modelling"),
    ("scipy", "scipy", "统计检验 / statistical tests"),
)

OPTIONAL = (
    ("openpyxl", "openpyxl", "读取 .xlsx 文件 / reading .xlsx files"),
    ("rdkit", "rdkit", "分子特征 / molecular features"),
)


@dataclass
class Requirement:
    module: str
    package: str
    purpose: str
    present: bool
    version: str = ""


def check() -> list[Requirement]:
    out: list[Requirement] = []
    for mod, pkg, purpose in REQUIRED + OPTIONAL:
        try:
            m = importlib.import_module(mod)
            out.append(Requirement(mod, pkg, purpose, True,
                                   str(getattr(m, "__version__", ""))))
        except Exception:  # noqa: BLE001
            out.append(Requirement(mod, pkg, purpose, False))
    return out


def preflight(*, required_only: bool = True) -> str | None:
    """Return an actionable message if something essential is missing, else None."""
    reqs = check()
    essential = {"numpy", "pandas", "sklearn", "scipy"}
    missing = [r for r in reqs if not r.present and (r.module in essential or not required_only)]
    if not missing:
        return None

    pkgs = " ".join(r.package for r in missing)
    lines = [
        "",
        "缺少必要的组件 / required packages are missing:",
        "",
    ]
    for r in missing:
        lines.append(f"  ✗ {r.module:12s} — {r.purpose}")
    lines += [
        "",
        "安装方法 / install with:",
        "",
        f"    {sys.executable} -m pip install {pkgs}",
        "",
        "装好后重新运行同一条命令 / then run the same command again.",
        "",
    ]
    return "\n".join(lines)


def describe() -> str:
    lines = ["运行环境 / environment", "-" * 46]
    for r in check():
        mark = "✓" if r.present else "✗"
        tail = f" {r.version}" if r.version else ""
        lines.append(f"  {mark} {r.module:14s} {r.purpose}{tail}")
    lines.append(f"  python         {sys.version.split()[0]}  ({sys.executable})")
    return "\n".join(lines)
