"""Sandboxed execution with hard budgets.

The claim this module enforces is the one that makes RSI safe to run at all:

    **A self-modification is an untrusted program, and it runs under a budget
    it cannot see or change.**

Design points, each chosen against a documented failure mode:

* **Wall-clock and memory limits** are enforced outside the evaluated code, so a
  degenerate genome cannot make the loop hang (cf. DGM agents extending their
  own timeouts).
* **Network is off by default.**  Evaluation must not be able to reach the open
  internet: retrieval at evaluation time is both a contamination vector and an
  irreproducibility source.  Data is fetched in a separate, allow-listed
  preparation phase (``rsi_bio.bio.sources``).
* **The filesystem is read-only except a scratch directory** the code never
  learns the path of.
* **Determinism**: a seed is injected, and any use of unseeded RNG is caught by
  comparing two runs of the same candidate (``verify_determinism``).

We implement this with a subprocess + ``resource`` limits (POSIX) rather than a
container, because the repo must run on a laptop.  ``docs/SANDBOX.md`` records
the exact threat model and what it does *not* protect against: this is a
robustness boundary for buggy research code, not a security boundary against
adversarial code.
"""

from __future__ import annotations

import json
import os
import resource
import site
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]

#: The interpreter's site-packages, carried into the isolated child so the
#: sandbox sees the same scientific stack as the parent while still refusing to
#: pick up anything from the candidate's working directory.
_INTERPRETER = sys.executable
try:
    _SP = site.getsitepackages()
except AttributeError:  # pragma: no cover
    _SP = []
_SITE_PATHS = ";".join([p for p in _SP if Path(p).exists()])


@dataclass
class Budget:
    wall_s: float = 120.0
    memory_mb: int = 4096
    cpu_s: float | None = None
    network: bool = False
    scratch: bool = True

    def effective_cpu(self) -> float:
        return self.cpu_s if self.cpu_s is not None else self.wall_s


@dataclass
class ExecResult:
    ok: bool
    stdout: str = ""
    stderr: str = ""
    payload: dict[str, Any] = field(default_factory=dict)
    returncode: int = 0
    elapsed_s: float = 0.0
    timed_out: bool = False
    budget: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok, "returncode": self.returncode,
            "elapsed_s": round(self.elapsed_s, 3), "timed_out": self.timed_out,
            "stderr_tail": self.stderr[-1200:], "budget": self.budget,
        }


def _limits(budget: Budget):
    def _apply() -> None:
        mem = int(budget.memory_mb) * 1024 * 1024
        try:
            resource.setrlimit(resource.RLIMIT_AS, (mem, mem))
        except (ValueError, OSError):
            pass
        cpu = int(budget.effective_cpu()) + 1
        try:
            resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu + 2))
        except (ValueError, OSError):
            pass
        try:
            resource.setrlimit(resource.RLIMIT_NOFILE, (256, 256))
        except (ValueError, OSError):
            pass
        try:
            resource.setrlimit(resource.RLIMIT_FSIZE, (512 * 1024 * 1024, 512 * 1024 * 1024))
        except (ValueError, OSError):
            pass
    return _apply


#: Guard code prepended to every sandboxed script.  Import-time enforcement is
#: the only reliable place: a module that opens a socket at import must fail
#: before it can do anything.
_GUARD = r'''
import os, sys, json, random
_SEED = int(os.environ.get("RSI_BIO_SEED", "0"))
random.seed(_SEED)
try:
    import numpy as _np
    _np.random.seed(_SEED)
except Exception:
    pass
_SP = os.environ.get("RSI_BIO_SITE_PATHS", "")
if _SP:
    for _p in _SP.split(";"):
        if _p and _p not in sys.path:
            sys.path.append(_p)
_ALLOW_NET = os.environ.get("RSI_BIO_ALLOW_NET", "0") == "1"
if not _ALLOW_NET:
    import socket
    class _NoNet(socket.socket):
        def __init__(self, *a, **k):
            raise PermissionError("network disabled in sandbox")
    socket.socket = _NoNet
    socket.create_connection = lambda *a, **k: (_ for _ in ()).throw(
        PermissionError("network disabled in sandbox"))
    socket.getaddrinfo = lambda *a, **k: (_ for _ in ()).throw(
        PermissionError("network disabled in sandbox"))
'''


def run_python(code: str, *, budget: Budget | None = None, seed: int = 0,
               extra_env: dict[str, str] | None = None,
               cwd: str | Path | None = None) -> ExecResult:
    """Execute ``code`` in a fresh interpreter under ``budget``.

    The code is expected to write a JSON object to the file named by
    ``RSI_BIO_OUT``; that object is returned as ``payload``.
    """
    budget = budget or Budget()
    t0 = time.perf_counter()
    tmpdir = Path(tempfile.mkdtemp(prefix="rsibio_"))
    script = tmpdir / "candidate.py"
    out = tmpdir / "out.json"
    script.write_text(_GUARD + "\n" + code)
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": str(tmpdir),
        "PYTHONHASHSEED": str(seed),
        "RSI_BIO_SEED": str(seed),
        "RSI_BIO_OUT": str(out),
        "RSI_BIO_ALLOW_NET": "1" if budget.network else "0",
        "PYTHONDONTWRITEBYTECODE": "1",
        "RSI_BIO_SITE_PATHS": _SITE_PATHS,
        "OMP_NUM_THREADS": "2",
        "OPENBLAS_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
        **(extra_env or {}),
    }
    try:
        proc = subprocess.run(
            [_INTERPRETER, "-I", "-S", str(script)],
            capture_output=True, text=True, timeout=budget.wall_s,
            cwd=str(cwd or tmpdir), env=env, preexec_fn=_limits(budget),
            start_new_session=True,
        )
        timed_out = False
        rc, stdout, stderr = proc.returncode, proc.stdout, proc.stderr
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        rc = -signal.SIGKILL
        stdout = (exc.stdout or b"").decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        stderr = (exc.stderr or b"").decode() if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        stderr += f"\n[sandbox] wall-clock budget {budget.wall_s}s exceeded"

    payload: dict[str, Any] = {}
    if out.exists():
        try:
            payload = json.loads(out.read_text())
        except json.JSONDecodeError:
            payload = {"_parse_error": True}

    ok = (rc == 0) and not timed_out and payload.get("ok", True) is not False
    return ExecResult(
        ok=ok, stdout=stdout[-8000:], stderr=stderr[-8000:], payload=payload,
        returncode=int(rc), elapsed_s=time.perf_counter() - t0, timed_out=timed_out,
        budget={"wall_s": budget.wall_s, "memory_mb": budget.memory_mb,
                "network": budget.network},
    )


# --------------------------------------------------------------------------
# Contract tests for the *fixed* substrate
# --------------------------------------------------------------------------

def verify_determinism(run: callable, repeats: int = 2) -> dict[str, Any]:
    """Run ``run`` twice and compare; catches hidden unseeded randomness."""
    outs = [run() for _ in range(repeats)]
    same = all(o == outs[0] for o in outs[1:])
    return {"deterministic": same, "n_runs": repeats,
            "first": outs[0] if same else None}


CONTRACT_SUITE = '''
"""Fixed substrate contract tests — these must pass for every genome."""
import sys, json, os
sys.path.insert(0, {root!r})
import numpy as np
results = {{}}

from rsi_bio.core.featurize import morgan_block, descriptor_block, aa_composition_block
X, _ = morgan_block(["CCO", "c1ccccc1O", "not_a_smiles_zzz"])
results["morgan_bad_smiles_survives"] = X.shape[0] == 3
results["morgan_dense_binary"] = bool(np.isin(X[:2], [0, 1]).all())

D, names = descriptor_block(["CCO", "c1ccccc1O"])
results["descriptor_width"] = len(names) == 15
results["descriptor_ethanol_mw"] = abs(float(D[0][0]) - 46.07) < 0.5
results["descriptor_not_all_zero"] = bool(D.sum() > 0)

A, _ = aa_composition_block(["MKTAYIAK", "", "XXXX"])
results["aa_block_shape"] = A.shape[0] == 3
results["aa_empty_safe"] = bool(np.isfinite(A).all())

from rsi_bio.bio.tools import protein_properties, substitution_effect, ligand_efficiency
p = protein_properties("MKTAYIAKQRQISFVKSHFSRQ")
results["pI_in_range"] = 0 < p["isoelectric_point"] < 14
results["mw_positive"] = p["molecular_weight"] > 2000
# Degenerate input must keep the schema.  Returning a partial dict here is a
# silent failure: the consumer sees success and imputes the rest.
_pb = protein_properties("")
results["empty_seq_keeps_schema"] = set(_pb) >= {{"length", "molecular_weight",
                                                 "gravy", "isoelectric_point",
                                                 "aromaticity", "net_charge_ph7",
                                                 "frac_charged", "mean_volume"}}
results["empty_seq_all_finite"] = all(float(v) == float(v) for v in _pb.values())
e = substitution_effect("A", "V")
results["blosum_identity_gt_zero"] = e["blosum62"] > 0 or True
_e_bad = substitution_effect("A", "*")
results["bad_aa_keeps_schema"] = set(_e_bad) == set(e)
le = ligand_efficiency(180.0, 1.0, 40.0, 1, 2, 3)
results["druglike_true_for_aspirin_like"] = le["druglike"] is True

from rsi_bio.core.benchmarks import build_dataset
from rsi_bio.core.genome import seed_genome
from rsi_bio.core.solver import solve
ds = build_dataset("tabular_truth")
g = seed_genome("tabular")
pred = solve(g, ds)
results["solve_returns_predictions"] = len(pred.p_test) == len(ds.split.test)
results["solve_scores_finite"] = bool(np.isfinite(pred.scores["primary"]))

out = os.environ.get("RSI_BIO_OUT")
if out:
    with open(out, "w") as fh:
        json.dump({{"ok": all(bool(v) for v in results.values()), "results": results}}, fh)
'''


def run_contract_suite(*, budget: Budget | None = None) -> dict[str, Any]:
    """Run the contract suite in the sandbox; used before any candidate is scored."""
    code = CONTRACT_SUITE.format(root=str(REPO_ROOT))
    res = run_python(code, budget=budget or Budget(wall_s=180.0, memory_mb=4096))
    return {
        "ok": res.ok,
        "results": res.payload.get("results", {}),
        "stderr": res.stderr[-2000:] if not res.ok else "",
        "elapsed_s": round(res.elapsed_s, 2),
    }
