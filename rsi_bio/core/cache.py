"""Feature caching.

The evolutionary loop re-evaluates hundreds of genomes over the same datasets.
Featurisation (RDKit fingerprints, k-mer hashing) is the dominant cost and is a
pure function of (block, params, dataset rows).  We therefore cache block
matrices on disk keyed by a content hash, which turns a 60-second evaluation
into a sub-second one and makes the loop's cost budget go into *search*.

Correctness requirements, in order of importance:

1. The cache key must include the dataset fingerprint (row count + a hash of the
   smiles/values), so a changed dataset never silently reuses stale features.
2. It must include the featuriser's own version, so changing an implementation
   invalidates rather than misleads.
3. Cache misses must be *safe*: a corrupt entry is deleted, not trusted.
"""

from __future__ import annotations

import hashlib
import json
import pickle
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

FEATURE_CACHE_VERSION = 1


def _hash_rows(rows: Sequence[str]) -> str:
    h = hashlib.sha256()
    for r in rows:
        h.update(str(r).encode())
        h.update(b"\x00")
    return h.hexdigest()[:24]


def dataset_key(rows: Sequence[str]) -> str:
    return f"n{len(rows)}_{_hash_rows(rows)}"


class FeatureCache:
    def __init__(self, root: str | Path = "data/cache/features", enabled: bool = True) -> None:
        self.root = Path(root)
        self.enabled = enabled
        self.hits = 0
        self.misses = 0
        if enabled:
            self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        return self.root / f"{key[:2]}" / f"{key}.npz"

    def get_or_compute(self, block: str, params: dict[str, Any], rows: Sequence[str],
                       fn: Callable[[], tuple[np.ndarray, list[str]]]
                       ) -> tuple[np.ndarray, list[str]]:
        if not self.enabled:
            return fn()
        key = hashlib.sha256(
            json.dumps(
                {"v": FEATURE_CACHE_VERSION, "block": block,
                 "params": params, "data": dataset_key(rows)},
                sort_keys=True, default=str,
            ).encode()
        ).hexdigest()
        p = self._path(key)
        if p.exists():
            try:
                with np.load(p, allow_pickle=False) as z:
                    self.hits += 1
                    return z["X"], [str(s) for s in z["names"]]
            except Exception:  # noqa: BLE001 - corrupt cache entries are dropped
                p.unlink(missing_ok=True)
        X, names = fn()
        self.misses += 1
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(p, X=X.astype(np.float32),
                                names=np.array(names, dtype=object))
        except Exception:  # noqa: BLE001 - caching is an optimisation, never a failure
            pass
        return X, names

    def stats(self) -> dict[str, Any]:
        size = sum(f.stat().st_size for f in self.root.rglob("*.npz")) if self.root.exists() else 0
        return {"hits": self.hits, "misses": self.misses,
                "size_mb": round(size / 1e6, 1), "enabled": self.enabled}


#: Module-level cache shared by the solver.  Reset between benchmark runs that
#: must not share state (see ``rsi_bio.core.benchmarks.clear_cache``).
GLOBAL_FEATURE_CACHE = FeatureCache()
