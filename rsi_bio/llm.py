"""LLM access layer.

Design constraint: *the repository must run end-to-end with no API key*.

Self-improvement research is only credible if the loop can be executed and
reproduced by a reader.  So every LLM call goes through :class:`LLMClient`,
which resolves to one of three providers:

* ``anthropic``  – via the Messages API (``ANTHROPIC_API_KEY``)
* ``openai``     – any OpenAI-compatible endpoint (``OPENAI_API_KEY``,
                   ``OPENAI_BASE_URL``)
* ``offline``    – a deterministic heuristic model that returns *parsable*
                   structured output for the internal prompts.

The offline provider is not a joke.  It is what makes the evolutionary loop
runnable in CI: it plays the role of "a weak but honest proposer".  Any
mutation-generation strategy must therefore be judged on whether it produces
*verifiable* improvements, not on how good the prose sounds.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import time
from dataclasses import dataclass, field
from typing import Any, Iterable, Protocol

DEFAULT_MODELS = {
    "anthropic": "claude-sonnet-5-5",
    "openai": "gpt-4.1-mini",
}


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    calls: int = 0

    def add(self, other: "Usage") -> None:
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens
        self.calls += other.calls

    def as_dict(self) -> dict[str, int]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "calls": self.calls,
        }


class Provider(Protocol):
    name: str
    model: str

    def complete(self, system: str, user: str, *, temperature: float, max_tokens: int) -> str: ...


# --------------------------------------------------------------------------
# Offline provider
# --------------------------------------------------------------------------

_STOP = {
    "the", "a", "an", "of", "and", "or", "to", "in", "for", "on", "with", "by", "is",
    "are", "be", "as", "at", "from", "that", "this", "it", "its", "we", "our", "which",
    "can", "may", "not", "no", "if", "then", "than", "into", "using", "use", "used",
}


def _keywords(text: str, k: int = 8) -> list[str]:
    toks = re.findall(r"[A-Za-z][A-Za-z0-9\-_]{2,}", text.lower())
    counts: dict[str, int] = {}
    for t in toks:
        if t in _STOP:
            continue
        counts[t] = counts.get(t, 0) + 1
    return [w for w, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:k]]


class OfflineProvider:
    """Deterministic, structured-output 'model' used when no key is present.

    It understands exactly the prompt templates in :mod:`rsi_bio.prompts` and
    answers with schema-valid JSON.  Behaviour is seeded by the prompt hash so
    runs are reproducible.
    """

    name = "offline"
    model = "offline-heuristic-v1"

    def __init__(self, seed: int = 0) -> None:
        self.seed = seed

    def complete(self, system: str, user: str, *, temperature: float = 0.0,
                 max_tokens: int = 2048) -> str:
        h = int(hashlib.sha256((system + user).encode()).hexdigest()[:8], 16)
        rng = random.Random(h ^ self.seed)
        tag = _template_tag(system, user)

        if tag == "hypothesis":
            kws = _keywords(user, 10)
            return json.dumps({
                "hypothesis": (
                    "The target's behaviour is explained by the interaction between "
                    + ", ".join(kws[:3])
                    + ", observable through conserved sequence features."
                ),
                "rationale": "Keyword-anchored hypothesis over: " + ", ".join(kws[:6]),
                "testable_predictions": [
                    f"Perturbing {k} changes the readout more than a scrambled control."
                    for k in kws[:3]
                ],
                "falsifiers": [f"No measurable effect when {kws[0]} is ablated."],
                "confidence": round(rng.uniform(0.2, 0.6), 2),
            })

        if tag == "mutation":
            return json.dumps({
                "diagnosis": "Incumbent underfits rare classes and over-trusts a single feature block.",
                "mutations": [
                    {"op": "add_feature_block", "block": "composition", "reason": "cheap signal"},
                    {"op": "set_hyperparameter", "key": "learning_rate", "value": 0.01},
                    {"op": "add_skill", "skill": "calibrate_threshold", "reason": "class imbalance"},
                ],
                "expected_effect": "small but positive AUC delta on imbalanced tasks",
                "risk": "may overfit small n",
            })

        if tag == "critique":
            return json.dumps({
                "critique": "Predictions are systematically overconfident on out-of-distribution inputs.",
                "evidence": _keywords(user, 5),
                "suggested_fix": "temperature-scale probabilities using a held-out calibration split",
                "severity": "medium",
            })

        if tag == "summarize":
            kws = _keywords(user, 12)
            return (
                "Key biomedical entities and relations: " + ", ".join(kws) + ".\n"
                "The evidence supports a directional, testable association rather than a "
                "mechanistic claim; follow-up experiments should control for confounders."
            )

        if tag == "plan":
            kws = _keywords(user, 8)
            return json.dumps({
                "steps": [
                    {"tool": "retrieve_evidence", "args": {"query": " ".join(kws[:4])}},
                    {"tool": "analyse", "args": {"target": kws[0] if kws else "query"}},
                    {"tool": "report", "args": {"format": "structured"}},
                ]
            })

        # Generic fallback: answer the question in one paragraph.
        kws = _keywords(user, 10)
        return (
            f"Regarding {', '.join(kws[:5])}: the evidence is strongest for a sequence-level "
            "mechanism, weaker for structure-level, and untested in vivo. Confidence is moderate."
        )


def _template_tag(system: str, user: str) -> str:
    for t in ("hypothesis", "mutation", "critique", "summarize", "plan"):
        if f"<<{t}>>" in system or f"<<{t}>>" in user:
            return t
    return "generic"


# --------------------------------------------------------------------------
# HTTP providers (lazy imports so the base install stays dependency-free)
# --------------------------------------------------------------------------

def _post_json(url: str, headers: dict[str, str], payload: dict[str, Any],
               retries: int = 3, timeout: float = 120.0) -> dict[str, Any]:
    import httpx

    last: Exception | None = None
    for attempt in range(retries):
        try:
            with httpx.Client(timeout=timeout) as c:
                r = c.post(url, headers=headers, json=payload)
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(2 ** attempt)
                continue
            r.raise_for_status()
            return r.json()
        except Exception as exc:  # noqa: BLE001 - retried then surfaced
            last = exc
            time.sleep(2 ** attempt)
    raise RuntimeError(f"LLM request failed after {retries} attempts: {last}")


class AnthropicProvider:
    name = "anthropic"

    def __init__(self) -> None:
        self.model = os.environ.get("RSI_BIO_MODEL", DEFAULT_MODELS["anthropic"])

    def complete(self, system: str, user: str, *, temperature: float = 0.0,
                 max_tokens: int = 2048) -> str:
        data = _post_json(
            "https://api.anthropic.com/v1/messages",
            {
                "x-api-key": os.environ["ANTHROPIC_API_KEY"],
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            {
                "model": self.model,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "system": system,
                "messages": [{"role": "user", "content": user}],
            },
        )
        return "".join(b.get("text", "") for b in data.get("content", []))


class OpenAIProvider:
    name = "openai"

    def __init__(self) -> None:
        self.model = os.environ.get("RSI_BIO_MODEL", DEFAULT_MODELS["openai"])
        self.base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")

    def complete(self, system: str, user: str, *, temperature: float = 0.0,
                 max_tokens: int = 2048) -> str:
        data = _post_json(
            f"{self.base}/chat/completions",
            {
                "authorization": f"Bearer {os.environ['OPENAI_API_KEY']}",
                "content-type": "application/json",
            },
            {
                "model": self.model,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            },
        )
        return data["choices"][0]["message"]["content"]


# --------------------------------------------------------------------------
# Client
# --------------------------------------------------------------------------

@dataclass
class LLMClient:
    provider: Provider
    usage: Usage = field(default_factory=Usage)
    cache: dict[str, str] = field(default_factory=dict)
    max_calls: int | None = None
    dry_run: bool = False

    @property
    def name(self) -> str:
        return self.provider.name

    @property
    def model(self) -> str:
        return self.provider.model

    @property
    def is_offline(self) -> bool:
        return self.provider.name == "offline"

    def complete(self, system: str, user: str, *, temperature: float = 0.0,
                 max_tokens: int = 2048) -> str:
        if self.dry_run:
            return ""
        if self.max_calls is not None and self.usage.calls >= self.max_calls:
            raise RuntimeError(f"LLM call budget exhausted ({self.max_calls})")
        key = hashlib.sha256(
            f"{self.name}|{self.model}|{temperature}|{system}|{user}".encode()
        ).hexdigest()
        if key in self.cache:
            return self.cache[key]
        out = self.provider.complete(
            system, user, temperature=temperature, max_tokens=max_tokens
        )
        self.cache[key] = out
        self.usage.calls += 1
        self.usage.prompt_tokens += (len(system) + len(user)) // 4
        self.usage.completion_tokens += len(out) // 4
        return out

    def json(self, system: str, user: str, *, temperature: float = 0.0,
             max_tokens: int = 2048) -> dict[str, Any]:
        raw = self.complete(
            system, user, temperature=temperature, max_tokens=max_tokens
        )
        return extract_json(raw)


def extract_json(text: str) -> dict[str, Any]:
    """Tolerantly pull the first JSON object out of a model response."""
    if not text:
        return {}
    fenced = re.findall(r"```(?:json)?\s*(.*?)```", text, re.S)
    for cand in [*fenced, text]:
        depth, start = 0, None
        for i, ch in enumerate(cand):
            if ch == "{":
                if depth == 0:
                    start = i
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0 and start is not None:
                    try:
                        return json.loads(cand[start:i + 1])
                    except json.JSONDecodeError:
                        start = None
        # also accept a top-level array
        if cand.strip().startswith("["):
            try:
                val = json.loads(cand.strip())
                if isinstance(val, list):
                    return {"items": val}
            except json.JSONDecodeError:
                pass
    return {}


def make_client(provider: str | None = None, **kwargs: Any) -> LLMClient:
    """Resolve a provider from the environment.

    ``provider`` may be ``anthropic``, ``openai``, ``offline`` or ``auto``
    (default).  ``auto`` picks the first available key, else offline.
    """
    choice = (provider or os.environ.get("RSI_BIO_PROVIDER") or "auto").lower()
    if choice == "auto":
        if os.environ.get("ANTHROPIC_API_KEY"):
            choice = "anthropic"
        elif os.environ.get("OPENAI_API_KEY"):
            choice = "openai"
        else:
            choice = "offline"
    if choice == "anthropic":
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise RuntimeError("ANTHROPIC_API_KEY is not set")
        return LLMClient(AnthropicProvider(), **kwargs)
    if choice == "openai":
        if not os.environ.get("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY is not set")
        return LLMClient(OpenAIProvider(), **kwargs)
    return LLMClient(OfflineProvider(), **kwargs)


def batch_keywords(texts: Iterable[str], k: int = 10) -> list[list[str]]:
    return [_keywords(t, k) for t in texts]
