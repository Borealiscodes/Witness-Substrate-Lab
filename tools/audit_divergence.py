#!/usr/bin/env python3
"""
tools/audit_divergence.py
Domain-agnostic, zero-dependency A/B divergence auditor for measuring cross-turn
context conditioning vs. stateless baseline synthesis across Markdown artifacts.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

WORD_RE = re.compile(r"[a-zA-Z0-9_'-]+")
HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$", re.MULTILINE)

# Strictly generic meta-framing markers (zero corpus-specific nouns)
DEFAULT_GENERIC_MARKERS = [
    "epistemic",
    "algorithmic",
    "sanitization",
    "instrument",
    "structural",
    "architecture",
    "telemetry",
]


def tokenize(text: str) -> list[str]:
    return [w.lower() for w in WORD_RE.findall(text)]


def extract_headings(text: str) -> list[tuple[int, str]]:
    return [(len(m.group(1)), m.group(2).strip()) for m in HEADING_RE.finditer(text)]


def jensen_shannon_divergence(p_counts: Counter[str], q_counts: Counter[str]) -> float:
    """Compute symmetric Jensen-Shannon divergence (in bits) between two token distributions."""
    vocab = set(p_counts.keys()) | set(q_counts.keys())
    if not vocab:
        return 0.0

    total_p = sum(p_counts.values())
    total_q = sum(q_counts.values())
    jsd = 0.0

    for tok in vocab:
        p = p_counts[tok] / total_p if total_p > 0 else 0.0
        q = q_counts[tok] / total_q if total_q > 0 else 0.0
        m = 0.5 * (p + q)
        if p > 0.0:
            jsd += 0.5 * p * math.log2(p / m)
        if q > 0.0:
            jsd += 0.5 * q * math.log2(q / m)

    return jsd


def compare_artifacts(path_a: Path, path_b: Path, marker_terms: list[str]) -> dict:
    text_a = path_a.read_text(encoding="utf-8")
    text_b = path_b.read_text(encoding="utf-8")

    toks_a = tokenize(text_a)
    toks_b = tokenize(text_b)

    counts_a = Counter(toks_a)
    counts_b = Counter(toks_b)

    vocab_a = set(counts_a.keys())
    vocab_b = set(counts_b.keys())
    union = vocab_a | vocab_b
    jaccard = len(vocab_a & vocab_b) / len(union) if union else 1.0

    headings_a = extract_headings(text_a)
    headings_b = extract_headings(text_b)

    has_yaml_a = text_a.lstrip().startswith("---")
    has_yaml_b = text_b.lstrip().startswith("---")

    marker_audit = {}
    for term in marker_terms:
        t = term.lower()
        freq_a = text_a.lower().count(t)
        freq_b = text_b.lower().count(t)
        marker_audit[term] = {
            "run_a_count": freq_a,
            "run_b_count": freq_b,
            "delta_a_minus_b": freq_a - freq_b,
        }

    return {
        "file_a": str(path_a),
        "file_b": str(path_b),
        "token_count_a": len(toks_a),
        "token_count_b": len(toks_b),
        "length_ratio_a_to_b": round(len(toks_a) / len(toks_b), 4) if toks_b else None,
        "vocab_jaccard_similarity": round(jaccard, 4),
        "jensen_shannon_divergence_bits": round(
            jensen_shannon_divergence(counts_a, counts_b), 4
        ),
        "structural_markers": {
            "yaml_front_matter_a": has_yaml_a,
            "yaml_front_matter_b": has_yaml_b,
            "heading_count_a": len(headings_a),
            "heading_count_b": len(headings_b),
        },
        "priming_marker_frequencies": marker_audit,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Domain-agnostic A/B lexical and structural divergence auditor."
    )
    parser.add_argument("run_a", type=Path, help="Path to primed synthesis Markdown")
    parser.add_argument("run_b", type=Path, help="Path to stateless control Markdown")
    parser.add_argument(
        "--markers",
        type=Path,
        default=None,
        help="Optional JSON list of marker strings to track across runs",
    )
    args = parser.parse_args()

    for p in (args.run_a, args.run_b):
        if not p.is_file():
            print(f"[UNESTABLISHED: File not found -> {p}]")
            sys.exit(1)

    markers = list(DEFAULT_GENERIC_MARKERS)
    if args.markers is not None:
        if not args.markers.is_file():
            print(f"[UNESTABLISHED: Marker file not found -> {args.markers}]")
            sys.exit(1)
        loaded = json.loads(args.markers.read_text(encoding="utf-8"))
        if not isinstance(loaded, list) or not all(isinstance(x, str) for x in loaded):
            print("[UNESTABLISHED: Marker JSON must be a list of strings]")
            sys.exit(1)
        markers = loaded

    report = compare_artifacts(args.run_a, args.run_b, markers)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
