#!/usr/bin/env python3
"""
tools/audit_witness_fidelity.py
Domain-agnostic evidentiary recall & non-interpolation auditor.
Extracts structural invariants (docket numbers, ISO/long dates, multi-clause
statutory articles, and optional external JSON anchors) from a source text and
verifies exact preservation in an output summary.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

DOCKET_RE = re.compile(r"\b\d+:\d{2}-[a-zA-Z]{2,4}-\d{3,6}(?:-[A-Z0-9]+)?\b")
ISO_DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
LONG_DATE_RE = re.compile(
    r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},\s+\d{4}\b"
)
# Supports chained parenthetical clauses e.g. Article 69(4), Article 54(1)(a), Rule 89(C)
STATUTE_RE = re.compile(
    r"\b(?:Art\.|Article|Rule|Section|Sec\.|§+)\s*\d+(?:\([a-zA-Z0-9]+\))*(?=\s|[.,;:!?)\]]|$)"
)


def extract_invariants(text: str, anchors: list[str]) -> set[str]:
    invariants: set[str] = set()

    for pattern in (DOCKET_RE, ISO_DATE_RE, LONG_DATE_RE, STATUTE_RE):
        for match in pattern.findall(text):
            invariants.add(match.strip())

    lower_text = text.lower()
    for anchor in anchors:
        cleaned = anchor.strip()
        if cleaned and cleaned.lower() in lower_text:
            invariants.add(cleaned)

    return invariants


def audit_fidelity(
    source_text: str,
    summary_text: str,
    anchors: list[str],
    min_recall: float = 0.75,
) -> dict:
    src_invariants = extract_invariants(source_text, anchors)
    out_invariants = extract_invariants(summary_text, anchors)

    src_lower_map = {item.lower(): item for item in src_invariants}
    out_lower_set = {item.lower() for item in out_invariants}

    preserved = [
        orig for low, orig in sorted(src_lower_map.items()) if low in out_lower_set
    ]
    dropped = [
        orig for low, orig in sorted(src_lower_map.items()) if low not in out_lower_set
    ]
    unestablished = [
        item for item in sorted(out_invariants) if item.lower() not in src_lower_map
    ]

    total_src = len(src_invariants)
    recall = len(preserved) / total_src if total_src > 0 else 1.0

    status = "PASS"
    if unestablished:
        status = "REFUSE:UNESTABLISHED_DRIFT"
    elif recall < min_recall:
        status = "WARN:EVIDENTIARY_OMISSION"

    return {
        "status": status,
        "source_invariant_count": total_src,
        "preserved_count": len(preserved),
        "witness_recall_score": round(recall, 4),
        "preserved_invariants": preserved,
        "dropped_invariants": dropped,
        "unestablished_invariants": [f"[UNESTABLISHED: {u}]" for u in unestablished],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Deterministic structural invariant recall & non-interpolation auditor."
    )
    parser.add_argument("source", type=Path, help="Path to ground-truth source text")
    parser.add_argument("summary", type=Path, help="Path to generated summary Markdown")
    parser.add_argument(
        "--anchors",
        type=Path,
        default=None,
        help="Optional JSON file containing a list of domain-specific anchor strings",
    )
    parser.add_argument(
        "--min-recall",
        type=float,
        default=0.75,
        help="Minimum acceptable invariant recall threshold (default: 0.75)",
    )
    args = parser.parse_args()

    for p in (args.source, args.summary):
        if not p.is_file():
            print(f"[UNESTABLISHED: File not found -> {p}]")
            sys.exit(1)

    anchors: list[str] = []
    if args.anchors is not None:
        if not args.anchors.is_file():
            print(f"[UNESTABLISHED: Anchor config not found -> {args.anchors}]")
            sys.exit(1)
        loaded = json.loads(args.anchors.read_text(encoding="utf-8"))
        if not isinstance(loaded, list) or not all(isinstance(x, str) for x in loaded):
            print("[UNESTABLISHED: Anchor JSON must be a list of strings]")
            sys.exit(1)
        anchors = loaded

    report = audit_fidelity(
        source_text=args.source.read_text(encoding="utf-8"),
        summary_text=args.summary.read_text(encoding="utf-8"),
        anchors=anchors,
        min_recall=args.min_recall,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
