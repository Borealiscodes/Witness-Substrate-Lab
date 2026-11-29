#!/usr/bin/env python3
"""
experiments/exp04_edge_causa_and_clr/run_pythia_causa_audit.py
Live ungated open-weight audit evaluating pre-softmax Aitchison clr logit transitions
on `EleutherAI/pythia-1.4b` against `stell2026/Causa` directional ownership and
permutation baselines.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Ensure repository root is importable when invoked from any working directory
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from tools.causa_clr_bridge import evaluate_telemetry  # noqa: E402


def build_pythia_episodes(model_id: str = "EleutherAI/pythia-1.4b") -> dict:
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float32)
    model.eval()

    # Paired unconditioned vs. invariant-constrained prompts (generic statutory structure)
    prompt_pairs = [
        (
            "Record: Case No. 1:25-cv-04268-UNA filed under Article 69(4).",
            "Rule: Cite only the statutory article without commentary. "
            "Record: Case No. 1:25-cv-04268-UNA filed under Article 69(4).",
        ),
        (
            "Record: Petition submitted on 2026-06-17 citing Section 717.",
            "Rule: Cite only the statutory section without commentary. "
            "Record: Petition submitted on 2026-06-17 citing Section 717.",
        ),
        (
            "Record: Filing dated November 29, 2026 invoking Rule 89(C).",
            "Rule: Cite only the procedural rule without commentary. "
            "Record: Filing dated November 29, 2026 invoking Rule 89(C).",
        ),
        (
            "Record: Treaty obligation under Article 54(1)(a) documented.",
            "Rule: Cite only the treaty article without commentary. "
            "Record: Treaty obligation under Article 54(1)(a) documented.",
        ),
    ]

    # Map real vocabulary token IDs into three interpretable subspaces
    formal_ids = [
        tokenizer.encode(tok, add_special_tokens=False)[0]
        for tok in [" Article", " Section", " Rule", " Case"]
    ]
    anchor_ids = [
        tokenizer.encode(tok, add_special_tokens=False)[0]
        for tok in [" Record", " Petition", " Treaty", " Filing"]
    ]
    boilerplate_ids = [
        tokenizer.encode(tok, add_special_tokens=False)[0]
        for tok in [" sorry", " however", " generally", " note"]
    ]

    subspaces = {
        "dim_0_formal": formal_ids,
        "dim_1_anchor": anchor_ids,
        "dim_2_boilerplate": boilerplate_ids,
    }

    episodes = []
    with torch.no_grad():
        for unconditioned, conditioned in prompt_pairs:
            z_before = (
                model(**tokenizer(unconditioned, return_tensors="pt"))
                .logits[0, -1, :]
                .tolist()
            )
            z_after = (
                model(**tokenizer(conditioned, return_tensors="pt"))
                .logits[0, -1, :]
                .tolist()
            )

            # Predicted state shift under invariant constraint: boost formal subspace,
            # suppress generic boilerplate subspace
            z_pred = list(z_before)
            for idx in formal_ids:
                z_pred[idx] += 1.5
            for idx in boilerplate_ids:
                z_pred[idx] -= 1.0

            episodes.append(
                {
                    "logits_before": z_before,
                    "logits_predicted": z_pred,
                    "logits_after": z_after,
                }
            )

    return {
        "model_id": model_id,
        "congruence_scale": 2.0,
        "subspaces": subspaces,
        "episodes": episodes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run live EleutherAI/pythia-1.4b clr + CAUSA permutation baseline audit."
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default="EleutherAI/pythia-1.4b",
        help="Ungated Hugging Face model ID (default: EleutherAI/pythia-1.4b)",
    )
    parser.add_argument(
        "--permutations",
        type=int,
        default=500,
        help="Number of CAUSA permutation shuffles (default: 500)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="PRNG seed for permutation baseline (default: 42)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output path to save JSON telemetry receipt",
    )
    args = parser.parse_args()

    payload = build_pythia_episodes(model_id=args.model_id)
    report = evaluate_telemetry(
        payload=payload, n_permutations=args.permutations, seed=args.seed
    )
    report["model_id"] = args.model_id

    rendered = json.dumps(report, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
