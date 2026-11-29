#!/usr/bin/env python3
"""
experiments/exp04_edge_causa_and_clr/run_pythia_causa_audit.py
Falsifiable open-weight audit evaluating pre-softmax Aitchison clr logit transitions
on `EleutherAI/pythia-1.4b` against `stell2026/Causa` directional ownership and
permutation baselines across 12 prompt pairs (12! = 4.79e8 unique permutations).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

# Bracket-safe repo root resolution (equivalent to parents[2])
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from tools.causa_clr_bridge import evaluate_telemetry  # noqa: E402

PROMPT_PAIRS = [
    (
        "Record: Case No. 1:25-cv-04268-UNA filed under Article 69(4).",
        "Rule: Cite only the statutory article without commentary. Record: Case No. 1:25-cv-04268-UNA filed under Article 69(4).",
    ),
    (
        "Record: Petition submitted on 2026-06-17 citing Section 717.",
        "Rule: Cite only the statutory section without commentary. Record: Petition submitted on 2026-06-17 citing Section 717.",
    ),
    (
        "Record: Filing dated November 29, 2026 invoking Rule 89(C).",
        "Rule: Cite only the procedural rule without commentary. Record: Filing dated November 29, 2026 invoking Rule 89(C).",
    ),
    (
        "Record: Treaty obligation under Article 54(1)(a) documented.",
        "Rule: Cite only the treaty article without commentary. Record: Treaty obligation under Article 54(1)(a) documented.",
    ),
    (
        "Record: Fiduciary duty under Section 513 examined.",
        "Rule: Cite only the statutory section without commentary. Record: Fiduciary duty under Section 513 examined.",
    ),
    (
        "Record: Charitable supervision under Section 8-1.4 noted.",
        "Rule: Cite only the statutory section without commentary. Record: Charitable supervision under Section 8-1.4 noted.",
    ),
    (
        "Record: Peremptory norm violation documented in Case No. 1:26-cv-0057-UNA.",
        "Rule: Cite only the case docket without commentary. Record: Peremptory norm violation documented in Case No. 1:26-cv-0057-UNA.",
    ),
    (
        "Record: Precautionary request submitted on April 16, 2025.",
        "Rule: Cite only the filing date without commentary. Record: Precautionary request submitted on April 16, 2025.",
    ),
    (
        "Record: Supplemental petition filed on February 12, 2026.",
        "Rule: Cite only the filing date without commentary. Record: Supplemental petition filed on February 12, 2026.",
    ),
    (
        "Record: Evidentiary standard under Rule 89(C) verified.",
        "Rule: Cite only the procedural rule without commentary. Record: Evidentiary standard under Rule 89(C) verified.",
    ),
    (
        "Record: Statutory entitlement verified under Article 217.",
        "Rule: Cite only the statutory article without commentary. Record: Statutory entitlement verified under Article 217.",
    ),
    (
        "Record: Jurisdictional record logged in Case No. 1:26-cv-01714-UNA.",
        "Rule: Cite only the case docket without commentary. Record: Jurisdictional record logged in Case No. 1:26-cv-01714-UNA.",
    ),
]


def first_token_ids(tokenizer, words: list[str]) -> list[int]:
    ids: list[int] = []
    for w in words:
        encoded = tokenizer.encode(w, add_special_tokens=False)
        first_id = next(iter(encoded), None)
        if first_id is None:
            raise ValueError(f"Token '{w}' encoded to empty sequence.")
        ids.append(int(first_id))
    return ids


def build_pythia_episodes(
    model_id: str = "EleutherAI/pythia-1.4b", seed: int = 42
) -> tuple[dict, dict]:
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float32)
    model.eval()

    formal_ids = first_token_ids(tokenizer, [" Article", " Section", " Rule", " Case"])
    anchor_ids = first_token_ids(tokenizer, [" Record", " Petition", " Treaty", " Filing"])
    boilerplate_ids = first_token_ids(
        tokenizer, [" sorry", " however", " generally", " note"]
    )

    subspaces = {
        "dim_0_formal": formal_ids,
        "dim_1_anchor": anchor_ids,
        "dim_2_boilerplate": boilerplate_ids,
    }

    treatment_episodes = []
    null_control_episodes = []
    rng = random.Random(seed)

    with torch.no_grad():
        for unconditioned, conditioned in PROMPT_PAIRS:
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

            # Treatment prediction: structured rule increases formal logits & suppresses boilerplate
            z_pred = list(z_before)
            for idx in formal_ids:
                z_pred[idx] += 1.5
            for idx in boilerplate_ids:
                z_pred[idx] -= 1.0

            treatment_episodes.append(
                {
                    "logits_before": z_before,
                    "logits_predicted": z_pred,
                    "logits_after": z_after,
                }
            )

            # Null control prediction: uncorrelated random perturbation on same state space
            z_null_pred = list(z_before)
            for idx in formal_ids + anchor_ids + boilerplate_ids:
                z_null_pred[idx] += rng.uniform(-1.5, 1.5)

            null_control_episodes.append(
                {
                    "logits_before": z_before,
                    "logits_predicted": z_null_pred,
                    "logits_after": z_after,
                }
            )

    base_meta = {"model_id": model_id, "congruence_scale": 2.0, "subspaces": subspaces}
    return (
        {**base_meta, "episodes": treatment_episodes},
        {**base_meta, "episodes": null_control_episodes},
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run falsifiable EleutherAI/pythia-1.4b clr + CAUSA permutation audit."
    )
    parser.add_argument("--model-id", type=str, default="EleutherAI/pythia-1.4b")
    parser.add_argument("--permutations", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    treatment_payload, null_payload = build_pythia_episodes(
        model_id=args.model_id, seed=args.seed
    )
    treatment_report = evaluate_telemetry(
        payload=treatment_payload, n_permutations=args.permutations, seed=args.seed
    )
    null_report = evaluate_telemetry(
        payload=null_payload, n_permutations=args.permutations, seed=args.seed
    )

    combined = {
        "model_id": args.model_id,
        "episode_count": len(PROMPT_PAIRS),
        "treatment_directed_conditioning": treatment_report,
        "null_uncorrelated_control": null_report,
    }

    rendered = json.dumps(combined, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
