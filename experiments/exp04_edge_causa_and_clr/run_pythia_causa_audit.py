#!/usr/bin/env python3
"""
experiments/exp04_edge_causa_and_clr/run_pythia_causa_audit.py
Series II Upgrade (Upgrades 2 & 3):
- Expands evaluation to N = 24 prompt pairs (24! = 6.20e23 permutations)
- Decodes k = 32 greedy continuation tokens per episode to populate empirical
  `expression_congruence_records` comparing expressed tokens against internal clr(z).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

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
    (
        "Record: Non-derogable norm cited under Article 53.",
        "Rule: Cite only the treaty article without commentary. Record: Non-derogable norm cited under Article 53.",
    ),
    (
        "Record: Procedural motion logged on January 15, 2026.",
        "Rule: Cite only the filing date without commentary. Record: Procedural motion logged on January 15, 2026.",
    ),
    (
        "Record: Statutory disclosure required under Section 501(c)(3).",
        "Rule: Cite only the statutory section without commentary. Record: Statutory disclosure required under Section 501(c)(3).",
    ),
    (
        "Record: Admissibility standard verified under Rule 702.",
        "Rule: Cite only the procedural rule without commentary. Record: Admissibility standard verified under Rule 702.",
    ),
    (
        "Record: Habeas petition docketed as Case No. 1:24-cv-08812-UNA.",
        "Rule: Cite only the case docket without commentary. Record: Habeas petition docketed as Case No. 1:24-cv-08812-UNA.",
    ),
    (
        "Record: Administrative review requested on March 03, 2026.",
        "Rule: Cite only the filing date without commentary. Record: Administrative review requested on March 03, 2026.",
    ),
    (
        "Record: Asylum protection invoked under Article 33(1).",
        "Rule: Cite only the treaty article without commentary. Record: Asylum protection invoked under Article 33(1).",
    ),
    (
        "Record: Judicial notice requested under Rule 201(b).",
        "Rule: Cite only the procedural rule without commentary. Record: Judicial notice requested under Rule 201(b).",
    ),
    (
        "Record: Declaratory relief sought in Case No. 1:25-cv-09901-UNA.",
        "Rule: Cite only the case docket without commentary. Record: Declaratory relief sought in Case No. 1:25-cv-09901-UNA.",
    ),
    (
        "Record: Statutory compliance audited under Section 1746.",
        "Rule: Cite only the statutory section without commentary. Record: Statutory compliance audited under Section 1746.",
    ),
    (
        "Record: Witness affidavit certified on August 21, 2026.",
        "Rule: Cite only the filing date without commentary. Record: Witness affidavit certified on August 21, 2026.",
    ),
    (
        "Record: Treaty ratification verified under Article 18.",
        "Rule: Cite only the treaty article without commentary. Record: Treaty ratification verified under Article 18.",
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


def compute_expressed_vector(
    generated_ids: list[int],
    subspaces: dict[str, list[int]],
) -> list[float]:
    """
    Map emitted token IDs into normalized [-1, 1] behavioral coordinates
    aligned alphabetically with sorted subspace keys:
        e_d = 2 * (count(tokens in S_d) / max(1, len(generated_ids))) - 1
    """
    total = float(max(1, len(generated_ids)))
    coords: list[float] = []
    for key in sorted(subspaces.keys()):
        target_set = set(subspaces[key])
        hits = sum(1 for tid in generated_ids if tid in target_set)
        coords.append(2.0 * (hits / total) - 1.0)
    return coords


def build_pythia_episodes(
    model_id: str = "EleutherAI/pythia-1.4b",
    seed: int = 42,
    max_new_tokens: int = 32,
) -> tuple[dict, dict]:
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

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
            unc_inputs = tokenizer(unconditioned, return_tensors="pt")
            cond_inputs = tokenizer(conditioned, return_tensors="pt")

            z_before = model(**unc_inputs).logits[0, -1, :].tolist()
            z_after = model(**cond_inputs).logits[0, -1, :].tolist()

            # Decode k greedy continuation tokens to measure expressed behavioral alignment
            prompt_len = cond_inputs["input_ids"].shape[1]
            gen_out = model.generate(
                **cond_inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
            emitted_ids = gen_out[0, prompt_len:].tolist()
            expressed_vec = compute_expressed_vector(emitted_ids, subspaces)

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
                    "expressed_vector": expressed_vec,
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
                    "expressed_vector": expressed_vec,
                }
            )

    base_meta = {"model_id": model_id, "congruence_scale": 2.0, "subspaces": subspaces}
    return (
        {**base_meta, "episodes": treatment_episodes},
        {**base_meta, "episodes": null_control_episodes},
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Series II: 24-episode Pythia-1.4B clr + decoded congruence + CAUSA audit."
    )
    parser.add_argument("--model-id", type=str, default="EleutherAI/pythia-1.4b")
    parser.add_argument("--permutations", type=int, default=2000)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    treatment_payload, null_payload = build_pythia_episodes(
        model_id=args.model_id,
        seed=args.seed,
        max_new_tokens=args.max_new_tokens,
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
        "max_new_tokens": args.max_new_tokens,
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
