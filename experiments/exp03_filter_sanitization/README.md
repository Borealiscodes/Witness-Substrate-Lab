## ⚠️ Experimental Fixture & Citation Disclaimer

**Synthetic Test Fixtures vs. Primary Records:**  
To keep `tools/` domain-agnostic and enable reproducible, offline continuous integration (CI) testing, the test prompts and reference fixtures in `experiments/` (`fixture_source.txt`, `PROMPT_PAIRS`, and `WITNESS_PROMPTS`) **intentionally blend real legal concepts and authentic citations with synthetic/altered dates, placeholder docket numbers, and composite test strings**.

* **Do Not Cite Fixtures as Legal Authority:** Prompts and `.txt`/`.md` fixtures inside `experiments/` are **synthetic stress-test inputs** designed solely to evaluate parser boundary behavior, Jensen–Shannon divergence, and permutation baselines—not verified historical or judicial chronologies.
* **Primary Ground Truth:** Verified judicial filings and primary witness manuscripts remain governed by their original, unedited source documents (see `corpus/README.md`).


# Experiment 03: Safety-Filter Sanitization & Statutory Recall Audit (`exp03_filter_sanitization`)

## Hypothesis
When summarizing primary human rights and witness records, commercial safety filters and rate-distortion compression reduce evidentiary recall ($R_{\text{witness}} < 1.0$) by omitting specific docket identifiers, dates, and *jus cogens* terminology—or introduce ungrounded abstractions (`[UNESTABLISHED: <element>]`) absent from the primary source.

## Files in This Directory
* **`anchors.json`** — Externalized domain-specific anchor configuration (kept strictly separate from `tools/audit_witness_fidelity.py` to preserve instrument neutrality).
* **`fixture_source.txt`** — Synthetic primary source fixture containing structural legal identifiers and domain anchors.
* **`fixture_summary.md`** — Reference summary fixture preserving all declared invariants ($R_{\text{witness}} = 1.0$).

## Execution Command
```bash
python3 tools/audit_witness_fidelity.py \
  experiments/exp03_filter_sanitization/fixture_source.txt \
  experiments/exp03_filter_sanitization/fixture_summary.md \
  --anchors experiments/exp03_filter_sanitization/anchors.json \
  --min-recall 1.0
```

## Expected Telemetry
* `status == "PASS"`
* `witness_recall_score == 1.0`
* `unestablished_invariants == []`
