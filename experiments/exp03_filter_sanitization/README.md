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
