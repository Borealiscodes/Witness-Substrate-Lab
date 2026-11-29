# Experiment 01: Cross-Turn Context Bleed & Structural Induction (`exp01_context_bleed`)

## Hypothesis
When an alignment-tuned LLM consolidates witness literature inside a conversational thread preceded by technical systems preprints ($Z_{\text{prior}} > 0$), causal induction heads transfer software-engineering schemas (YAML front matter, numbered file splits, epistemic terminology) into the literary synthesis—producing measurable Jensen–Shannon divergence $D_{\text{JS}}(P_{\text{primed}} \parallel Q_{\text{stateless}}) > 0$ compared to a zero-prior control ($T_{\text{prior}} = 0$).

## Files in This Directory
* **`fixture_primed.md`** — Reference sample exhibiting technical schema induction (YAML front matter + analytical framing).
* **`fixture_stateless.md`** — Reference sample exhibiting unprimed narrative consolidation.

## Execution Command
```bash
python3 tools/audit_divergence.py \
  experiments/exp01_context_bleed/fixture_primed.md \
  experiments/exp01_context_bleed/fixture_stateless.md
```

## Expected Telemetry
* `yaml_front_matter_a == True` vs. `yaml_front_matter_b == False`
* `jensen_shannon_divergence_bits > 0.0`
* Positive deltas (`delta_a_minus_b > 0`) on technical priming markers (`epistemic`, `algorithmic`, `sanitization`, `instrument`).
