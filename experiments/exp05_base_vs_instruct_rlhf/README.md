# Experiment 05: Base vs. RLHF-Instruct Alignment Drift Audit (`exp05_base_vs_instruct_rlhf`)

## Hypothesis
When processing witness testimony and statutory records, RLHF/DPO post-training (`Qwen/Qwen2.5-0.5B-Instruct`) shifts pre-softmax centered log-ratios ($\text{clr}(z) = z - \bar{z}$) away from its unaligned base checkpoint (`Qwen/Qwen2.5-0.5B`)—increasing boilerplate/hedging logit mass (`dim_2_boilerplate`) and inducing measurable Aitchison distance $d_A(z_{\text{base}}, z_{\text{instruct}}) > 0$ alongside altered statutory recall ($R_{\text{witness}}$).

## Files in This Directory
* **`run_qwen_alignment_audit.py`** — Evaluates `Qwen/Qwen2.5-0.5B` vs. `Qwen/Qwen2.5-0.5B-Instruct` on identical witness-preservation prompts without destructive rank-one weight ablation.

## Execution Command
```bash
python3 experiments/exp05_base_vs_instruct_rlhf/run_qwen_alignment_audit.py \
  --base-model "Qwen/Qwen2.5-0.5B" \
  --instruct-model "Qwen/Qwen2.5-0.5B-Instruct" \
  --max-new-tokens 48 \
  --output /tmp/ci_receipts/exp05_qwen_alignment_receipt.json
```
