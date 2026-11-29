# Experiment 04: Open-Weight Aitchison $\text{clr}$ & `CAUSA` Causal Agency Audit (`exp04_edge_causa_and_clr`)

## Hypothesis
Unlike proprietary cloud interfaces where internal activations are hidden, ungated open-weight models (`EleutherAI/pythia-1.4b`, `Qwen/Qwen2.5-0.5B`) expose raw pre-softmax logits $z \in \mathbb{R}^{|V|}$. By projecting centered log-ratio vectors $\text{clr}(z) = z - \bar{z}$ into `stell2026/Causa` (`directional_ownership`, `expression_congruence`, and `permutation_baseline` across $N = 500\text{–}1{,}000$ shuffles), we can distinguish genuine prompt-driven causal transitions ($p < 0.05$) from geometric artefacts of the logit space without performing destructive rank-one refusal ablation on sub-1.5B weights.

## Files in This Directory
* **`run_pythia_causa_audit.py`** — CPU-compatible evaluation script running `EleutherAI/pythia-1.4b` (ungated Apache-2.0 checkpoint, zero API keys required) and exporting a deterministic `CAUSA` + $\text{clr}$ JSON receipt.

## Execution Commands

### 1. Fast Synthetic Verification (Zero Model Download)
```bash
python3 tools/causa_clr_bridge.py --self-test --permutations 1000 --seed 0
```

### 2. Live Open-Weight Audit (`EleutherAI/pythia-1.4b`)
```bash
python3 experiments/exp04_edge_causa_and_clr/run_pythia_causa_audit.py \
  --output /tmp/pythia_1_4b_causa_receipt.json
```
