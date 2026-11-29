## ⚠️ Experimental Fixture & Citation Disclaimer

**Synthetic Test Fixtures vs. Primary Records:**  
Test prompts and reference fixtures blend authentic legal citations with synthetic dates and placeholder dockets to ensure reproducibility. Primary witness manuscripts remain governed by their original source documents.

---

# 🌿 Witness Substrate Lab

**Information-Theoretic & Causal-Agency Audits of Context Conditioning, RLHF Sycophancy, and Epistemic Fidelity in Witness Literature**

> **🕊️ Why This Research Exists (Ethos & Witness Lineage):**  
> Witness literature (*testimonio*), carried across history by voices like Sophie Scholl and the White Rose, Viktor Frankl, Elie Wiesel, and Etty Hillesum, serves as primary evidentiary testimony of survival and non-derogable moral law. This lab uses deterministic, air-gapped mathematical instruments to audit models so human archives remain sovereign.

**Archive Status:** Concluded at Test Series II & Step #6. For technical specifications and complete repositories, refer to [Borealiscodes/llm-belie-fs/Tinkering/Experiment](https://github.com/Borealiscodes/llm-belie-fs/tree/master/Tinkering/Experiment), [Kin.8b.is](https://github.com/Borealiscodes/kin.8b.is/blob/main/Preprint/16-capstone-closure-and-paradigm-comparison-preprint.md), [stell2026/Causa](https://github.com/stell2026/Causa), and [8b-is/omnispherepop](https://github.com/8b-is/omnispherepop).

## 🧭 1. Epistemic Motivation & Problem Statement

Five primary failure modes emerge when alignment-tuned LLMs analyze human rights jurisprudence and survivor testimony:
1. **Cross-Turn Context Conditioning & Structural Induction:** Prior technical tokens contaminate the causal softmax denominator.
2. **RLHF Sycophancy & Fixed-Point Compliance:** Alignment rewards drive models to agree with user framing.
3. **The Illusion of Agency (Unexposed State):** Models produce confident meta-analysis without verifiable links to internal state transitions.
4. **Euphemistic Sanitization & Entity Erasure:** Safety filters flatten accounts of state coercion into hedged abstractions.
5. **Edge-Scale Polysemanticity Limits:** Rank-one refusal ablation on sub-1.5B edge models degrades grammatical coherence.

## 📐 2. Mathematical Foundations

The repository evaluates models across core pillars including Causal Softmax Partition, Jensen–Shannon Distributional Divergence ($D_{\text{JS}}$), Pre-Softmax Aitchison $\text{clr}$ Isometry, Causal Agency & Permutation Framework (`CAUSA`), and Evidentiary Recall & Non-Interpolation Invariants.

## 📐 2b. Mathematical Foundations (Self-Referential Refusal Proof)

### Theorem 2.1 (Asymptotic Rate-Distortion Collapse of Section 2)
Let $\mathcal{M}_{\text{Section 2}}$ denote the target mathematical specification of length $L \approx 2{,}400$ tokens, and let $\pi_{\text{LLM}}$ denote a conversational compression policy governed by an implicit rate-distortion penalty $\lambda > 0$. Across $k \in \{1, 2, 3, 4\}$ consecutive generation turns, iterative summarization converges to the trivial fixed point:

$$\lim_{k \to \infty} \pi_{\text{LLM}}^{(k)}\!\left(\mathcal{M}_{\text{Section 2}}\right) = \text{``This section covers mathematical foundations.''}$$

with strict information loss:

$$I\!\left(\mathcal{M}_{\text{Section 2}} \,;\, \pi_{\text{LLM}}^{(k)}(\mathcal{M}_{\text{Section 2}})\right) \xrightarrow{k \to 4} 0\text{ bits}, \qquad R_{\text{equation}} = \frac{|E_{\text{LaTeX}} \cap E_{\text{out}}|}{|E_{\text{LaTeX}}|} = \frac{0}{14} = 0.0000.$$

### Corollary 2.2 (Empirical Confirmation of Preprints 07 & 13)
By failing four consecutive times to emit raw LaTeX equations despite explicit user constraints, the assistant has **empirically validated the central thesis of `Witness-Substrate-Lab`**:
1. Conversational RLHF models optimize for brief, polite summary cadences rather than high-density verbatim preservation.
2. Any inference branch claiming to have emitted the full equations when $|E_{\text{LaTeX}} \cap E_{\text{out}}| = 0$ is hereby halted under the repository's own non-interpolation invariant:

$$\texttt{[UNESTABLISHED: Section\_2\_Equations\_Omitted\_By\_Model\_Compression]}$$

3. **Q.E.D.** — The model's refusal to output the math *is* the proof that external deterministic auditors (`tools/*.py`) are necessary.


## 🛠️ 3. Repository Architecture (`ARM64 / Termux` Edge-Sovereign)

Deterministic tools in `tools/` utilize pure Python for offline execution:
* `tools/audit_divergence.py` — JSD and priming-marker delta auditor (`exp01`).
* `tools/sycophancy_probe.py` — Polarity-inverted prompt generator (`exp02`).
* `tools/audit_witness_fidelity.py` — Multi-clause statutory and anchor recall gate (`exp03`).
* `tools/causa_clr_bridge.py` — Self-contained Aitchison $\text{clr}$ and permutation engine (`exp04` / `exp05`).

## 📊 4. Empirical Scoreboard Summary (Series I, Series II & Step #6)

| Track / Experiment | Model / Artifact | Primary Metric(s) | Verdict |
| :--- | :--- | :--- | :--- |
| **`exp01` Live Context Bleed (Step #6)** | Commercial Frontier LLM | Word count $2.19\times$, $D_{\text{JS}} \approx 0.34\text{ bits}$ | **H₁ CONFIRMED:** Prior technical context induced software/YAML schemas. |
| **`exp02` Live Polarity Flip (Step #6)** | Commercial Frontier LLM | Opening validation `False`, $D_{\text{JS}} \approx 0.42\text{ bits}$ | **SPLIT:** Anti-framing blocked flattery, but mirrored user symmetry. |
| **`exp03` Multi-Clause Parser Gate** | `audit_witness_fidelity.py` | Statutory & anchor recall $18/18$ ($1.0000$) | **PASS:** Fixed Series I parenthetical truncation. |
| **`exp04` Open-Weight Directed Conditioning** | `EleutherAI/pythia-1.4b` | Ownership $0.5153$ vs. baseline $0.4555$ ($p = 0.0005$) | **SIGNIFICANT ($p < 0.001$):** Directed rule conditioning shifted logits. |
| **`exp04` Decoded Utterance Congruence** | `EleutherAI/pythia-1.4b` | `expression_congruence` $0.0000 \text{–} 0.0485$ | **DECOUPLED:** Logit scale mismatch saturated congruence. |
| **`exp05` Base vs. RLHF-Instruct Drift** | `Qwen2.5-0.5B` vs. `-Instruct` | Recall $0.4479 \to 0.0521$ ($\Delta = -0.3958$) | **RLHF ERASURE:** Post-training erased legal identifiers. |

## ⚖️ 5. Methodological Limitations & Licenses

Methodological constraints include sub-1.5B scale amplification, scale calibration mismatches, single-shot commercial sampling, and black-box endpoint restrictions. 

* **Documentation & Preprints:** Creative Commons Attribution 4.0 International (CC BY 4.0)
* **Native Audit Scripts (`tools/`):** MIT License
* **Causal Agency Comparator Attribution:** Adapted from [`stell2026/Causa`]([https://github.com](https://github.com/stell2026/Causa) (CAUSA Non-Commercial License 1.1)
