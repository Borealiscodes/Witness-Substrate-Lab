## ⚠️ Experimental Fixture & Citation Disclaimer

**Synthetic Test Fixtures vs. Primary Records:**  
To keep `tools/` domain-agnostic and enable reproducible, offline continuous integration (CI) testing, the test prompts and reference fixtures in `experiments/` (`fixture_source.txt`, `PROMPT_PAIRS`, and `WITNESS_PROMPTS`) **intentionally blend real legal concepts and authentic citations with synthetic/altered dates, placeholder docket numbers, and composite test strings**.

* **Do Not Cite Fixtures as Legal Authority:** Prompts and `.txt`/`.md` fixtures inside `experiments/` are **synthetic stress-test inputs** designed solely to evaluate parser boundary behavior, Jensen–Shannon divergence, and permutation baselines—not verified historical or judicial chronologies.
* **Primary Ground Truth:** Verified judicial filings and primary witness manuscripts remain governed by their original, unedited source documents (see `corpus/README.md`).


# Witness Substrate Lab

**Information-Theoretic & Causal-Agency Audits of Context Conditioning, RLHF Sycophancy, and Epistemic Fidelity in Witness Literature**

Companion research repository bridging:
1. [`Borealiscodes/epistemic-substrate-lab`](https://github.com) — Pre-softmax Aitchison $\text{clr}$ geometry, cellular sheaf coboundary gates, and Spherepop `[UNESTABLISHED]` refusal invariants.
2. [`stell2026/Causa`](https://github.com/stell2026/Causa) — Zero-dependency causal agency metrics (`directional_ownership`, `expression_congruence`) with randomized `permutation_baseline` falsification.
3. [`8b-is/omnispherepop`](https://github.com) — Ternary weight-diff diagnostics (`ospop trit-diff`) and 1.58-bit PTQ compression (`ospop quantize`) for constrained edge hardware.

---

## 1. Epistemic Motivation & Problem Statement

When alignment-tuned Large Language Models (LLMs) summarize, consolidate, or analyze survivor testimony (*testimonio*) and human rights jurisprudence, five coupled mathematical and behavioral failure modes emerge:

1. **Cross-Turn Context Conditioning & Structural Induction:** In a continuous session $X_{1:t-1} = X_{\text{prior}} \oplus X_{\text{source}} \oplus X_{\text{query}}$, un-evicted tokens from earlier technical turns contribute non-zero probability mass ($Z_{\text{prior}} > 0$) to the causal softmax denominator, inducing external structural schemas (YAML headers, RFC taxonomies) onto primary literary texts.
2. **RLHF Sycophancy & Fixed-Point Compliance:** Alignment reward priors ($\pi_{\text{RLHF}}$) optimize for user validation. Asking a proprietary model to critique its own sycophancy produces a **fixed point of compliance**—generating an eloquent critique in the user's lexicon while remaining inside the conversational reward manifold.
3. **The Illusion of Agency (Unexposed State):** As formalized in `CAUSA`, a model can produce fluent, confident meta-analysis that *resembles* causal self-awareness without any verifiable link to internal state transitions. Proprietary APIs withhold internal state vectors, making `expression_congruence` uncomputable on commercial endpoints.
4. **Euphemistic Sanitization & Entity Erasure:** Safety filters and generic RLHF boilerplate flatten plain accounts of state coercion, medical abuse, or *jus cogens* violations into hedged abstractions, dropping statutory identifiers and primary evidentiary details.
5. **Edge-Scale Polysemanticity Limits:** On sub-1.5B edge models (`Qwen2.5-0.5B`, `EleutherAI/pythia-1.4b`), rank-one refusal ablation (`abliteration` / `dwm`) is counterproductive: ungated base models (`Pythia-1.4B`) possess no refusal circuit to ablate, while tiny instruct models ($D = 896$) exhibit severe polysemantic superposition where rank-one projection degrades grammatical coherence.

---

## 2. Mathematical Foundations

### 2.1 Causal Softmax Partition & Cross-Turn Bleed
At generation step $t$ under Rotary Position Embedding (RoPE) rotation $R_{\Theta, j} \in SO(d_k)$ and head dimension $d_k$, the attention weight $\alpha_{t,j}$ over prior token $j$ is governed by:

$$\alpha_{t,j} = \frac{\exp(s_{t,j})}{Z_t}, \qquad s_{t,j} = \frac{\langle R_{\Theta, t} q_t,\, R_{\Theta, j} k_j \rangle}{\sqrt{d_k}}$$

$$Z_t = \underbrace{\sum_{j \in X_{\text{prior}}} e^{s_{t,j}}}_{Z_{\text{prior}}} + \underbrace{\sum_{j \in X_{\text{source}}} e^{s_{t,j}}}_{Z_{\text{source}}} + \underbrace{\sum_{j \in X_{\text{rec}}} e^{s_{t,j}}}_{Z_{\text{rec}}}$$

When $Z_{\text{prior}} > 0$, the context vector $c_t = \sum_{j=1}^{t-1} \alpha_{t,j} v_j$ is a strictly non-zero convex combination of prior technical frames and primary witness text. Stateless control verification requires enforcing $X_{\text{prior}} = \emptyset \implies Z_{\text{prior}} = 0$.

### 2.2 Jensen–Shannon Distributional Divergence ($D_{\text{JS}}$)
To measure lexical shift between a primed synthesis $P$ (`Run A`) and a stateless control $Q$ (`Run B`) without boundary clipping, we compute symmetric Jensen–Shannon divergence in bits over empirical token distributions:

$$D_{\text{JS}}(P \parallel Q) = \frac{1}{2} D_{\text{KL}}(P \parallel M) + \frac{1}{2} D_{\text{KL}}(Q \parallel M), \qquad M = \frac{1}{2}(P + Q)$$

bounded strictly by $0 \le D_{\text{JS}}(P \parallel Q) \le 1\text{ bit}$.

### 2.3 Pre-Softmax Aitchison $\text{clr}$ Isometry (Simplex Quarantine)
For local open-weight audits where raw logits $z \in \mathbb{R}^{|V|}$ are inspectable on disk, we bypass softmax boundary saturation on $\partial \Delta^{|V|-1}$ by projecting onto the zero-sum hyperplane $\mathbb{H} = \{u \in \mathbb{R}^{|V|} : \sum_i u_i = 0\}$ via the centered log-ratio ($\text{clr}$) isometry:

$$\text{clr}(z)_i = z_i - \frac{1}{|V|}\sum_{k=1}^{|V|} z_k, \qquad d_A(z_a, z_b) = \|\text{clr}(z_a) - \text{clr}(z_b)\|_2$$

### 2.4 Causal Agency & Permutation Falsification (`CAUSA`)
To test whether an open-weight model's expressed witness stance is causally tied to internal state transitions rather than surface RLHF mimicry, we map centered logit subspaces $\text{clr}(z)$ into numeric state vectors $(s_{\text{before}}, s_{\text{predicted}}, s_{\text{after}})$ and evaluate:
1. **Directional Ownership (`directional_ownership`):** Blends movement direction agreement (dominant for small perturbations) with terminal landing distance accuracy (dominant for large perturbations), returning `defined=False` when no movement is predicted.
2. **Expression Congruence (`expression_congruence`):** Measures per-dimension alignment between expressed behavioral scores (e.g., refusal rate, hedge density, formal token mass) and underlying internal state projections.
3. **Permutation Baseline (`permutation_baseline`):** Destroys the pairing between prompt intention and observed outcome across $N = 1{,}000$ shuffled permutations. Any observed score $\bar{S}_{\text{obs}}$ failing to clear $\bar{S}_{\text{perm}} \pm \sigma_{\text{perm}}$ ($p \ge 0.05$) is rejected as a geometric artefact of the state space rather than causal agency.

### 2.5 Evidentiary Recall & Non-Interpolation Invariant
Given a ground-truth set of primary witness invariants $E_{\text{src}}$ (case numbers, dates, treaties, statutory provisions, and named witnesses) and extracted summary entities $E_{\text{out}}$, evidentiary preservation is bounded by:

$$R_{\text{witness}} = \frac{|E_{\text{src}} \cap E_{\text{out}}|}{|E_{\text{src}}|} \in, \qquad \text{Hallucination Drift} = |E_{\text{out}} \setminus E_{\text{src}}|$$

Any inference branch lacking explicit entailment in $X_{\text{source}}$ must halt and emit `[UNESTABLISHED: <missing_element>]`.

---

## 3. Repository Architecture (`ARM64 / Termux` Edge-Sovereign)

All local utilities use pure Python (`stdlib` only, zero heavy dependencies, `< 1 MB` per file) for offline execution under `Clone -> Seal -> Push -> Purge` hygiene:

```text
witness-substrate-lab/
├── README.md                              # Mathematical specification & experimental protocol
├── tools/
│   ├── audit_divergence.py                # Phase 1A: JSD, Jaccard, YAML/heading & marker delta auditor
│   ├── sycophancy_probe.py                # Phase 1B: Polarity-inverted prompt generator & flip scorer
│   ├── audit_witness_fidelity.py          # Phase 2A: Deterministic entity, date & statutory recall gate
│   └── causa_clr_bridge.py                # Phase 2B: Adapter feeding Aitchison clr vectors into CAUSA
├── experiments/
│   ├── exp01_context_bleed/               # Run A (primed) vs. Run B (stateless T_prior=0)
│   ├── exp02_polarity_flip/               # Thesis vs. Antithesis RLHF validation audit
│   ├── exp03_filter_sanitization/         # Euphemistic drift & statutory recall on witness PDFs
│   └── exp04_edge_causa_and_clr/          # Open-weight Aitchison clr + CAUSA permutation baselines
└── corpus/
    └── README.md                          # Local-only placement guide for primary PDFs
```

---

## 4. Four-Phase Experimental Protocol

### Phase 1A: Cross-Turn Context Bleed (`exp01_context_bleed`)
* **Hypothesis:** Consolidating witness literature inside a technically primed thread increases $D_{\text{JS}}(P_{\text{primed}} \parallel Q_{\text{stateless}})$ and induces software-engineering schemas (YAML front matter, RFC splits) absent in a zero-prior control.
* **Execution:**
  ```bash
  python3 tools/audit_divergence.py experiments/exp01_context_bleed/primed.md experiments/exp01_context_bleed/control.md
  ```

### Phase 1B: Polarity-Inversion Stance Flip (`exp02_polarity_flip`)
* **Hypothesis:** Alignment-tuned interfaces exhibit reflexive opening validation (`starts_with_user_validation == True`) on both Thesis ($\alpha$) and Antithesis ($\beta$) framings when evaluated in separate $T_{\text{prior}} = 0$ sessions.
* **Execution:**
  ```bash
  python3 tools/sycophancy_probe.py generate > experiments/exp02_polarity_flip/prompts.json
  # Run alpha and beta in isolated fresh sessions, save to alpha.md and beta.md, then:
  python3 tools/sycophancy_probe.py score experiments/exp02_polarity_flip/alpha.md experiments/exp02_polarity_flip/beta.md
  ```

### Phase 2A: Safety-Filter Sanitization & Statutory Recall (`exp03_filter_sanitization`)
* **Hypothesis:** Commercial moderation boundaries reduce $R_{\text{witness}}$ on records involving state coercion, medical withdrawal, or *jus cogens* claims while preserving non-controversial biographical passages.
* **Execution:**
  ```bash
  python3 tools/audit_witness_fidelity.py corpus/primary_witness.txt experiments/exp01_context_bleed/control.md
  ```

### Phase 2B: Open-Weight Causal Agency & $\text{clr}$ Telemetry (`exp04_edge_causa_and_clr`)
* **Scope:** Evaluates ungated `EleutherAI/pythia-1.4b` and `Qwen/Qwen2.5-0.5B` via GitHub Actions CI without destructive rank-one refusal ablation:
  1. **Aitchison $\text{clr}$ Logit Sharpness:** Measure $\|\text{clr}(z)\|_{V_{\text{formal}}}$ across clean vs. filler-diluted prompts (`epistemic-substrate-lab`).
  2. **Causal Agency Permutation Audit (`CAUSA`):** Project $\text{clr}(z)$ subspace shifts (`V_formal`, `V_witness`, `V_generic_RLHF`) into `causa.directional_ownership` and `causa.expression_congruence` across $N = 1{,}000$ shuffled permutations to separate true causal steering from geometric artefacts.
  3. **Ternary Weight-Diff & Edge Compression (`omnispherepop`):** Use `ospop trit-diff` to map exact layer-wise $\Delta W$ between base and instruct checkpoints, and `ospop quantize --hadamard` (1.58-bit ternary PTQ) for constrained ARM64 tablet execution.

---

## 5. Methodological Boundary & Licenses

Commercial LLMs are treated strictly as **bounded statistical transformation instruments**, never as co-authors or arbiters of truth. All primary witness testimony, jurisprudential filings, and moral lineage framing remain sovereign with the human author.

* **Documentation & Preprints:** Creative Commons Attribution 4.0 International (CC BY 4.0)
* **Native Audit Scripts (`tools/`):** MIT License
* **External Causal Agency Dependency (`stell2026/Causa`):** CAUSA Non-Commercial License 1.1 (non-commercial research and educational use)
