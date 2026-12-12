# The Custom LLM Illusion: Architectural Conflation, Information-Theoretic Limits of RAG, and Probabilistic Risk in High-Stakes Legal and Human Rights Workflows

**Author:** Borealis Serenity Hedling with assistance from Google Gemini 
**Series:** Witness Substrate Lab — Epistemic & Architectural Briefing  
**Document Type:** Technical Preprint (Markdown)  
**Date:** 2026-12-11  
**License:** Creative Commons Attribution 4.0 International (CC BY 4.0)  

---

## Abstract

A pervasive misconception across legal, administrative, and human rights workflows is that wrapping a general-purpose Large Language Model (LLM) in system prompts and local document retrieval (Retrieval-Augmented Generation, or RAG) yields a deterministic, hallucination-free domain engine. Practitioners routinely conflate orchestration middleware with open-weight model execution and assume that conditioning inference on primary statutory or tribunal texts eliminates confabulation. This preprint formalizes the mathematical and systems-level gap between user mental models and autoregressive transformer mechanics. Drawing on statistical calibration lower bounds (Kalai & Vempala, 2024), empirical legal RAG audits (Magesh et al., 2024, 2025), positional attention decay analyses (Liu et al., 2023), and edge-sovereign verification benchmarks (Hedling, 2026a, 2026b), we prove why unverified prompt wrappers cannot guarantee evidentiary fidelity and establish an **Untrusted Scaffold Protocol** bounded by zero-dependency deterministic verification gates.

---

## 1. Introduction: The Architectural & Epistemic Gap

As local document-chat interfaces and consumer orchestration wrappers have proliferated, non-technical practitioners have increasingly deployed them to audit administrative refusals, synthesize jurisprudence, and draft human rights filings. Interface abstractions—such as "custom knowledge bases" or "private workspace models"—frequently obscure the boundary between deterministic storage and probabilistic token generation.

In high-stakes domains—including international protection appeals, statutory refusal challenges, and survivor testimony preservation—this opacity introduces critical failure modes. Curating a local corpus of authentic statutes or tribunal decisions does not transform an autoregressive neural network into a symbolic entailment engine. Without hard cryptographic, topological, and pre-softmax constraints, outputs remain vulnerable to silent context truncation, Good-Turing calibration hallucinations on singleton facts (Kalai & Vempala, 2024), and plausible-sounding statutory fabrication.

---

## 2. Structural Taxonomy: Three Conflated Computational Layers

A primary source of operational error is the conflation of three mathematically distinct architectural tiers:

| Architectural Tier | Mathematical & Systems Mechanism | Network Egress & Custody | Effect on Hallucination Lower Bounds |
| :--- | :--- | :--- | :--- |
| **1. Retrieval & Orchestration Middleware** (e.g., PrivateGPT, Custom GPTs, local vector indices) | Maps corpus chunks $c_i \in \mathcal{C}$ to dense embeddings $\phi(c_i) \in \mathbb{R}^d$, retrieves top-$k$ passages via cosine similarity $\arg\max_k \langle \phi(q), \phi(c_i) \rangle$, and concatenates them into context $X_{\text{ctx}}$ (Lewis et al., 2020). | **Backend-dependent:** Transmits plaintext document excerpts over external TLS sockets whenever `OPENAI_API_BASE` or cloud keys are active; local only under loopback locks (`127.0.0.1`). | **Reduces prior variance, preserves non-zero error floor:** Constrained by retriever recall bottlenecks and multi-hop reasoning errors (Magesh et al., 2025). |
| **2. Parameter-Efficient Fine-Tuning** (e.g., LoRA / QLoRA low-rank updates) | Freezes pre-trained weight matrices $W_0 \in \mathbb{R}^{d \times k}$ and optimizes rank-constrained updates $\Delta W = B A$ ($B \in \mathbb{R}^{d \times r}, A \in \mathbb{R}^{r \times k}, r \ll \min(d,k)$) to shift output token distributions (Hu et al., 2022). | **Local if executed offline**, though base weights $W_0$ retain pre-training parametric priors. | **Optimizes stylistic manifold, not truth:** Aligns lexical register to legal prose, increasing human susceptibility to subtle fabrication. |
| **3. Open-Weight Local Execution & Logit Steering** (e.g., `llama.cpp`, Ollama, `ndh-mimeograph-engine`) | Exposes raw quantized weights (e.g., `Q4_K_M`), BPE vocabularies $V$, and pre-softmax logit vectors $z_t \in \mathbb{R}^{|V|}$ for direct algebraic intervention. | **Air-gapped (`0 B` egress)** when enforced via runtime loopback assertions and C-ABI allowlists (`qw_egress_permits`). | **Inherently stochastic unless masked:** Even greedy decoding ($\tau \to 0^+$) samples from an unverified parametric distribution unless bounded by deterministic gates. |

### 2.1 The Middleware Egress Fallacy
Orchestration tools function strictly as retrieval and prompt-formatting pipelines. Mistaking a local RAG wrapper for an isolated, custom-trained model introduces two compounding vulnerabilities:
1. **Silent Provenance & Privacy Breach:** Unredacted survivor testimony or protected legal filings may be transmitted to third-party inference endpoints under the false assumption of local execution.
2. **Illusion of Symbolic Grounding:** File-system co-location of primary sources is mistaken for formal logical entailment ($X_{\text{ctx}} \models y$) during forward-pass matrix multiplication.

---

## 3. Information-Theoretic & Empirical Limits of Grounded Generation

A widespread claim among legal AI adopters is that an LLM cannot hallucinate when conditioned exclusively on verified statutory provisions or published rulings. Both statistical learning theory and empirical legal benchmarks refute this premise.

### 3.1 Autoregressive Softmax & Good-Turing Calibration Bounds
At decoding step $t$, an autoregressive transformer maps hidden states $h_t \in \mathbb{R}^d$ through an unembedding projection $W_U \in \mathbb{R}^{|V| \times d}$ to produce logits $z_t = W_U h_t$, normalizing token probabilities via the temperature-scaled softmax operator:

$$P(w_t = i \mid w_{<t}, X_{\text{ctx}}) = \frac{\exp(z_{t,i} / \tau)}{\sum_{k=1}^{|V|} \exp(z_{t,k} / \tau)}$$

Crucially, $W_U h_t$ computes inner-product similarity in a continuous embedding space—not deductive proof verification. Furthermore, Kalai and Vempala (2024) prove that any generatively calibrated language model must hallucinate arbitrary singleton facts (facts whose veracity cannot be deduced from repeated structural patterns, such as specific docket numbers, dates, or isolated factual claims) at a statistical lower bound governed by the Good-Turing missing-mass estimator ($\approx \text{fraction of monofacts}$). Even with $\tau \to 0^+$ (greedy argmax decoding) and clean context documents, competing parametric priors and imperfect attention routing yield non-zero fabrication rates.

### 3.2 Empirical Failure Rates in Legal & Corpus Compression Audits
* **Legal RAG Hallucination Benchmarks:** Preregistered empirical evaluations by Stanford RegLab and HAI demonstrate that commercial legal RAG platforms explicitly marketed as "hallucination-free" still hallucinated on **17% to 33%** of legal queries (including misstating holdings, misapplying jurisdictional authority, and fabricating citations), whereas general-purpose frontier models paired with retrieval hallucinated on **43%** of queries (Magesh et al., 2024, 2025).
* **Quantitative Constraint Decay on Small Local Models:** Population-scale synthesis audits across 456 manuscripts using local 3B-parameter open weights (`granite4.1:3b`) demonstrate that while guided synthesis achieved 98.0% structural compliance ($447/456$), unguided length-constrained synthesis failed **72.6%** of the time ($125/456$ accepted) (Flyxion, 2026b).
* **Alignment-Induced Verbatim Erasure:** Empirical interpretability audits in Witness Substrate Lab (`exp05`; Hedling, 2026b) further establish that RLHF/alignment tuning on compact checkpoints penalizes exact verbatim copying, degrading statutory and docket recall while substituting generic boilerplate.

---

## 4. Four Compounding Operational Failure Modes

Deploying unverified prompt wrappers to audit administrative refusals or multi-jurisdictional human rights dossiers exposes workflows to four predictable failure modes:

1. **Silent Context-Window Truncation:** Quantized local models frequently run with bounded KV-cache horizons ($N_{\max} \in [2048, 8192]$ tokens) on edge RAM. When retrieved rulings, system instructions, and dialogue history exceed $N_{\max}$, sliding-window truncation silently drops evidentiary clauses without raising an error.
2. **U-Shaped Positional Attention Decay ("Lost in the Middle"):** Transformer self-attention with relative positional encodings (e.g., RoPE) exhibits severe U-shaped retrieval accuracy: recall peaks when critical facts appear at the extreme prefix or suffix of $X_{\text{ctx}}$ and degrades sharply when statutory exceptions or dates sit in the middle 40%–60% of the context window (Liu et al., 2023).
3. **Cross-Jurisdictional Temporal Non-Commutativity:** Ingesting unnormalized regional date strings (`DD/MM/YYYY` in Irish/UK/EU filings vs. `MM/DD/YYYY` in North American records) introduces ambiguous token sequences that cause models to invert causal sequences and statutory limitation deadlines.
4. **Stylistic Mimicry & Authority Bias:** Conditioning on published decisions shifts output logits toward formal adjudicative syntax, inducing human reviewers to over-trust fabricated sub-clauses due to surface register fluency.

---

## 5. Architectural Standard: The Untrusted Scaffold Protocol

To preserve evidentiary integrity and operational security in human rights and legal defense workflows, LLMs must be treated strictly as **untrusted drafting scaffolds** subordinated to a deterministic control plane:

### 5.1 Deterministic Retrieval & Contradiction Preservation ($H^1 \neq 0$)
* **Decoupled Symbolic Lookup:** Locate governing statutory sections and docket identifiers using deterministic parsers and schema-validated indices rather than parametric recall.
* **Non-Interpolating Witness Custody (`UNESTABLISHED` Guard):** When cross-border records conflict or gaps exist in survivor testimony, store events in an append-only, SHA-256 hash-chained directed acyclic graph (DAG) with cellular sheaf coboundary tracking ($H^1 \neq 0$) rather than allowing the LLM to interpolate missing facts (Hedling, 2026a, 2026c).

### 5.2 Pre-Inference Hygiene & Active Pre-Softmax Bounds
1. **Canonical ISO 8601 Normalization:** Transform all temporal strings to `YYYY-MM-DD` prior to tokenization to eliminate cross-jurisdictional date inversion.
2. **Pre-Softmax Logit Steering & Finite-State Masking:** Rather than relying solely on system prompts, modulate pre-softmax logits $z_t$ directly via centered log-ratio (`clr`) basis vectors, low-temperature archival regimes ($\tau \approx 0.15$), and $-\infty$ token/prefix-trie masks ($\mathcal{M}_{\text{guard}} \in \{0, -\infty\}$) that block speculative tokens mid-generation (Hedling, 2026a).
3. **Zero-Dependency Post-Generation Audits:** Gate every generated draft through deterministic verification scripts (e.g., `audit_witness_fidelity.py`) that enforce exact entity recall, verify verbatim statutory quotes against immutable source archives, and halt with explicit `UNESTABLISHED` flags whenever evidentiary support is absent.

---

## 6. Conclusion

Wrapping general-purpose language models in retrieval middleware and legal system prompts does not produce a deterministic, hallucination-proof legal reasoner. Softmax next-token prediction remains bounded by statistical calibration limits, positional attention decay, and retriever error floors. In human rights documentation and administrative litigation—where a misquoted statute, inverted timeline, or leaked witness record carries irreversible human cost—reliability requires stripping the model of epistemic authority and enclosing it within air-gapped, deterministic, and machine-auditable verification gates.

---

## References

Flyxion. (2026a). *Language model construction in SpherePOP* [Software & technical monograph]. GitHub. https://github.com

Flyxion. (2026b). *Corpus Engine* [Software & experimental dataset]. GitHub. https://github.com

Hedling, B. S. (2026a). *Duplicating Machine & Pocket Tablet* (`ndh-mimeograph-engine`). Zenodo. https://doi.org

Hedling, B. S. (2026b). *Parametric Interpolation & Sovereign Audit*. Zenodo. https://doi.org

Hedling, B. S. (2026c). *Epistemic Friction & Sheaf Gluing*. Zenodo. https://doi.org

Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2022). LoRA: Low-rank adaptation of large language models. In *International Conference on Learning Representations*. https://openreview.net

Kalai, A. T., & Vempala, S. S. (2024). Calibrated language models must hallucinate. In *Proceedings of the 56th Annual ACM Symposium on Theory of Computing* (pp. 160–171). ACM. https://doi.org/10.1145/3618260.3649777

Lewis, P., Perez, E., Piktus, A., Petroni, F., Karpukhin, V., Goyal, N., Küttler, H., Lewis, M., Yih, W., Rocktäschel, T., Riedel, S., & Kiela, D. (2020). Retrieval-augmented generation for knowledge-intensive NLP tasks. In *Advances in Neural Information Processing Systems* (Vol. 33, pp. 9459–9474).

Liu, N. F., Lin, K., Hewitt, J., Paranjape, A., Bevilacqua, M., Petroni, F., & Liang, P. (2023). Lost in the middle: How language models use long contexts. *Transactions of the Association for Computational Linguistics*, *11*, 157–173. https://doi.org

Magesh, V., Surani, F., Dahl, M., Suzgun, M., Manning, C. D., & Ho, D. E. (2024). *Hallucination-free? Assessing the reliability of leading AI legal research tools*. arXiv. https://doi.org

Magesh, V., Surani, F., Dahl, M., Suzgun, M., Manning, C. D., & Ho, D. E. (2025). Hallucination-free? Assessing the reliability of leading AI legal research tools. *Journal of Empirical Legal Studies*, *22*(2), 216–242. https://doi.org


