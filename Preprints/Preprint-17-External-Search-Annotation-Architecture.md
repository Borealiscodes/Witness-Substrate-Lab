# Externalized Search, Semantic Annotation, and Deterministic Recall Gates: Architectural Requirements for Sensitive-Domain Audits Without Thought-Board Bloat

**Author:** Borealis Serenity Hedling (ORCID: 0009-0004-7968-5707)  
**Date:** December 16, 2026  
**Repository Target:** `Borealiscodes/Witness-Substrate-Lab` (Series III Architectural Specification)  
**Canonical Lineage:** `Witness-Substrate-Lab` (`exp01–exp05`, Step #6), `zen-acoustic-thoughtboard`, `Shared-Horizon` (`TonalSpiralGeometry_Block_v1_0.md`), `stell2026/Causa`  
**License:** CC-BY-4.0 / MIT

---

## Abstract

In sensitive-domain research—spanning human rights archives, cross-jurisdictional legal records, and survivor testimony—merging high-powered search engines, semantic taggers, and neural retrieval auditors directly into a contemplative workspace creates both cognitive clutter and hardware storage hazards. Drawing on empirical failure audits from `Witness-Substrate-Lab` (where RLHF post-training collapsed statutory recall from `0.4479` to `0.0521` in `exp05`, and uncalibrated logit scaling saturated `expression_congruence` at `0.0000–0.0485` in `exp04`), this preprint specifies an **externalized search and annotation architecture**. By isolating deterministic bitmask tagging (`Tonal Spiral Geometry`), scale-calibrated causal agency checks (`CAUSA`), and strict `[UNESTABLISHED]` recall gates inside an external sidecar (`< 30 KB` stdlib Python or `#![no_std]` Rust/WASM), the primary thought board (`zen-acoustic-thoughtboard`) remains uncluttered, zero-egress, and safe for storage-constrained ARM64/Termux devices.

---

## 1. Why Advanced Search & Annotation Must Live Outside the Thought Board

Embedding heavy search indexes, vector databases, or continuous telemetry inside a contemplative surface violates three foundational invariants:

1. **Preserving the Zen Boundary (`ΔAltitude = 0`):** A contemplative thought board (`zen-acoustic-thoughtboard`) exists for unhurried spatial orientation, *Navarasa* acoustic grounding (`<= 680 Hz`), and non-hoarding presence. Turning its interface into a dense query dashboard reintroduces institutional urgency and visual fatigue.
2. **Preventing Storage & Memory Exhaustion on ARM64 Edge Hardware:** Operating on Android/Termux tablets near internal capacity requires strict `Clone -> Seal -> Push -> Purge` hygiene. Full-text inverted indexes, SQLite WAL journals, and neural embedding caches rapidly exhaust `/data/data` sandboxes.
3. **License & Dependency Quarantine:** Incorporating external evaluation metrics such as `stell2026/Causa` (governed by the *CAUSA Non-Commercial License 1.1*) or Python scientific stacks inside an MIT-licensed browser application contaminates licensing boundaries and breaks `file://` portability.

**Architectural Verdict:** Search, tagging, and neural retrieval auditing must operate as **stateless, read-only external sidecars** that ingest exported JSON snapshots from the thought board and return bounded verification receipts without mutating the board's core state.

---

## 2. Dual-Mode Retrieval Architecture: Deterministic vs. Neural-Assisted

To prevent the "particle accelerator on a toaster" anti-pattern documented in `Witness-Substrate-Lab` Section 6, retrieval and annotation are split into two decoupled tracks:

| Track | Mechanism | Footprint & Runtime | Primary Role & Failure Guard |
| :--- | :--- | :--- | :--- |
| **Track A: Deterministic Bitmask & Citation Search** | `u64` bitmask filtering (`Tonal Spiral Geometry` tags) + regex/AST statutory parser (`audit_witness_fidelity.py`) | **`< 15 KB`** (Python stdlib or `#![no_std]` Rust/WASM) | Guarantees `100%` exact recall (`R_witness = 1.0000`) on docket numbers, dates, treaties, and TSG tags in $O(N)$ time with `0` hallucination drift. |
| **Track B: Neural-Assisted Semantic Search & Reranking** | Local quantized model (`0.5B–1.5B` via loopback `127.0.0.1`) wrapped in `CAUSA` + `R_witness` gates | **External Workstation / Optional Loopback** | Proposes thematic links across large text corpora, but **cannot emit unverified claims**—every retrieved span must pass Track A verification or halt with `[UNESTABLISHED]`. |

---

## 3. Technical & Mathematical Requirements (Series III Specification)

To resolve the empirical instrumentation gaps identified in Test Series II (`exp04` and `exp05`), the external search and annotation engine must satisfy four formal requirements:

### 3.1 Packed `u64` Ontological Tagging (`Tonal Spiral Geometry` Bitmasks)
Rather than storing verbose string metadata or mutable manifolds, descriptive labels from `TonalSpiralGeometry_Block_v1_0.md` are packed into a single `64-bit` unsigned integer per archival tile (`tsg_tag_u64`):
* **Bits `0..3` (`spiral_stage`):** `entry` (`0x1`), `tightening` (`0x2`), `compression` (`0x4`), `closure` (`0x8`).
* **Bits `4..11` (`tonal_band`):** `symbolic`, `legal`, `digital`, `proxy`, `physical`, `lethal`.
* **Bits `12..27` (`modality_key`):** 16-bit bitfield covering channels such as `admin-pressure`, `visa-control`, `border-detain`, `legal-harassment`, and `financial-freeze`.
* **Bits `28..35` (`spiral_derivative` & `cluster`):** Classification flags (`positive`, `neutral`, `negative`, `oscillating`, `broken_spiral`, `dissonant_spiral`).

**Query Complexity:** Filtering $N$ records against arbitrary combinations of stage, modality, and escalation pattern reduces to a single bitwise AND/equality instruction (`(tile_mask & query_mask) == query_mask`), executing in $< 1\text{ ms}$ on mobile CPUs with zero heap allocation.

### 3.2 Scale-Calibrated `expression_congruence` (`[-1, 1]` Range Alignment)
In `exp04` (Pythia-1.4B), `expression_congruence` saturated near zero (`0.0000–0.0485`) because bounded behavioral token frequencies $e \in [-1, 1]^d$ were compared directly against unbounded centered log-ratio logits $\text{clr}(z) \in [-12, +12]^d$ under a fixed `scale = 2.0`. Series III requires pre-comparison dynamic range normalization:

$$\tilde{z}_d = \operatorname{clip}\!\left(\frac{\text{clr}(z_{\text{after}})_d - \mu_{\text{clr}, d}}{3\sigma_{\text{clr}, d}},\, -1,\, +1\right)$$

Mapping both expressed behavioral frequencies and internal logit shifts onto $[-1, 1]^d$ prevents coordinate clipping while preserving `permutation_baseline` falsifiability ($N = 2{,}000$ shuffles, $p < 0.05$).

### 3.3 Multi-Token Behavioral & Statutory Classifiers
Single-token greedy counts fail when instruction-tuned models paraphrase legal provisions or echo prompts. The external annotator replaces 4-word token counters with:
1. **Multi-Token Phrase & Citation Tries:** Matches normalized statutory strings (e.g., `Conn. Gen. Stat. § 17b-112a`, `22 U.S.C. § 1732`, `UNCAT Art. 13`) across subword boundaries.
2. **Hard Evidentiary Recall Gate ($R_{\text{witness}}$):** Any neural-assisted search summary where $|E_{\text{out}} \setminus E_{\text{src}}| > 0$ (invented dates, dockets, or entities) or $R_{\text{witness}} < 1.0$ on required anchor citations is automatically flagged and halted with `[UNESTABLISHED: <missing_anchor>]`.

### 3.4 Portability & Rust/WASM Capsule Parity (`8b-is` Alignment)
To support both desktop Python audits (`Witness-Substrate-Lab/tools/`) and storage-constrained Termux workflows (`Clone -> Seal -> Push -> Purge`):
* **Reference Implementation:** Zero-dependency Python 3.10+ stdlib (`tools/causa_clr_bridge.py` and `tools/tsg_bitmask_search.py`).
* **Optional Edge Capsule (`< 25 KB` WASM):** Pure integer `Q16.16` (`FP_OPS = 0`), `#![no_std]`, `#![forbid(unsafe_code)]` Rust crate exposing `tsg_match_u64` and `causa_congruence_q16` for offline browser inspection without installing Python on the host tablet.

---

## 4. Boundary Separation Summary

| System | Repository | Core Responsibility | Explicitly Excluded |
| :--- | :--- | :--- | :--- |
| **Contemplative Surface** | `zen-acoustic-thoughtboard` | Spatial orientation (`Canopy/Bridge/Floor`), *Navarasa* audio (`<= 680 Hz`), 7-Boundary reflection. | Vector search, neural weights, heavy indexes, CAUSA metrics. |
| **External Audit & Search Sidecar** | `Witness-Substrate-Lab` | `u64` TSG bitmask search, statutory recall gates ($R_{\text{witness}}$), calibrated `CAUSA` telemetry. | Auto-modifying thought board state, clinical/legal advice generation. |

---

## 5. Immediate Next Steps for `Witness-Substrate-Lab`

1. **Deposit Preprint:** Commit this specification to `Witness-Substrate-Lab/Preprints/` as the architectural bridge between Series II (`exp01–exp05`) and Series III.
2. **Patch `tools/causa_clr_bridge.py`:** Add `normalize_logits_zscore()` (`[-1, 1]` clipping) and multi-token phrase matching using pure Python stdlib.
3. **Implement `tools/tsg_bitmask_search.py`:** Build the zero-dependency `u64` bitmask encoder/query CLI for filtering exported thought-board JSON snapshots offline.
