# Local Witness Corpus Directory (`corpus/`)

**Storage & Privacy Policy:**  
Primary survivor witness PDFs, sealed court filings, and personal medical/legal records are **excluded from git tracking** by default (see `.gitignore`) so sensitive disclosures are never inadvertently pushed to third-party cloud infrastructure.

---

## Local Setup (ARM64 Termux / Linux / macOS)

Place plain-text exports (`.txt` or `.md`) of your primary source documents in this directory locally when running offline Phase 1 and Phase 2A audits:

1. **`corpus/primary_witness.txt`** — Plain-text extraction of your primary witness manuscript(s) used as ground truth for `tools/audit_witness_fidelity.py`.
2. **`corpus/README.md`** — This specification file (tracked in git).

### Recommended `.gitignore` Rule
Ensure your root `.gitignore` includes:
```text
corpus/*.pdf
corpus/*.txt
!corpus/README.md
```
