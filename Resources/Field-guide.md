# 🛡️ Proven Field Guide: Battle-Tested Tools for Human Rights Work

A zero-hype reference list of **battle-tested, open-source, audited tools** that human rights defenders, journalists, and researchers actually rely on—without hallucinated cryptography or "vibe-coded" security stubs.

Every tool below has undergone independent cryptographic audits, supports offline or air-gapped workflows where needed, and solves real operational problems deterministically.

---

## 1. Operating Systems & Air-Gapped Environments

* **[Tails (The Amnesic Incognito Live System)](https://tails.net):** A portable operating system that boots from a USB stick on almost any computer, routes all network traffic through Tor, and wipes all traces from RAM when unplugged.
* **[Qubes OS](https://qubes-os.org):** A security-focused desktop OS that isolates tasks into separate, hardware-enforced virtual machines ("qubes"). If you open a malicious PDF in a disposable viewer VM, it cannot access your encrypted files or network keys in another VM.

## 2. Encrypted Communications & Metadata Protection

* **[Signal](https://signal.org):** The gold standard for end-to-end encrypted messaging and voice/video calls, with minimal metadata retention (validated repeatedly by court subpoenas).
* **[Briar](https://briarproject.org):** Peer-to-peer encrypted messaging designed specifically for activists and journalists when the internet is shut down. It syncs directly over Bluetooth, Wi-Fi, or Tor without relying on central servers.
* **[OnionShare](https://onionshare.org):** Lets you securely and anonymously share files, host static websites, or receive whistleblower drops directly from your own computer over a temporary Tor `.onion` address—no third-party cloud storage required.

## 3. File Encryption, Passwords & Whistleblower Drops

* **[VeraCrypt](https://veracrypt.fr):** Audited, open-source disk and container encryption. Useful for encrypting entire external drives or creating hidden, plausibly deniable encrypted volumes.
* **[age (Actually Good Encryption)](https://github.com):** A modern, minimalist, zero-configuration file encryption tool that replaces clunky GPG setups with simple public/private keys and passphrases.
* **[KeePassXC](https://keepassxc.org):** Completely offline, open-source password manager that stores credentials in a local, AES-256 encrypted database file—zero cloud sync required.
* **[SecureDrop](https://securedrop.org):** The industry-standard, air-gapped whistleblower submission system used by major newsrooms and human rights organizations to receive sensitive documents safely.

## 4. Forensic Documentation & Chain of Custody

* **[ProofMode](https://proofmode.org) (Guardian Project):** Automatically captures cryptographic SHA-256 hashes, device sensor data, timestamps, and PGP signatures the moment a photo or video is taken on a phone—proving a file hasn't been tampered with before court or UN submission.
* **[Tella](https://tella-app.org):** An encrypted mobile documentation app built for high-risk environments. It stores photos, audio, and notes inside an encrypted container hidden behind a fake calculator disguise, with a one-tap emergency wipe button.
* **[MAT2 (Metadata Anonymisation Toolkit)](https://0xacab.org):** Strips hidden identifying metadata (GPS coordinates, camera serial numbers, author names, edit history) from PDFs, Office files, images, and audio before publishing.

## 5. Offline Research & Deterministic Verification

* **[Kiwix](https://kiwix.org):** Lets you download and search massive archives—including all of Wikipedia, medical encyclopedias, legal references, and technical docs—completely offline on a phone or laptop.
* **Standard CLI Hashing & Timestamps (`sha256sum` + [OpenTimestamps](https://opentimestamps.org)):** Instead of complex simulated enclaves, generating a local `sha256sum` of a file and anchoring that hash to a public blockchain timestamp via `ots` proves a document existed at an exact date and time without revealing its contents.

---

## ⚠️ Golden Rules for Using LLMs Alongside These Tools

1. **Never let an LLM generate cryptographic code, network rules, or security configurations.** Use audited tools from the list above.
2. **Never feed raw, unredacted witness identities or operational plans into a cloud LLM.** Even with chat history turned off, API logs and provider subpoenas exist.
3. **Treat any LLM summary of primary evidence as an unverified draft.** Always verify dates, names, and legal citations against the original source using deterministic tools (`grep`, `diff`, or offline Python checks).
