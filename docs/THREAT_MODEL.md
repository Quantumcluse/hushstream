# Threat model

## What is protected

| Asset | Why it matters | Where it lives |
|---|---|---|
| Topic of a conversation | Health, legal, religious or political questions can harm the person who asked | Encrypted stream |
| Text of questions and answers | Same | Encrypted stream; never logged or stored by the server |
| Access tokens | Whoever holds one can use the service | User's environment; only a SHA-256 hash on the server |
| Traffic policy and audit report | Weakening them silently removes the protection | `state/`, signed |
| Signing, server and CA keys | Whoever holds them can impersonate a role | `state/`, never in Git |
| Language model and detector files | A replaced file changes behaviour | Pinned or signed SHA-256 |

## Attackers

| Attacker | Can do | Handled by |
|---|---|---|
| **Passive observer** (Wi-Fi owner, provider, state) | Read the size, time and direction of every TLS record; knows this code, the policy and the training data; trains models on defended traffic | Traffic shaping, padded requests |
| **Active attacker on the path** | Also change, drop, delay or inject packets | TLS 1.3 with certificate and host name checks; end-of-stream marker reveals truncation |
| **Unauthorised user** | Reach the port, guess or replay tokens | 256-bit tokens, expiry, revocation, roles, rate limit |
| **Careless or malicious operator** | Edit the policy, disable shaping, restore an old policy | Two signatures, leakage budget capped by the auditor, version check, client-side conformance check |
| **File tamperer** | Replace the model or detector files | SHA-256 checks; detectors are plain tensors, not pickles |

## Security objectives

1. **Confidentiality of content:** TLS 1.3 only.
2. **Confidentiality of topic:** measured leakage of the active profile stays within a signed budget.
3. **Integrity and authenticity:** of the stream, the policy, the audit report and the model files.
4. **Access control:** only valid tokens reach the model; only auditors read the audit report.
5. **Fail closed:** missing, invalid, expired, older or over-budget evidence stops the server.

## Assumptions

- The server, the client device and their operating systems are not compromised.
- `llama-server` listens on the loopback interface. Its traffic is not encrypted.
- The observer cannot see inside the server, for example its power use or memory.
- Operator and auditor do not work together. Whoever holds both keys can approve anything.

## Not protected

- **That a chat takes place,** when it starts, who talks to whom, and how many questions are asked.
- **The length class of an answer.** The number of frames is rounded up, not hidden completely.
- **Overload.** If the server cannot keep the fixed rate, its delays may depend on load.
- **Leaks that our attackers did not find.** The audit is a measurement, not a proof, except for the
  counting bound described in the README. A stronger attacker with more data may do better.
- **Denial of service.** Limits exist per token, not for floods of connections.
- **Safety of the answers.** The language model is small and often wrong.

## Risk register

Likelihood and impact are our own estimates, from 1 (low) to 5 (high).

| Risk | Before | After | Remaining reason |
|---|---|---|---|
| Observer infers a sensitive topic | 4 × 4 = 16 | 2 × 4 = 8 | Length class, unknown attackers |
| Observer reads the text | 2 × 5 = 10 | 1 × 5 = 5 | Compromised endpoint or key |
| Shaping is switched off unnoticed | 3 × 4 = 12 | 1 × 4 = 4 | Collusion of both roles |
| Stolen token is used | 3 × 3 = 9 | 2 × 3 = 6 | Valid until expiry or revocation |
| Replaced model file runs | 2 × 5 = 10 | 1 × 5 = 5 | Pinned hash changed in the source |

## Dependencies

`pip-audit` checked the versions in `requirements.lock.txt` on 22 December 2026 and reported two issues. Neither
had a fixed version at that time.

| Package | Issue | Why it does not apply here |
|---|---|---|
| LightGBM 4.7.0 | CVE-2026-92786: a crafted text model can write outside its memory | LightGBM models are trained in memory and never loaded from a file |
| Pillow 13.0.0 | CVE-2026-137940: arithmetic on a crafted image can crash the process | Pillow is only used by Matplotlib to write our own charts |

The chat service itself needs neither package. Both belong to the optional `audit` extra.

## Ethics

All traffic in this project is our own: a local model, public questions and the loopback interface.
The tap needs to be placed between a client and a server that you run. Do not use it, or the
detectors, on traffic of other people. Intercepting communication without authorisation is a crime
in most countries, including under Pakistan's Prevention of Electronic Crimes Act, 2016.
