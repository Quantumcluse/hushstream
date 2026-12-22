# Architecture

```mermaid
flowchart LR
  subgraph Client device
    C[Client<br/>pads requests<br/>checks policy and shape]
  end
  subgraph Network
    T[Tap<br/>no keys<br/>record sizes and times]
  end
  subgraph Server
    S[Chat service<br/>TLS 1.3, tokens, roles] --> H[Shaper]
    H --> S
    L[Local language model] --> H
  end
  C <--> T <--> S
  T --> A[Auditor models<br/>guess the topic]
  A -->|signed leakage report| G{Gate}
  O[Operator] -->|signed policy| G
  G -->|allows start| S
```

## Modules

| Module | Purpose |
|---|---|
| `corpus.py`, `collect.py` | Select labelled questions; record a local model answering them, token by token |
| `framing.py` | Frames with an encrypted header, content and padding |
| `shaper.py` | Decides size and send time of each frame; used by server **and** audit |
| `server.py`, `client.py` | Chat over TLS 1.3; the client verifies what the server promised |
| `backend.py` | Local model through llama.cpp, or a replay of recorded answers |
| `tap.py`, `observe.py` | The observer's view: TLS record headers, turned into features |
| `auditor.py`, `metrics.py` | Attack models, cross-validation, leakage with uncertainty |
| `policy.py`, `pki.py`, `auth.py` | Signed policy and audit, keys and certificates, access tokens |
| `experiments.py`, `capture.py`, `report.py`, `figures.py` | Cached experiments, live validation, tables, figures |
| `dashboard.py`, `web/` | Side-by-side demonstration |

## Shaping

A language model produces text token by token. Sent as they come, tokens give each TLS record a
size that follows the length of the word inside. The shaper has these mechanisms:

| Mechanism | Setting | Hides | Costs |
|---|---|---|---|
| Batching | `batch_tokens` | Single token lengths | Delay |
| Random padding | `random_pad` | Exact sizes, partly | Bandwidth |
| Buckets | `bucket` | Sizes within a bucket | Bandwidth |
| Fixed frames | `frame_size` | All sizes | Bandwidth |
| Count rounding | `length_step` | Exact answer length | Dummy frames at the end |
| Fixed rate | `interval_ms` | Token timing, time to first token | Delay, dummy frames |

With a fixed frame size and a fixed rate, the only thing that differs between two answers is the
number of frames, and that is rounded up. This makes the remaining leak countable: see
`metrics.count_bound`.

The rate must be well above the timer resolution of the system, about 15 ms on Windows. After a
stall the schedule moves on instead of catching up, because a burst would be visible.

TLS 1.3 has record padding of its own (RFC 8446, section 5.4), but Python's `ssl` module does not
expose it. Padding inside the application stream has the same effect, since TLS encrypts it.

## From measurement to permission

1. `experiment` trains every attack model on the traffic of every profile.
2. `audit` takes the strongest attack per profile, with the upper end of its confidence interval,
   and signs the report with the **auditor** key.
3. `approve` writes a policy with one profile, a leakage budget, an expiry date and the hash of the
   report, and signs it with the **operator** key.
4. `serve` verifies all of it. The profile is identified by a hash of its parameters, so changing
   one number makes the audit void.
5. The client verifies the operator's signature and checks that the frames it receives have the
   promised shape.

## Cryptography

| Purpose | Choice |
|---|---|
| Transport | TLS 1.3 only (cipher suites negotiated by OpenSSL), session tickets off |
| Certificates | ECDSA P-256 with SHA-256; private CA valid for 365 days, server certificate 90 days |
| Policy and audit signatures | Ed25519 over canonical JSON, with the document kind in the signed data |
| Signing keys at rest | PKCS#8, encrypted when `HUSHSTREAM_KEY_PASSPHRASE` is set; readable by the owner only |
| Tokens | 256 random bits, stored as SHA-256, compared in constant time |
| File integrity | SHA-256: pinned for the language model, in the signed audit for detectors |

All primitives come from OpenSSL through Python's `ssl` module and the `cryptography` package.
Nothing is home-made.

The server's TLS key is stored without a passphrase so that the service can start unattended.
File permissions protect it.
