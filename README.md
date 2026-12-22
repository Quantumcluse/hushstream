# Hushstream

**Encrypted chat still leaks its topic. Hushstream measures the leak with machine learning, closes most
of it, and refuses to run without signed proof.**

![Side-by-side demo](docs/images/demo.png)

*One example, chosen because the attack succeeds. On average it succeeds in 43 % of cases on plain TLS.*

## The problem

AI chat services send answers word by word. TLS encrypts each piece but not its size or timing. Because
sizes follow word lengths, someone who only watches the encrypted traffic can guess whether you are
asking about your health, a legal problem or your religion. This attack is published and works on
commercial services ([Weiss et al.](https://www.usenix.org/conference/usenixsecurity24/presentation/weiss),
[Whisper Leak](https://arxiv.org/abs/2511.03675)).

Hushstream is a small, complete chat service that takes this leak seriously:

- **Attack:** four machine learning models play the eavesdropper and guess the topic from traffic alone.
- **Defence:** a traffic shaper sends equal-sized frames at a fixed rate.
- **Gate:** an auditor signs the measured leakage. The server starts only if the active defence was
  audited with exactly these settings and stays within a signed budget.

## Results

| Traffic | Accuracy of the best attacker | Worst-case leakage | Within budget (0.10) |
|---|---|---|---|
| Plain TLS | 43.2 % | 0.387 | no |
| Batches of 8 tokens | 31.9 % | 0.263 | no |
| Random padding, 0 to 32 bytes | 25.0 % | 0.185 | no |
| 32-byte buckets | 22.0 % | 0.142 | no |
| Uniform frames | 20.2 % | 0.125 | no |
| **Hush: uniform frames at a fixed rate** | 16.1 % | 0.074 | yes |

Eight topics, so guessing gives 12.5 %. Attackers were retrained on every defence. *Leakage* runs from
0 (guessing) to 1 (always right); the table shows the upper confidence limit of the strongest attacker.

Hushstream puts 13.5 KB per answer on the wire instead of 3.5 KB (3.9 times), delays words by 30 ms on
average and keeps the connection busy for 2 seconds after the answer.

Two further checks agree with the table:

- **Fresh answers:** on 410 answers recorded after everything was finished, the best attacker reached 43.6 % on plain TLS
  and 15.0 % with Hushstream.
- **Real connections:** over real TLS with 228 held-out answers, the neural attacker reached 42.8 % and 18.0 %.

[All results](docs/EXPERIMENTS.md).

## How it works

```mermaid
flowchart LR
  C[Client] <-->|TLS 1.3| T([Eavesdropper<br/>sizes and times only]) <-->|TLS 1.3| S[Chat server]
  L[Local language model] --> H[Traffic shaper] --> S
  T -.-> A[Auditor models] -->|signed leakage report| G{Gate}
  O[Operator] -->|signed policy| G --> S
```

| Security goal | How |
|---|---|
| Hide the text | TLS 1.3 only, private certificate authority |
| Hide the topic | Fixed frame size, fixed rate, rounded length, padded requests |
| Control access | Random 256-bit tokens stored as hashes, two roles, expiry, revocation, rate limit |
| Prevent a silent downgrade | Ed25519-signed policy and audit, separate keys, budget capped by the auditor, rollback check |
| Let users check | The client verifies the signed policy and that real frames match it |
| Trust model files | Pinned or signed SHA-256; no pickle files |

More: [architecture](docs/ARCHITECTURE.md), [threat model](docs/THREAT_MODEL.md),
[dataset](docs/DATASET.md), [experiments](docs/EXPERIMENTS.md).

## Install

Python 3.11 or newer.

```
python -m venv .venv
.venv\Scripts\activate          # Linux and macOS: source .venv/bin/activate
pip install -e ".[audit,dev]"
```

`requirements.lock.txt` lists the exact versions that produced the results.

## Try the demo

The demo replays recorded answers, so no language model is needed.

```
hushstream keygen               # certificates and signing keys in state/
hushstream audit                # auditor signs the measured leakage
hushstream approve              # operator signs the policy
hushstream demo --replay        # open http://127.0.0.1:8765
```

The measurements (`runs/cells/`) and the two trained eavesdroppers (`detectors/`) are included, so this
takes a minute.

To run the real service with a live model, put
[llama.cpp](https://github.com/ggml-org/llama.cpp/releases/tag/b13604) in `tools/llama/` and
[qwen2.5-0.5b-instruct-q4_k_m.gguf](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF) in `models/`:

```
hushstream serve
hushstream token --name me      # printed once; put it in HUSHSTREAM_TOKEN
hushstream chat "Why do vaccines work?"
```

Set `HUSHSTREAM_KEY_PASSPHRASE` before `keygen` to encrypt the signing keys.

## Reproduce the results

```
hushstream experiment main naive control features length_step fresh
hushstream capture open hush    # the same answers over real TLS, about 6 minutes
hushstream report               # tables and figures in results/
pytest
```

Finished measurements are cached in `runs/cells/`. Delete that folder to measure again; the main
comparison takes about 30 minutes on a laptop CPU, and an interrupted run continues where it stopped.
`hushstream detectors` trains the two eavesdroppers again; run `audit` and `approve` afterwards.

## Limitations

- It hides the topic, not the fact that you are chatting, when, or with which server.
- The rough length of an answer remains visible.
- The audit is a measurement with four attackers and 1,549 answers of one small model. It is not a proof:
  a stronger attacker with more data could do better.
- The fixed rate costs time and bandwidth. See the results.
- One question per connection. Repeated questions could be combined by an observer.
- A teaching and research prototype, not a reviewed product.

Use the tap and the detectors only on traffic you are allowed to inspect.

## Team

BS Artificial Intelligence, BSAI-F23-B, Air University, Islamabad.

- **Syed M. Hadi Hassan**, project lead
- **Maryum Zahra**, collaborator

## License

Code: [MIT](LICENSE). Questions: MMLU (MIT). Answers were generated with Qwen2.5-0.5B-Instruct (Apache-2.0).
