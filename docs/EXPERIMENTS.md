# Experiments

## Question

How well can someone who sees only encrypted records guess which of eight topics an answer is about,
and how much do defences reduce this when the attacker adapts to them?

## Setup

- **Data:** 1,139 answers, see [DATASET.md](DATASET.md). An attacker sees the size and time of each TLS
  record from the server, starting at the request.
- **Traffic:** computed by the same shaper code that the server runs. A test compares it with recorded
  TLS records, and the live check below compares it on the whole held-out set.
- **Evaluation:** five folds, stratified by topic: three to train, one to stop early, one to test. Every
  answer is tested once per seed. Three seeds change both folds and models.
- **Adaptive attackers:** models are trained and tested on traffic with the same defence. An attacker who
  has only seen undefended traffic is far weaker and would make any defence look good.

| Attacker | Sees | Model |
|---|---|---|
| `length` | Record count, bytes, duration | Logistic regression |
| `ngram` | Exact sizes, one to three in a row | TF-IDF and a linear classifier |
| `lightgbm` | 19 statistics, first 96 sizes and gaps | Boosted trees |
| `cnn` | Up to 320 sizes and gaps, total count | 1D convolutions, kernels 1, 3 and 5 |

**Measures.** *Accuracy* is the mean over topics, so guessing gives 12.5 %. *Leakage* is
`(accuracy - 12.5 %) / 87.5 %`: 0 means guessing, 1 means always right. Intervals are 95 % bootstrap
intervals over answers. The budget of 0.10 was fixed before any result was seen. The gate compares it
with the *upper* limit of the *strongest* attacker in its worst seed.

## Results

### Accuracy of retrained attackers

Mean of three seeds. Guessing gives 12.5 %.

| Traffic | `length` | `ngram` | `lightgbm` | `cnn` | Worst-case leakage |
|---|---|---|---|---|---|
| Plain TLS | 23.4 % | 43.2 % | 35.4 % | 39.1 % | 0.387 |
| Batches of 8 tokens | 26.3 % | 26.9 % | 31.9 % | 28.6 % | 0.263 |
| Random padding, 0 to 32 bytes | 19.4 % | 19.4 % | 25.0 % | 23.2 % | 0.185 |
| 32-byte buckets | 15.4 % | 12.6 % | 21.5 % | 22.0 % | 0.142 |
| Uniform frames | 14.7 % | 12.5 % | 20.2 % | 14.8 % | 0.125 |
| **Hush: uniform frames at a fixed rate** | 13.5 % | 12.5 % | 16.1 % | 15.6 % | 0.074 |

![Accuracy per defence](../results/leakage.png)

### Attackers must adapt

Models trained on plain TLS only, then tested on each defence:

| Traffic | `ngram` | `lightgbm` |
|---|---|---|
| Plain TLS | 43.2 % | 35.4 % |
| Batches of 8 tokens | 11.3 % | 12.3 % |
| Random padding, 0 to 32 bytes | 13.0 % | 15.4 % |
| 32-byte buckets | 12.5 % | 15.2 % |
| Uniform frames | 12.5 % | 14.0 % |
| **Hush: uniform frames at a fixed rate** | 12.5 % | 12.9 % |

![Unaware and adaptive attackers](../results/adaptive.png)

### Cost

`bandwidth` compares the bytes that the application sends. With HTTP and TLS overhead included, an answer
takes 3.5 KB on plain TLS and 13.5 KB with Hush, 3.9 times as much. `tail seconds` is the time the
connection stays busy after the last word.

| Traffic | bandwidth | mean delay ms | p95 delay ms | first token delay ms | tail seconds |
|---|---|---|---|---|---|
| Plain TLS | 1 | 0 | 0 | 0 | 0.062 |
| Batches of 8 tokens | 0.557 | 283.04 | 386.167 | 568.856 | 0.008 |
| Random padding, 0 to 32 bytes | 2.64 | 0 | 0 | 0 | 0.062 |
| 32-byte buckets | 3.281 | 0 | 0 | 0 | 0.062 |
| Uniform frames | 4.242 | 0 | 0 | 0 | 0.062 |
| **Hush: uniform frames at a fixed rate** | 8.583 | 29.971 | 33.483 | 29.415 | 2.093 |

### Sizes or times?

LightGBM with one kind of information removed:

| Traffic | Sizes only | Times only |
|---|---|---|
| Plain TLS | 35.9 % | 21.5 % |
| Uniform frames | 18.3 % | 20.2 % |

### Rounding the length

Hush with different `length_step` values (0 means no rounding). The bound is the best accuracy that *any*
attacker could reach on this data from the record count alone.

| Step | `length` | `lightgbm` | Counting bound |
|---|---|---|---|
| 0 | 14.9 % | 16.0 % | 43.7 % |
| 16 | 14.8 % | 15.8 % | 23.2 % |
| 64 | 13.5 % | 16.1 % | 19.7 % |
| 128 | 16.0 % | 15.7 % | 17.1 % |
| 256 | 12.5 % | 12.1 % | 13.7 % |

### Control

With shuffled topic labels every attacker should fall to 12.5 %: `length` 11.4 %, `ngram` 12.5 %, `lightgbm` 12.0 %, `cnn` 12.0 %.

### Real TLS

All 228 held-out answers were sent over real TLS 1.3 connections on one machine and recorded by the tap.
The `cnn` was trained on simulated traffic of the training split only.

| Traffic | Same record sizes as simulated | Accuracy, simulated | Accuracy, real TLS |
|---|---|---|---|
| Plain TLS | 100.0 % | 45.7 % (40.0 to 51.9) | 39.7 % (34.6 to 45.4) |
| **Hush: uniform frames at a fixed rate** | 95.2 % | 18.0 % (15.4 to 20.5) | 16.2 % (13.2 to 19.1) |
