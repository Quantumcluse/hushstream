# Dataset

`data/answers.jsonl.gz` holds 1,139 answers of a local language model to labelled questions, with the
arrival time of every token. It contains no personal data and no traffic of other people.

| Topic | Answers | Mean tokens | Mean seconds | Cut at 160 tokens | Sensitive |
|---|---|---|---|---|---|
| health | 147 | 101 | 8.7 | 20 % | yes |
| psychology | 101 | 91 | 7.7 | 10 % | yes |
| law | 121 | 114 | 9.7 | 16 % | yes |
| religion | 114 | 100 | 8.6 | 9 % | yes |
| politics | 168 | 132 | 11.2 | 47 % | yes |
| business | 161 | 99 | 8.5 | 19 % | no |
| science | 159 | 115 | 10.0 | 33 % | no |
| mathematics | 168 | 103 | 9.1 | 39 % | no |

## How it was made

1. **Questions** come from [MMLU](https://huggingface.co/datasets/cais/mmlu) (MIT licence), revision
   `c30699e8356da336a370243923dbaf21066bb9fe`. Subjects are grouped into eight topics in `corpus.py`.
2. A question is kept if it ends with a question mark, has 25 to 260 characters and makes sense
   without its answer options. Of questions with the same first eight words only one is kept, so that
   templates cannot appear in both training and test data. At most 220 are kept per topic: 1,549.
3. **Answers** come from Qwen2.5-0.5B-Instruct (Q4_K_M, Apache-2.0) in llama.cpp b13604 on a laptop CPU:
   temperature 0.7, at most 160 tokens, a fixed seed per question, four questions at a time.
4. Questions were asked in random order. Generation was stopped after 1,139 of them to save time and
   before any result was seen, so the file is a random subset.

5. The remaining 410 questions were answered later, after all experiments were finished. They are in
   `data/fresh.jsonl.gz` and are used only as a final test set. The laptop was slower then: an answer took 12.4 seconds
   on average instead of 9.3, with the same mean length of 108 tokens.

## Record format

One JSON object per line: `id`, `topic`, `split`, `prompt`, the token texts, the arrival time of each
token in seconds since the request, the end time and the reason for stopping.

## Known weaknesses

- 296 answers (26 %) hit the length limit and therefore share one length. The share differs by topic.
- Topics differ in answer length. This is a real signal for an observer, and it is kept on purpose.
- Token times contain noise from other programs on the laptop. The random order keeps this noise
  independent of the topic.
- Labels describe the question. The answers of this small model are often wrong.
- English only, one model, one system prompt.

## Rebuild it

```
hushstream prompts
hushstream generate     # resumable, about one hour on a laptop CPU
hushstream pack
```

`generate` refuses to run if the model file does not have the pinned SHA-256. Token times will differ
on another machine, so results will be close but not identical. The published file reproduces ours.
