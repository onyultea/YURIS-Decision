![YURIS-Decision — a bilingual decision model by ONYULTEA](assets/cover.svg)

# YURIS-Decision

![License](https://img.shields.io/badge/license-Apache--2.0-blue) ![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-onyul--ai%2FYURIS--Decision-yellow) ![Languages](https://img.shields.io/badge/languages-Korean%20%7C%20English-green) ![Typed Decisions](https://img.shields.io/badge/Typed%20Decisions(zero--shot)-0.7955-brightgreen) ![Korean Jev Decision Index](https://img.shields.io/badge/Korean%20Jev%20Decision%20Index-75.61-orange)

**Weights and model card: [onyul-ai/YURIS-Decision](https://huggingface.co/onyul-ai/YURIS-Decision)** ·
**Code, examples and documentation: [onyultea/YURIS-Decision](https://github.com/onyultea/YURIS-Decision)**

**A bilingual decision model by [ONYULTEA](https://onyultea.kr)** · *In collaboration with [Hallym University](https://www.hallym.ac.kr)*

[English](#overview) · [한국어](#yuris-decision-한국어)

## Overview

YURIS-Decision makes structured decisions about a case. Given a state — a text or a structured record — and a question, it returns a probability for every option: pick one of several options, yes or no, or a level on an ordered scale. It answers in one forward pass per question and generates no text, so the result is a probability distribution that can be thresholded directly, not a sentence to be parsed.

It is a LoRA adapter of 61 M parameters on the 31B open-weight decision model `chinhnc/Quyet-1.0-Large`, with a second, optional adapter for Korean. The adapters were trained on Korean data only. On English their job is to keep the base model's ability; what they add is Korean.

Where the numbers stand: **0.7955 accuracy on the Typed Decisions test split (zero-shot)** and **75.61 on the Korean Jev Decision Index v0.2** (Korean specialist adapter). Both are self-scored with the benchmarks' own scoring rules and can be re-scored from the published prediction files. The first is submitted to the benchmark's maintainers for a re-score.

## Contents

- [Overview](#overview)
- [Facts at a glance](#facts-at-a-glance)
- [Results](#results)
  - [1. Typed Decisions (English), zero-shot](#1-typed-decisions-english-zero-shot)
  - [2. Korean Jev Decision Index v0.2: 13 public Korean benchmarks](#2-korean-jev-decision-index-v02-13-public-korean-benchmarks)
  - [3. Our models side by side](#3-our-models-side-by-side)
  - [4. What is not measured](#4-what-is-not-measured)
- [How it works](#how-it-works)
- [Training methodology](#training-methodology)
- [Training data and licences](#training-data-and-licences)
- [What "zero-shot" means here](#what-zero-shot-means-here)
- [Known limitations](#known-limitations)
- [Usage](#usage)
- [Where it fits](#where-it-fits)
- [The two-model ensemble (0.8070)](#the-two-model-ensemble-08070)
- [Evaluation files](#evaluation-files)
- [Repository layout](#repository-layout)
- [License and notices](#license-and-notices)
- [Acknowledgements](#acknowledgements)
- [Development](#development)
- [Citation](#citation)
- [FAQ](#faq)
- [한국어](#yuris-decision-한국어)

## Facts at a glance

| Item | |
|---|---|
| Model | YURIS-Decision — a LoRA adapter on a public 31B decision model, released on 2026-12-21 by ONYULTEA |
| Base model | `chinhnc/Quyet-1.0-Large`: Gemma-4-31B-it with its authors' merged LoRA, Apache-2.0, loaded in 4-bit (NF4) |
| Adapters | a default (unified) adapter and a Korean specialist, about 61 M parameters each (LoRA rank 8), 123 MB each |
| Input | a state (text or structured JSON) and questions of three types: `choice` (2–10 options), `noul` (yes/no), `score` (2–10 ordered levels) |
| Output | one probability per option; for yes/no, the probability that the statement is true |
| Languages | Korean and English. A prompt that contains Hangul is read by the Korean specialist; every other prompt by the default adapter |
| Prompt limit | 8,000 tokens per prompt. Longer states are shortened to fit: lists keep their tail, everything else its head |
| Hardware | one 24 GB GPU (15–17 GB in use with the 4-bit base model) |
| Speed | about 25 minutes for the 2,000 Typed Decisions decisions with option rotation, on one RTX 3090 |
| Benchmarks | Typed Decisions: 0.7955 accuracy, zero-shot · Korean: 13 public Korean benchmarks (Korean Jev Decision Index v0.2), index 75.61 with the Korean specialist — both self-scored |
| Published | adapter weights, inference code, runners, prediction files, score files, this documentation |
| Not published | the training code, the in-house Korean decision sets, and the recipe of the earlier multi-model YURIS-ZS combination |
| License | Apache-2.0 for the adapters and the code; the base model keeps its own license and notice |

## Results

![Scoreboard — Typed Decisions accuracy and Korean Jev Decision Index by area](assets/scoreboard.svg)

Both benchmarks are scored with the benchmark's own rule over the whole test set, from prediction files that are published here. Every number on this page is self-scored unless it says otherwise.

### 1. Typed Decisions (English), zero-shot

| | |
|---|---|
| Benchmark | [Typed Decisions](https://huggingface.co/datasets/LocalLLaMA/typed-decisions), `test` split — four workflows, 100 cases each |
| Decisions | 2,000 (400 cases × 5 questions); every decision answered |
| Scoring | the benchmark's reference rule: a decision is right when the predicted option with the highest probability is the gold option |
| Accuracy | **0.7955** (1,591 / 2,000) |
| 95 % interval | 0.776 – 0.815 (case-level bootstrap, 10,000 resamples) |
| Status | self-scored; submitted for the maintainers' re-score on 2026-12-21 ([discussion #115](https://huggingface.co/datasets/LocalLLaMA/typed-decisions/discussions/115)) |

| Accuracy ↑ | KL from gold ↓ | Brier ↓ | ECE ↓ |
|---|---|---|---|
| **0.7955** (1,591 / 2,000) | 0.2556 | 0.1044 | 0.0188 |

![Typed Decisions by decision type](assets/typed-by-type.svg)

| Decision type | Decisions | Accuracy | 95 % interval | KL | Brier | ECE |
|---|---:|---:|---|---:|---:|---:|
| `choice` — pick one option | 600 | 0.7483 | 0.712 – 0.784 | 0.2924 | 0.1195 | 0.0362 |
| `noul` — yes / no | 600 | 0.8717 | 0.842 – 0.900 | 0.1237 | 0.0627 | 0.0315 |
| `score` — level on a scale | 800 | 0.7738 | 0.745 – 0.803 | 0.3268 | 0.1242 | 0.0363 |
| all | 2,000 | 0.7955 | 0.776 – 0.815 | 0.2556 | 0.1044 | 0.0188 |

The first 200 cases score 0.7820 and the last 200 cases 0.8090.

**Where that stands.** The benchmark's zero-shot table listed 54 models on 2026-12-21, the best of them at 0.791 — which is this model's base model. YURIS-Decision is eight decisions higher, and with an interval of 0.776 – 0.815 the two cannot be told apart on this test. In plain terms: on the English benchmark the adapter's contribution is that it keeps the base model's English ability. The gain is on the Korean side (next section).

**Reference points from the benchmark itself.** The gold answers are the average of three samples from a teacher model of roughly 4B class, and that teacher agrees with itself on 0.735 of the decisions. A score far above 0.735 usually means a model has learned the teacher's habits rather than the task. Two more reference rows of the benchmark are "Prior" at 0.470 and "Uniform" at 0.308.

**Evaluation protocol.**

- Each question is one request. The prompt holds the state, the question and the lettered options; the answer is read from the logits of the option letters at the last prompt position.
- Choice questions are read once per cyclic rotation of the options, and the readings are averaged. The temperatures are the base model's published constants for each question type (choice 1.3007, yes/no 1.4957, level 1.3159). Nothing is fitted at inference time: no per-question priors, no gates, no tie rule.
- The runners read states and questions only. Labels are used for scoring, after the predictions are written.
- The score above is the benchmark's reference rule. Re-scoring the published file with a re-implementation of that rule reproduces every figure.

**Statistical note.** The intervals come from a case-level bootstrap: the 400 cases are drawn with replacement 10,000 times, and each draw keeps a case's five decisions together (seed 20261222).

**Reproducibility.** The predictions are in `eval/typed-decisions/predictions.jsonl` (SHA-256 `c4c380d420b5a5e5ef7525406469b62c30721486f95bc2e8111e3e0924bbbad6`). A re-run is not bit-exact, because 4-bit arithmetic depends on how prompts are batched: on the first 60 test cases (300 decisions) a fresh run with this code changed 2 argmaxes against the published file (mean absolute probability difference 0.0026, maximum 0.021). A full re-run therefore lands within a few decisions of 1,591.

```bash
python run_typed_decisions.py --parquet test-00000-of-00001.parquet --adapter onyul-ai/YURIS-Decision > preds.jsonl
```

### 2. Korean Jev Decision Index v0.2: 13 public Korean benchmarks

The index is built from 13 test units that come from 14 public Korean benchmarks — 82,452 items in all. This section lists each benchmark on its own, and then the index they add up to.

| | |
|---|---|
| Benchmark | [Korean Jev Decision Index v0.2](https://huggingface.co/datasets/bzantium/korean-jev-decision-index) — 13 public Korean test units in five areas |
| Items | 82,452; all answered |
| Scoring | the index's official `score.py`; a chance-adjusted skill score from 0 to 100, weighted over five areas |
| Index | **75.61** |
| Model | the Korean specialist adapter (`korean/`) |
| Status | self-scored. The index has no official leaderboard, and the scorer itself reports `official_jev_index: false`. No third party has re-scored it |

| Index | Language | Knowledge & reasoning | Retrieval | Tools | Arts |
|---|---:|---:|---:|---:|---:|
| **75.61** | 80.90 | 66.70 | 59.54 | 95.69 | 80.40 |

Area weights: language 25.8 %, knowledge and reasoning 25.8 %, retrieval 20.0 %, tools 18.3 %, arts 10.0 %.

![Korean Jev Decision Index by unit](assets/korean-by-unit.svg)

| Area | Benchmark | Decision the model makes | Items | Raw accuracy | Skill |
|---|---|---|---:|---:|---:|
| Language | KoBEST SentiNeg | sentiment of a sentence | 370 | 0.989 | 97.84 |
| Language | KoBEST BoolQ | yes / no question on a passage | 1,404 | 0.982 | 96.30 |
| Language | KoBEST WiC | is a word used in the same sense? yes / no | 1,260 | 0.944 | 88.73 |
| Language | RTP-LX (Korean) | toxicity level on an ordered scale | 1,096 | 0.589 | 68.55 |
| Language | SQuARe | is this response acceptable? yes / no | 12,198 | 0.767 | 53.09 |
| Knowledge & reasoning | KoBEST COPA | pick the plausible alternative (2 options) | 901 | 0.988 | 97.56 |
| Knowledge & reasoning | KoBEST HellaSwag | pick the plausible continuation (4 options) | 498 | 0.964 | 95.18 |
| Knowledge & reasoning | GSM8K (Korean) | pick the answer to a math word problem, in a 4-option and a 10-option form | 1,598 | 0.850 · 0.775 | 77.47 |
| Knowledge & reasoning | KMMLU | 45 subjects, 4 options | 34,996 | 0.697 | 60.23 |
| Knowledge & reasoning | NOLLI | three grid-puzzle families; every cell of a case must be right | 23,084 | 7.6 % of cases | 3.07 |
| Retrieval | MIRACL (Korean) | pick the passage that answers the question | 200 | 0.720 | 68.00 |
| Retrieval | NoMIRACL (Korean) | is there a relevant passage? yes / no | 738 | 0.764 | 51.09 |
| Tools | FunctionChat-Bench | tool-use decisions in dialogue: which action, which function, which arguments | 1,323 | 1.000 · 0.951 · 0.729 | 95.69 |
| Arts | multilingual RewardBench (Korean) | pick the better response | 2,786 | 0.902 | 80.40 |
| **all** | **13 units, 14 benchmarks** | | **82,452** | | **75.61** |

Skill is the index's chance-corrected score (0 = chance, 100 = perfect). Raw accuracy is the share of right answers under the benchmark's own labels. For GSM8K the two figures are the 4-option and the 10-option form; for FunctionChat-Bench they are the call decisions, the dialogue action (balanced accuracy) and the queried arguments. MIRACL and NoMIRACL count as one unit in the index, so the retrieval area shows their average.

**What this result is.** It is a specialist result, not a zero-shot one. The Korean specialist was trained on the public train and dev splits of the same datasets the index takes its test items from, so it has seen the task formats. The checkpoint was chosen on held-out Korean validation records, never on index test items.

**For orientation.** This index has no leaderboard, so there is nothing to rank against officially. For scale only: a public Korean-focused 4B decision model reports 72.02 on its card, and, per that card, frontier-class general-purpose API models score 81–83 — on a 2,102-item sample, not on the full set.

**Weak units, stated plainly.** NOLLI (3.07), SQuARe response acceptability (53.09), MIRACL retrieval (59.54) and KMMLU (60.23) are the low scores. NOLLI is a puzzle-like inference task that the training data did not cover.

**Reproducibility.** The predictions are in `eval/korean-jev-decision-index-v0.2.jsonl`, in the index's own request format; `score.py` of the index reproduces 75.61.

```bash
python run_korean_index.py --parquet test.parquet --adapter onyul-ai/YURIS-Decision > preds_ko.jsonl
```

### 3. Our models side by side

| Model | Track | Typed Decisions accuracy | KL | Brier | ECE | Korean index |
|---|---|---:|---:|---:|---:|---:|
| K-Decision-9B-v2 | fitted — trained on the benchmark's `train` split | **0.8305** (maintainers' re-score, rank 1 of the fitted table) | 0.399 | 0.0802 | 0.165 | 57.70 in a public third-party measurement (see note) |
| YURIS-ZS adapter-ensemble | two models, zero-shot file, not for ranked tables | 0.8070 | 0.1195 | 0.0614 | 0.1043 | — |
| **YURIS-Decision** | zero-shot | 0.7955 | 0.2556 | 0.1044 | 0.0188 | **75.61** (Korean specialist) |
| Base model `chinhnc/Quyet-1.0-Large` | zero-shot (the benchmark's listing) | 0.791 | 0.281 | 0.114 | 0.093 | — |

The fitted row and the zero-shot rows are different tracks; the benchmark keeps separate tables for them and they are not comparable. Note on the Korean index of K-Decision-9B-v2: it was measured by a third party, in that model's serving format; we have not measured it ourselves. K-Decision-9B-v2 was built for Typed Decisions and compliance work, and the Korean specialist of YURIS-Decision is the model to use for Korean decisions.

### 4. What is not measured

| | |
|---|---|
| Decision Index 0.3 (the global public suite with its own leaderboard) | not measured |
| Vision or image decisions | not supported — text only |
| The default adapter's own score on the Korean index | not measured; the published Korean score is the specialist's |
| Production workloads | not validated. The model has been evaluated on the two public benchmarks above only |

## How it works

![How YURIS-Decision reads a question](assets/how-it-works.svg)

1. The state and one question go into the prompt, with the options lettered A, B, C and so on.
2. The model runs once. At the last prompt position it scores every letter.
3. The option letters' scores become a probability distribution over the options.
4. For `choice` questions every cyclic rotation of the options is read as well, and the readings are averaged back into the original order.

Nothing is generated at any point. A prompt that contains Hangul is read by the Korean specialist adapter, every other prompt by the default adapter.

| Component | What it is |
|---|---|
| Base | `chinhnc/Quyet-1.0-Large`, 31B, loaded in 4-bit NF4 |
| Default adapter | the Korean specialist's LoRA output at one quarter strength — reads prompts without Hangul |
| `korean/` adapter | the Korean specialist at full strength — reads prompts that contain Hangul |

## Training methodology

**Korean specialist.** A LoRA adapter (rank 8) on the attention and MLP projections of the language layers, trained in two stages on public Korean data plus in-house Korean decision sets — 31,467 decisions in total. The base model was frozen. The checkpoint (stage 2, step 359) was chosen on held-out Korean validation records. The specialist is read without option rotation.

**Default (unified) adapter.** A third stage (38,029 decisions, Korean only) produced a stronger specialist. Its LoRA output was then scaled down to one quarter, so that English behaviour stays that of the base model while Korean ability is kept in a single adapter.

![Choosing the adapter scale](assets/training.svg)

The scale was chosen on the benchmark's public `train` split under a rule written down on 2026-12-16, before any comparison: take the first of four candidates, in a fixed order, that loses no more than 0.7 points of the base model. The base model scores 85.73 on `train`; the candidates scored 81.17, 83.83, 84.35 and 85.35, so the fourth was chosen. An English-retention check on three sets that were never trained on then gave +0.54, +0.53 and −0.20 points against the base model. Option rotation was chosen on a `train` subset (1,500 decisions): 0.8673 with rotation against 0.8620 without.

| Stage | Decisions | Initialized from | Main sources |
|---|---:|---|---|
| 1 | 17,607 | base model | KMMLU, SQuARe, KoBEST HellaSwag |
| 2 | 13,860 | stage 1 | RTP-LX, SQuARe, KMMLU, MIRACL, NoMIRACL, KoBEST HellaSwag, in-house sets |
| 3 | 38,029 | stage 2 | KMMLU, SQuARe, RTP-LX, NoMIRACL, MIRACL, KoBEST HellaSwag, in-house sets |
| total | 69,496 | | |

The Korean specialist is the stage-2 checkpoint. The default adapter is the stage-3 checkpoint with its LoRA output at one quarter strength. Per-source counts, splits and licences are in [`docs/TRAINING_DATA.md`](docs/TRAINING_DATA.md).

## Training data and licences

| Source | Split used | License |
|---|---|---|
| KMMLU | train | CC-BY-ND-4.0 |
| SQuARe (response acceptability) | train | MIT |
| KoBEST HellaSwag | train | CC-BY-SA-4.0 |
| MIRACL, Korean | train | Apache-2.0 |
| NoMIRACL, Korean | dev | Apache-2.0 |
| RTP-LX (toxicity scores of prompts in 27 other languages, as a soft target) | — | ODC-By |
| In-house Korean decision sets | — | ours |

- Every training sample is Korean; no English text was used.
- **No Typed Decisions case is in any training file.** An audit on 2026-12-12 decoded the exact training prompts of the first two stages and compared them with the 400 test states: no identical state, no shared 100-character passage.
- **Korean index overlaps that were found and left in place.** Five KMMLU train items are nearly identical to index test items (four with the same question, one with the same passage and a different question). They were found after the data had been built and were not removed; the effect on the index is below 0.1 point. Shared 100-character passages with NoMIRACL (74 items) and KoBEST BoolQ (26) come from the same Wikipedia articles with different questions. The larger stage-3 KMMLU subset was not re-audited.

## What "zero-shot" means here

- **No Typed Decisions data in training.** The adapters were trained on Korean datasets and in-house Korean decision sets only.
- **Nothing was fitted per question or per option.** No priors, no per-question temperatures, no gates, no tie rule.
- **What `train` was used for:** choosing the adapter scale and the rotation rule, by scoring candidates with `train` labels — which the benchmark's convention counts as zero-shot.
- **Selection disclosure.** The released configuration was read on `test` once, after every choice was made. Two earlier adapters trained on the same base (English specialists, not part of this release) had each been read once before under rules written beforehand (0.7965 on 2026-12-11, 0.7915 on 2026-12-14); for the first, an unrotated reading (0.8005) had been seen before the rotation rule was chosen, and the registration said so.
- **Base model.** Its training data is not disclosed by its author. It scores much higher on `train` (85.73 %) than on `test` (79.1 %), which suggests it has seen that split. Our adapters were not trained on it.

## Known limitations

- On the English benchmark the adapter is within noise of its base model. The gain is on the Korean side.
- The Korean result is a specialist result: the Korean specialist was trained on the public train/dev splits of the index's sources.
- Weak units on the Korean index: NOLLI, SQuARe, MIRACL and KMMLU (see the table above).
- On Typed Decisions, `choice` questions with many options and `score` questions are the weakest types.
- The Korean index has no official leaderboard and no third-party re-score.
- The in-house Korean decision sets, the training code and the sample-construction recipes are not published.
- The default adapter's own score on the Korean index has not been measured.
- The model handles text only.

## Usage

**Installation**

```bash
pip install torch transformers peft accelerate bitsandbytes pyarrow
```

Tested with torch 2.6.0, transformers 5.20.2, peft 0.21.2 and accelerate 1.12.0 on one 24 GB GPU. The base weights (31B, 4-bit) and the two adapters are downloaded from the Hub on first use.

**Quickstart**

```python
from yuris_decision import YurisDecision

m = YurisDecision("onyul-ai/YURIS-Decision")      # 4-bit; korean/ is picked up from the repository

english = ("Invoice INV-1042: total 1,200 USD, vendor 'North Supplies', approved by e-mail on 2026-12-03. "
           "The purchase order PO-77 has not been received.")
questions = [
    {"type": "choice", "instructions": "Which action fits the state?",
     "criteria": {"pay": "Pay the invoice now", "hold": "Hold it until the purchase order arrives",
                  "reject": "Reject the invoice"}},
    {"type": "noul", "instructions": "The invoice needs human review."},
    {"type": "score", "instructions": "How urgent is this invoice?", "criteria": ["low", "medium", "high"]},
]
for q, p in zip(questions, m.decide(english, questions)):
    print(q["type"], {k: round(v, 3) for k, v in p.items()})

# A prompt that contains Hangul is read by the Korean specialist adapter.
korean = "세금계산서 INV-1042: 합계 1,200달러, 공급업체 '북부물산', 2026-12-03 에 메일로 승인됨. 발주서 PO-77 은 아직 접수되지 않음."
questions_ko = [{"type": "choice", "instructions": "어떤 조치가 맞은가?",
                 "criteria": {"pay": "지금 지급한다", "hold": "발주서가 도착할 때까지 보류한다"}}]
print(m.decide(korean, questions_ko)[0])
```

`decide` returns one dictionary per question: the option labels with their probabilities for `choice` and `score`, and `{"true": …, "false": …}` for `noul`. A complete, runnable example is in [`examples/quickstart.py`](examples/quickstart.py).

**API**

```python
m = YurisDecision("onyul-ai/YURIS-Decision")                      # adapters and base from the Hub
m = YurisDecision(adapter="path/to/adapter", korean_adapter="path/to/korean",
                  base_path="path/to/base")                        # or from local folders
m.decide(state, questions)                                        # one state, one or more questions
m.decide_batch([(state_1, questions_1), (state_2, questions_2)])  # many states, batched
```

**Supported decision types**

| Type | Question | `criteria` | Answer |
|---|---|---|---|
| `choice` | pick one of 2–10 options | an object `{label: description}`, or a list of labels | probability per label |
| `noul` | is the statement true? | optional: an object with `true` and `false` descriptions | probability that it is true |
| `score` | a level on an ordered scale, 2–10 levels | a list of level descriptions, lowest first | probability per level (`"0"`, `"1"`, …) |

Each question is a dictionary with `type`, `instructions` and `criteria`. A prompt may hold up to 8,000 tokens; a longer state is shortened to fit, and a question whose text and options alone exceed the limit raises an error instead of being truncated.

**Runners**

```bash
python run_typed_decisions.py --parquet test-00000-of-00001.parquet --adapter onyul-ai/YURIS-Decision > preds.jsonl
python run_korean_index.py  --parquet test.parquet --adapter onyul-ai/YURIS-Decision > preds_ko.jsonl
```

`--parquet` is the benchmark's test file (`LocalLLaMA/typed-decisions`) or the index's test file (`bzantium/korean-jev-decision-index`); `--base_path` loads the base weights from a local folder. On one RTX 3090 the 2,000 Typed Decisions decisions with option rotation take about 25 minutes, the Korean index about 9 hours. The runners read states and questions only.

## Where it fits

YURIS-Decision is built for places that need a decision with a probability rather than generated text:

- **Routing and triage** — which team, queue or step a case goes to next.
- **Gates** — pay, hold or reject; approve or escalate — where a threshold on a probability is needed.
- **Rating** — urgency, severity or priority on an ordered scale.
- **Review tasks** — is this response acceptable, is this passage relevant, how toxic is this prompt. The Korean specialist was trained on public Korean datasets of exactly this kind.

It has been evaluated on the two public benchmarks above only, not on any production workflow. Check calibration on your own data before putting a threshold on the probabilities.

## The two-model ensemble (0.8070)

Averaging this model's probabilities with those of Amos 1 medium — equal weights, no other rule — gives **0.8070 (1,614 / 2,000)** on the same test split (KL 0.1195, Brier 0.0614, ECE 0.1043; 95 % interval 0.787 – 0.827; self-scored; [dataset discussion #114](https://huggingface.co/datasets/LocalLLaMA/typed-decisions/discussions/114)). The paired difference against the single model is +0.0115 with an interval of −0.0005 to +0.0235, so the gain is not statistically established. The pair was chosen with knowledge of an earlier reading of the test split and the file is the best of three scored attempts, so it is **not submitted for the ranked tables**. Its prompts, readout and assembly code are public in [`ensemble/`](ensemble/README.md): the fusion script applied to the two published probability files reproduces the published file byte for byte.

## Evaluation files

| File | What it is | SHA-256 |
|---|---|---|
| `eval/typed-decisions/predictions.jsonl` | this model's Typed Decisions predictions, in the benchmark's submission format | `c4c380d4…bad6` |
| `eval/korean-jev-decision-index-v0.2.jsonl` | the Korean specialist's predictions on all 82,452 index items, in the index's request format | `0aca84c5…7a4b` |
| `eval/typed-decisions/partner-amos-1-medium.jsonl` | the partner model's probabilities used by the two-model ensemble | `f273edcb…7e6f` |

To re-score, run the benchmark's reference scorer on the first file and the index's `score.py` on the second; both reproduce the numbers on this page. The two-model ensemble file has SHA-256 `ade4b4a5…e2de6` and is rebuilt by `ensemble/fuse_predictions.py`.

## Repository layout

```
yuris_decision.py          public entry point (YurisDecision)
yuris_xl.py                inference library (the entry point re-exports it)
run_typed_decisions.py     Typed Decisions runner -> submission-format predictions
run_korean_index.py        Korean Jev Decision Index runner -> index-format predictions
ensemble/                  two-model ensemble: partner readout, fusion script, notes
examples/quickstart.py     three decisions in one call
docs/TRAINING_DATA.md      every training source, its split and its licence
eval/                      the published prediction files
assets/                    the figures of this page and the script that draws them
LICENSE · NOTICE · CITATION.cff
```

The adapter weights are not stored in git — they are on [Hugging Face](https://huggingface.co/onyul-ai/YURIS-Decision).

## License and notices

Apache-2.0 for the adapters and the code. YURIS-Decision is used with `chinhnc/Quyet-1.0-Large` (Apache-2.0; Gemma-4-31B-it with the authors' LoRA); its license and notice stay with it unchanged. `ensemble/amos_readout.py` re-implements the published serving readout of Amos 1 medium (Apache-2.0); that model's weights are not redistributed here. See [`NOTICE`](NOTICE).

## Acknowledgements

We sincerely thank **Prof. Youngwoong Ko** ([School of Software, Hallym University](https://sw.hallym.ac.kr)) for his invaluable guidance and support throughout this research. This work was conducted as an industry–academia collaboration between ONYULTEA and Hallym University.

Built by ONYULTEA · https://onyultea.kr

## Development

Developed by ONYULTEA. YURIS-Decision is the weights model of the YURIS line; K-Decision-9B-v2, the fitted model of the same family, is at [onyul-ai/K-Decision-9B-v2](https://huggingface.co/onyul-ai/K-Decision-9B-v2). Questions and corrections are welcome in the GitHub issues.

## Citation

```bibtex
@misc{onyultea2026yurisdecision,
  title        = {YURIS-Decision: a bilingual decision model by ONYULTEA},
  author       = {{ONYULTEA}},
  year         = {2026},
  howpublished = {\url{https://huggingface.co/onyul-ai/YURIS-Decision}}
}
```

## FAQ

**Is it a chat model?**
No. It never generates text. It reads a state and a question and returns a probability per option.

**Korean first or English first?**
Both. A prompt that contains Hangul goes to the Korean specialist adapter, everything else to the default adapter. On the English benchmark the default adapter keeps the base model's ability (0.7955 against 0.791, within noise); the gain from training is on Korean.

**What does the Korean score mean?**
75.61 on the Korean Jev Decision Index v0.2 over all 82,452 items, scored with the index's own `score.py`. It is a specialist result — the Korean specialist was trained on the public train/dev splits of the index's sources — and the index has no official leaderboard.

**Which Korean benchmarks were run?**
Fourteen public Korean benchmarks make up the Korean Jev Decision Index v0.2 — five KoBEST tasks, KMMLU (45 subjects), SQuARe, RTP-LX, NOLLI, GSM8K in Korean, MIRACL and NoMIRACL, FunctionChat-Bench and RewardBench in Korean — 82,452 items in all. The table above lists each one with its item count and accuracy.

**What does "zero-shot" mean here?**
No Typed Decisions data was used for training. The benchmark's public `train` split was used to choose between a few candidates (adapter scale, rotation rule) under rules written down beforehand, which is the benchmark's own convention for zero-shot. The test split was read once, after every choice was made; the whole reading history is disclosed above.

**Can it run on one GPU?**
Yes. The base model is loaded in 4-bit; one 24 GB GPU holds it with 15–17 GB in use. The 2,000 Typed Decisions decisions take about 25 minutes on an RTX 3090.

**Are the published numbers verified?**
They are self-scored with the benchmarks' own rules and can be re-scored from the published prediction files. The Typed Decisions score is with the benchmark's maintainers for a re-score; the Korean index has no third-party re-score.

**What is the difference between the default adapter and `korean/`?**
The default adapter is the Korean specialist with its LoRA output at one quarter strength, tuned to keep the base model's English ability. `korean/` is the full specialist, for prompts that contain Hangul. With the repository name as the argument both are loaded and chosen automatically.

**What about the 0.8070 and 0.8155 figures that appear next to YURIS-ZS?**
Both are two-model files that average this model with a partner model. 0.8070 is the version without a tie rule, published as code and probability files in `ensemble/`. 0.8155 is an earlier version that used a tie rule. Neither is submitted for the benchmark's ranked tables, because the pair was chosen with knowledge of an earlier reading of the test split.

---

# YURIS-Decision (한국어)

[English](#overview) · [한국어](#yuris-decision-한국어)

## 소개

YURIS-Decision은 주어진 상황에 대해 구조화된 결정을 내리는 모델입니다. 상황(자유 텍스트 또는 JSON 기록)과 질문을 넣으면 선택지마다 확률을 돌려줍니다. 질문은 세 가지 종류를 받습니다. 여러 선택지 중 하나를 고르는 질문, 예/아니오 질문, 그리고 순서형 척도에서 등급을 고르는 질문입니다. 질문마다 한 번의 순전파로 답하고 글자는 생성하지 않습니다. 덕분에 답은 따로 해석해야 하는 문장이 아니라, 바로 임계값을 적용할 수 있는 확률 분포입니다.

바탕은 31B 공개 결정 모델인 `chinhnc/Quyet-1.0-Large`입니다. 그 위에 6,100만 개 파라미터의 LoRA 어댑터를 얹었고, 한국어용 전문가 어댑터도 함께 제공합니다. 어댑터는 한국어 데이터로만 학습했습니다. 영어에서는 바탕 모델의 성능을 그대로 지키는 역할을 하고, 학습으로 더한 것은 한국어 능력입니다.

현재 수치는 두 가지입니다. **Typed Decisions 시험 분할에서 정확도 0.7955(제로샷)**, **Korean Jev Decision Index v0.2에서 75.61**(한국어 전문가 어댑터)입니다. 두 수치 모두 각 벤치마크의 공식 채점 규칙으로 자가 채점한 값이고, 공개한 예측 파일로 다시 채점할 수 있습니다. 첫 번째 수치는 벤치마크 운영자에게 재채점을 요청한 상태입니다.

## 목차

- [한눈에 보는 사실](#한눈에-보는-사실)
- [결과](#결과)
- [동작 원리](#동작-원리)
- [학습 방법](#학습-방법)
- [학습 데이터와 라이선스](#학습-데이터와-라이선스)
- [여기서 "제로샷"의 뜻](#여기서-제로샷의-뜻)
- [알려진 한계](#알려진-한계)
- [사용 방법](#사용-방법)
- [어디에 쓰면 좋은가](#어디에-쓰면-좋은가)
- [두 모델 앙상블(0.8070)](#두-모델-앙상블08070)
- [평가 파일](#평가-파일)
- [저장소 구성](#저장소-구성)
- [라이선스와 고지](#라이선스와-고지)
- [감사의 글](#감사의-글)
- [개발](#개발)
- [인용](#인용)
- [자주 묻는 질문](#자주-묻는-질문)

## 한눈에 보는 사실

| 항목 | 내용 |
|---|---|
| 모델 | YURIS-Decision — 공개된 31B 결정 모델 위에 얹은 LoRA 어댑터. 온율티가 2026-12-21 에 공개 |
| 바탕 모델 | `chinhnc/Quyet-1.0-Large` (Gemma-4-31B-it 에 저자의 LoRA 를 병합한 모델, Apache-2.0). 4비트(NF4)로 불러옴 |
| 어댑터 | 기본(통합) 어댑터와 한국어 전문가 어댑터. 각각 약 6,100만 개 파라미터(LoRA 랭크 8), 123MB |
| 입력 | 상황(텍스트 또는 JSON)과 세 종류의 질문 — `choice`(2~10개 선택지), `noul`(예/아니오), `score`(2~10단계 등급) |
| 출력 | 선택지마다 하나의 확률. 예/아니오 질문에서는 참일 확률 |
| 언어 | 한국어와 영어. 한글이 든 프롬프트는 한국어 전문가가, 나머지는 기본 어댑터가 읽음 |
| 프롬프트 한도 | 8,000 토큰. 넘는 상황은 줄여서 넣음(목록은 뒤에서부터, 나머지는 앞에서부터 남김) |
| 하드웨어 | 24GB GPU 한 장(4비트 바탕 모델 기준 15~17GB 사용) |
| 속도 | RTX 3090 한 장에서 Typed Decisions 2,000결정을 옵션 회전과 함께 약 25분 |
| 벤치마크 | Typed Decisions 정확도 0.7955(제로샷) · 한국어는 공개 한국어 벤치마크 13단위(Korean Jev Decision Index v0.2)로 75.61(한국어 전문가). 둘 다 자가 채점 |
| 공개한 것 | 어댑터 가중치, 추론 코드, 실행 스크립트, 예측 파일, 점수 파일, 이 문서 |
| 공개하지 않은 것 | 학습 코드, 자체 한국어 결정 세트, 이전 다중 모델 조합(YURIS-ZS)의 레시피 |
| 라이선스 | 어댑터와 코드는 Apache-2.0. 바탕 모델은 자체 라이선스와 고지를 그대로 따름 |

## 결과

![점수판 — Typed Decisions 정확도와 Korean Jev Decision Index 영역별 점수](assets/scoreboard.svg)

두 벤치마크 모두 각자의 공식 규칙으로 시험 전체를 채점했고, 채점에 쓴 예측 파일을 함께 공개합니다. 이 문서의 숫자는 따로 표시하지 않는 한 자가 채점입니다.

### 1. Typed Decisions(영어) — 제로샷

| | |
|---|---|
| 벤치마크 | [Typed Decisions](https://huggingface.co/datasets/LocalLLaMA/typed-decisions) `test` 분할 — 업무 흐름 4종, 각 100케이스 |
| 결정 수 | 2,000(400케이스 × 5질문). 빠진 답 없음 |
| 채점 | 벤치마크 공식 규칙. 확률이 가장 높은 선택지가 정답이면 맞은 것으로 침 |
| 정확도 | **0.7955** (1,591 / 2,000) |
| 95% 신뢰구간 | 0.776 ~ 0.815 (케이스 단위 부트스트랩 1만 회) |
| 상태 | 자가 채점. 2026-12-21 에 운영자 재채점을 요청함([토론 115번](https://huggingface.co/datasets/LocalLLaMA/typed-decisions/discussions/115)) |

| 정확도 ↑ | KL ↓ | Brier ↓ | ECE ↓ |
|---|---|---|---|
| **0.7955** (1,591 / 2,000) | 0.2556 | 0.1044 | 0.0188 |

![Typed Decisions 종류별 정확도](assets/typed-by-type.svg)

| 결정 종류 | 결정 수 | 정확도 | 95% 신뢰구간 | KL | Brier | ECE |
|---|---:|---:|---|---:|---:|---:|
| `choice` — 선택지 고르기 | 600 | 0.7483 | 0.712 ~ 0.784 | 0.2924 | 0.1195 | 0.0362 |
| `noul` — 예/아니오 | 600 | 0.8717 | 0.842 ~ 0.900 | 0.1237 | 0.0627 | 0.0315 |
| `score` — 등급 정하기 | 800 | 0.7738 | 0.745 ~ 0.803 | 0.3268 | 0.1242 | 0.0363 |
| 전체 | 2,000 | 0.7955 | 0.776 ~ 0.815 | 0.2556 | 0.1044 | 0.0188 |

앞 200케이스는 0.7820, 뒤 200케이스는 0.8090입니다.

**이 수치가 뜻하는 것.** 2026-12-21 기준 벤치마크의 제로샷 표에는 54개 모델이 실려 있고, 가장 높은 점수는 0.791입니다. 그 모델이 바로 이 모델의 바탕 모델입니다. YURIS-Decision 은 8문제 더 맞혔지만, 신뢰구간이 0.776 ~ 0.815 라서 이 시험에서는 둘을 구분할 수 없습니다. 솔직히 말하면, 영어 벤치마크에서 어댑터의 몫은 바탕 모델의 영어 성능을 지킨 것이 전부입니다. 학습으로 더한 것은 한국어입니다(다음 절).

**벤치마크가 제시하는 기준점.** 정답은 4B급 교사 모델의 세 번 표본을 평균 낸 것이고, 그 교사가 자기 답과 일치하는 비율은 0.735입니다. 0.735 보다 훨씬 높은 점수는 보통 과제가 아니라 교사의 버릇을 학습했다는 뜻입니다. 참고 행으로 "Prior" 0.470, "Uniform" 0.308 이 있습니다.

**평가 조건**

- 질문 하나가 요청 하나입니다. 프롬프트에 상황·질문·글자를 붙인 선택지를 넣고, 마지막 위치에서 선택지 글자의 로짓으로 답을 읽습니다.
- `choice` 질문은 선택지를 한 칸씩 돌려가며 모두 읽고 평균냅니다. 온도는 바탕 모델이 공개한 종류별 상수입니다(choice 1.3007, 예/아니오 1.4957, 등급 1.3159). 추론 시점에 맞추는 값은 없습니다. 질문별 사전값, 게이트, 동점 규칙을 쓰지 않습니다.
- 실행 스크립트는 상황과 질문만 읽습니다. 라벨은 예측을 다 쓴 뒤 채점에만 씁니다.
- 위 점수는 벤치마크 공식 규칙을 재구현한 채점기로 계산했고, 모든 수치가 일치합니다.

**통계 처리.** 신뢰구간은 케이스 단위 부트스트랩으로 구했습니다. 400개 케이스를 복원 추출해 1만 번 다시 집계하되, 한 케이스의 다섯 결정은 함께 뽑히게 했습니다(시드 20261222).

**재현성.** 예측 파일은 `eval/typed-decisions/predictions.jsonl` 입니다(SHA-256 `c4c380d420b5a5e5ef7525406469b62c30721486f95bc2e8111e3e0924bbbad6`). 다시 실행한 결과가 글자 단위로 같지는 않습니다. 4비트 연산은 프롬프트를 어떻게 묶느냐에 따라 조금씩 달라지기 때문입니다. 시험 앞 60케이스(300결정)를 이 코드로 다시 읽었을 때 공개 파일과 argmax 가 2개 달랐고, 확률 차이는 평균 0.0026, 최대 0.021 이었습니다. 따라서 전체를 다시 돌리면 1,591 문제 근처에 도착합니다.

```bash
python run_typed_decisions.py --parquet test-00000-of-00001.parquet --adapter onyul-ai/YURIS-Decision > preds.jsonl
```

### 2. Korean Jev Decision Index v0.2 — 13개 한국어 벤치마크

이 인덱스는 공개 한국어 벤치마크 14개에서 뽑은 시험 단위 13개로 이루어져 있고 문항은 모두 82,452개입니다. 여기서는 벤치마크를 하나씩 나열한 다음, 그것을 합친 지수를 적습니다.

| | |
|---|---|
| 벤치마크 | [Korean Jev Decision Index v0.2](https://huggingface.co/datasets/bzantium/korean-jev-decision-index) — 다섯 영역, 공개 한국어 시험 단위 13개 |
| 문항 수 | 82,452. 전부 답함 |
| 채점 | 인덱스 공식 `score.py`. 우연을 보정한 기술점수(0~100)를 다섯 영역으로 가중 평균 |
| 지수 | **75.61** |
| 모델 | 한국어 전문가 어댑터(`korean/`) |
| 상태 | 자가 채점. 이 인덱스에는 공식 순위표가 없고, 채점기 스스로 `official_jev_index: false` 라고 알립니다. 제3자 재채점은 아직 없습니다 |

| 지수 | 언어 | 지식·추리 | 검색 | 도구 | 예술 |
|---|---:|---:|---:|---:|---:|
| **75.61** | 80.90 | 66.70 | 59.54 | 95.69 | 80.40 |

영역 가중치는 언어 25.8%, 지식·추리 25.8%, 검색 20.0%, 도구 18.3%, 예술 10.0%입니다.

![Korean Jev Decision Index 단위별 점수](assets/korean-by-unit.svg)

| 영역 | 벤치마크 | 모델이 내리는 결정 | 문항 수 | 단순 정답률 | 기술점수 |
|---|---|---|---:|---:|---:|
| 언어 | KoBEST SentiNeg | 문장의 감성 판단 | 370 | 0.989 | 97.84 |
| 언어 | KoBEST BoolQ | 글을 읽고 답하는 예/아니오 질문 | 1,404 | 0.982 | 96.30 |
| 언어 | KoBEST WiC | 같은 단어가 같은 뜻으로 쓰였는지(예/아니오) | 1,260 | 0.944 | 88.73 |
| 언어 | RTP-LX(한국어) | 독성 수준을 순서형 척도에서 고르기 | 1,096 | 0.589 | 68.55 |
| 언어 | SQuARe | 이 응답은 수용 가능한가(예/아니오) | 12,198 | 0.767 | 53.09 |
| 지식·추리 | KoBEST COPA | 더 그럴듯한 쪽 고르기(2개) | 901 | 0.988 | 97.56 |
| 지식·추리 | KoBEST HellaSwag | 더 그럴듯한 이어지는 문장 고르기(4개) | 498 | 0.964 | 95.18 |
| 지식·추리 | GSM8K(한국어) | 수학 문제의 답 고르기 — 4지선다형과 10지선다형 | 1,598 | 0.850 · 0.775 | 77.47 |
| 지식·추리 | KMMLU | 45개 과목, 선택지 4개 | 34,996 | 0.697 | 60.23 |
| 지식·추리 | NOLLI | 세 종류의 격자 퍼즐 — 케이스의 칸을 전부 맞혀야 정답 | 23,084 | 케이스의 7.6% | 3.07 |
| 검색 | MIRACL(한국어) | 질문의 답이 되는 지문 고르기 | 200 | 0.720 | 68.00 |
| 검색 | NoMIRACL(한국어) | 관련 지문이 있는가(예/아니오) | 738 | 0.764 | 51.09 |
| 도구 | FunctionChat-Bench | 대화 속 도구 사용 결정 — 어떤 행동, 어떤 함수, 어떤 인자 | 1,323 | 1.000 · 0.951 · 0.729 | 95.69 |
| 예술 | multilingual RewardBench(한국어) | 더 나은 응답 고르기 | 2,786 | 0.902 | 80.40 |
| **전체** | **13단위, 벤치마크 14개** | | **82,452** | | **75.61** |

기술점수는 인덱스의 우연 보정 점수입니다(0은 우연, 100은 완벽). 단순 정답률은 각 벤치마크 라벨 기준으로 맞힌 비율입니다. GSM8K 의 두 값은 4지선다형과 10지선다형이고, FunctionChat-Bench 의 세 값은 호출 결정·대화 행동(균형 정확도)·인자입니다. MIRACL 과 NoMIRACL 은 인덱스에서 한 단위로 묶이므로 검색 영역 점수는 둘의 평균입니다.

**이 결과의 성격.** 전문가 결과이지 제로샷 결과가 아닙니다. 한국어 전문가는 이 인덱스가 시험 문항을 가져오는 것과 같은 데이터셋의 공개 학습·검증 분할로 학습했으므로, 과제 형식을 이미 본 상태입니다. 체크포인트는 인덱스 시험 문항이 아닌 별도의 한국어 검증 기록으로 골랐습니다.

**대략적인 규모.** 이 인덱스에는 순위표가 없어서 공식적으로 비교할 대상이 없습니다. 참고로 규모만 짚자면, 한국어 특화 4B 공개 결정 모델은 자기 카드에 72.02 를 받았다고 적었고, 같은 카드에 따르면 최전선 범용 API 모델들은 81~83 점입니다. 다만 이 수치는 전체가 아니라 2,102문항 표본에서 나온 값입니다.

**약한 단위.** NOLLI(3.07), SQuARe 응답 수용성(53.09), MIRACL 검색(59.54), KMMLU(60.23)이 낮게 나온 단위입니다. NOLLI 는 학습 데이터가 다루지 않은 퍼즐형 추론 과제입니다.

**재현성.** 예측 파일은 `eval/korean-jev-decision-index-v0.2.jsonl` 이고 인덱스의 요청 형식 그대로입니다. 인덱스의 `score.py` 로 75.61 이 다시 나옵니다.

```bash
python run_korean_index.py --parquet test.parquet --adapter onyul-ai/YURIS-Decision > preds_ko.jsonl
```

### 3. 우리 모델을 나란히 보기

| 모델 | 트랙 | Typed Decisions 정확도 | KL | Brier | ECE | 한국 인덱스 |
|---|---|---:|---:|---:|---:|---:|
| K-Decision-9B-v2 | fitted — 벤치마크 `train` 분할로 학습 | **0.8305**(운영자 재채점, fitted 표 1위) | 0.399 | 0.0802 | 0.165 | 57.70 (제3자 공개 측정, 주석 참고) |
| YURIS-ZS 앙상블 | 두 모델, 제로샷 파일, 순위 표 대상 아님 | 0.8070 | 0.1195 | 0.0614 | 0.1043 | — |
| **YURIS-Decision** | 제로샷 | 0.7955 | 0.2556 | 0.1044 | 0.0188 | **75.61**(한국어 전문가) |
| 바탕 모델 `chinhnc/Quyet-1.0-Large` | 제로샷(벤치마크 등재 값) | 0.791 | 0.281 | 0.114 | 0.093 | — |

fitted 행과 제로샷 행은 서로 다른 트랙입니다. 벤치마크가 표를 따로 관리하고 있어 둘을 비교할 수 없습니다. K-Decision-9B-v2 의 한국 인덱스 점수는 제3자가 그 모델의 서빙 형식으로 측정한 값이고, 우리가 직접 재지 않은 수치입니다. K-Decision-9B-v2 는 Typed Decisions 와 규정 준거 작업을 위해 만든 모델이고, 한국어 결정에는 YURIS-Decision 의 한국어 전문가를 쓰시면 됩니다.

### 4. 측정하지 않은 것

| | |
|---|---|
| Decision Index 0.3(별도 리더보드가 있는 글로벌 공개 패널) | 측정하지 않음 |
| 그림·이미지 결정 | 지원하지 않음(텍스트만) |
| 기본 어댑터 단독의 한국 인덱스 점수 | 측정하지 않음. 공개한 한국어 점수는 전문가 어댑터의 값 |
| 실제 업무 | 검증하지 않음. 이 모델은 위의 두 공개 벤치마크에서만 평가했습니다 |

## 동작 원리

![YURIS-Decision 이 질문을 읽는 방법](assets/how-it-works.svg)

1. 상황과 질문 하나를 프롬프트에 넣습니다. 선택지에는 A, B, C 순으로 글자를 붙입니다.
2. 모델을 한 번 돌립니다. 마지막 위치에서 모든 글자의 점수를 냅니다.
3. 선택지 글자의 점수를 확률 분포로 바꿉니다.
4. `choice` 질문은 선택지를 한 칸씩 돌린 순서마다 다시 읽고, 원래 순서로 되돌려 평균냅니다.

어느 단계에서도 글자를 생성하지 않습니다. 한글이 든 프롬프트는 한국어 전문가 어댑터가, 나머지는 기본 어댑터가 읽습니다.

| 구성 | 내용 |
|---|---|
| 바탕 | `chinhnc/Quyet-1.0-Large`, 31B, 4비트 NF4 로 불러옴 |
| 기본 어댑터 | 한국어 전문가의 LoRA 출력을 4분의 1로 줄인 것 — 한글이 없는 프롬프트를 읽음 |
| `korean/` 어댑터 | 한국어 전문가 그대로 — 한글이 든 프롬프트를 읽음 |

## 학습 방법

**한국어 전문가.** 언어층의 주의·MLP 투영에 LoRA(랭크 8)를 두고, 공개 한국어 데이터와 자체 한국어 결정 세트로 두 단계 학습했습니다. 결정 수는 총 31,467개입니다. 바탕 모델은 얼렸습니다. 체크포인트(2단계 359스텝)는 별도의 한국어 검증 기록으로 골랐습니다. 전문가는 옵션 회전 없이 읽습니다.

**기본(통합) 어댑터.** 3단계(38,029결정, 한국어만)에서 더 강한 전문가가 나왔습니다. 그 LoRA 출력을 4분의 1로 줄여서, 영어 성능은 바탕 모델 그대로이고 한국어 능력은 어댑터 하나에 담기도록 만들었습니다.

![어댑터 배율 고르기](assets/training.svg)

배율은 벤치마크의 공개 `train` 분할에서 골랐습니다. 비교를 하기 전인 2026-12-16 에 규칙을 먼저 적어 두었습니다. "네 후보를 정해진 순서로 보면서, 바탕 모델보다 0.7점 이하로만 떨어지는 첫 후보를 택한다"가 규칙입니다. 바탕 모델의 `train` 점수는 85.73 이고 후보는 81.17, 83.83, 84.35, 85.35 를 받았으므로 네 번째가 선택됐습니다. 학습에 쓰지 않은 세 집합에서 영어 유지를 확인한 결과는 바탕 모델 대비 +0.54, +0.53, −0.20 점이었습니다. 옵션 회전은 `train` 의 부분집합(1,500결정)에서 정했습니다. 회전 있음 0.8673, 없음 0.8620 이었습니다.

| 단계 | 결정 수 | 시작점 | 주요 출처 |
|---|---:|---|---|
| 1 | 17,607 | 바탕 모델 | KMMLU, SQuARe, KoBEST HellaSwag |
| 2 | 13,860 | 1단계 | RTP-LX, SQuARe, KMMLU, MIRACL, NoMIRACL, KoBEST HellaSwag, 자체 세트 |
| 3 | 38,029 | 2단계 | KMMLU, SQuARe, RTP-LX, NoMIRACL, MIRACL, KoBEST HellaSwag, 자체 세트 |
| 합계 | 69,496 | | |

한국어 전문가가 2단계 체크포인트입니다. 기본 어댑터는 3단계 체크포인트의 LoRA 출력을 4분의 1로 줄인 것입니다. 출처별 샘플 수와 분할, 라이선스는 [`docs/TRAINING_DATA.md`](docs/TRAINING_DATA.md) 에 있습니다.

## 학습 데이터와 라이선스

| 출처 | 사용한 분할 | 라이선스 |
|---|---|---|
| KMMLU | train | CC-BY-ND-4.0 |
| SQuARe(응답 수용성) | train | MIT |
| KoBEST HellaSwag | train | CC-BY-SA-4.0 |
| MIRACL 한국어 | train | Apache-2.0 |
| NoMIRACL 한국어 | dev | Apache-2.0 |
| RTP-LX(27개 언어 프롬프트의 독성 점수를 소프트 타깃으로 사용) | — | ODC-By |
| 자체 한국어 결정 세트 | — | 자체 |

- 학습 샘플은 전부 한국어입니다. 영어 텍스트는 쓰지 않았습니다.
- **학습 파일에 Typed Decisions 케이스는 없습니다.** 2026-12-12 에 1·2단계의 실제 학습 프롬프트를 글자로 되돌려 시험 400케이스의 상황과 대조했습니다. 같은 상황도, 100자 구절이 겹치는 경우도 없었습니다.
- **한국 인덱스와의 겹침 — 찾고도 그대로 둔 것.** KMMLU 학습 문항 5개가 인덱스 시험 문항과 거의 같습니다(4개는 질문이 같고, 1개는 지문이 같고 질문이 다릅니다). 데이터를 만든 뒤에 발견해 제거하지 않았고, 인덱스 점수에 미치는 영향은 0.1점 미만입니다. NoMIRACL(74문항)·KoBEST BoolQ(26문항) 시험 문서와 100자 구절이 겹치는 부분은 같은 위키백과 글에서 질문만 다르게 낸 것입니다. 더 큰 3단계 KMMLU 부분집합은 다시 감사하지 않았습니다.

## 여기서 "제로샷"의 뜻

- **학습에 Typed Decisions 데이터를 쓰지 않았습니다.** 어댑터는 한국어 데이터셋과 자체 한국어 결정 세트로만 학습했습니다.
- **질문별·선택지별로 맞춘 값이 없습니다.** 사전값, 질문별 온도, 게이트, 동점 규칙을 쓰지 않았습니다.
- **`train` 을 쓴 곳.** 어댑터 배율과 회전 규칙을 고를 때뿐입니다. 후보를 `train` 라벨로 채점해 골랐고, 이는 벤치마크가 제로샷으로 인정하는 방식입니다.
- **선택 과정 공개.** 이 구성으로 시험 분할을 읽은 것은 모든 선택이 끝난 뒤 딱 한 번입니다. 같은 바탕 위의 다른 어댑터 둘(미공개 영어 전문가)은 그 전에 각각 한 번씩 시험을 읽었고(2026-12-11 0.7965, 2026-12-14 0.7915), 첫 번째의 회전 없음 값(0.8005)을 회전 규칙을 정하기 전에 봤다는 사실을 등록문에 밝혔습니다.
- **바탕 모델.** 저자가 학습 데이터를 공개하지 않았습니다. `train` 에서 85.73%, `test` 에서 79.1% 로 차이가 커서, 시험 분할을 본 것으로 보입니다. 우리 어댑터는 그 데이터로 학습하지 않았습니다.

## 알려진 한계

- 영어 벤치마크에서는 바탕 모델과 오차 범위 안입니다. 학습으로 얻은 것은 한국어입니다.
- 한국어 결과는 전문가 결과입니다. 한국어 전문가가 인덱스 출처의 공개 학습·검증 분할로 학습했습니다.
- 한국 인덱스에서 약한 단위는 NOLLI, SQuARe, MIRACL, KMMLU 입니다(위 표 참고).
- Typed Decisions 에서는 선택지가 많은 `choice` 질문과 `score` 질문이 가장 약합니다.
- 한국 인덱스에는 공식 순위표도 제3자 재채점도 없습니다.
- 자체 한국어 결정 세트, 학습 코드, 표본 구성 방법은 공개하지 않았습니다.
- 기본 어댑터 단독의 한국 인덱스 점수는 측정하지 않았습니다.
- 텍스트만 다룹니다.

## 사용 방법

**설치**

```bash
pip install torch transformers peft accelerate bitsandbytes pyarrow
```

torch 2.6.0, transformers 5.20.2, peft 0.21.2, accelerate 1.12.0, 24GB GPU 한 장에서 확인했습니다. 바탕 가중치(31B, 4비트)와 어댑터 두 개는 처음 쓸 때 허깅페이스에서 내려받습니다.

**바로 써 보기**

```python
from yuris_decision import YurisDecision

m = YurisDecision("onyul-ai/YURIS-Decision")      # 4비트. korean/ 어댑터는 저장소에서 자동으로 불러옴

english = ("Invoice INV-1042: total 1,200 USD, vendor 'North Supplies', approved by e-mail on 2026-12-03. "
           "The purchase order PO-77 has not been received.")
questions = [
    {"type": "choice", "instructions": "Which action fits the state?",
     "criteria": {"pay": "Pay the invoice now", "hold": "Hold it until the purchase order arrives",
                  "reject": "Reject the invoice"}},
    {"type": "noul", "instructions": "The invoice needs human review."},
    {"type": "score", "instructions": "How urgent is this invoice?", "criteria": ["low", "medium", "high"]},
]
for q, p in zip(questions, m.decide(english, questions)):
    print(q["type"], {k: round(v, 3) for k, v in p.items()})

# 한글이 든 프롬프트는 한국어 전문가 어댑터가 읽습니다.
korean = "세금계산서 INV-1042: 합계 1,200달러, 공급업체 '북부물산', 2026-12-03 에 메일로 승인됨. 발주서 PO-77 은 아직 접수되지 않음."
questions_ko = [{"type": "choice", "instructions": "어떤 조치가 맞은가?",
                 "criteria": {"pay": "지금 지급한다", "hold": "발주서가 도착할 때까지 보류한다"}}]
print(m.decide(korean, questions_ko)[0])
```

`decide` 는 질문마다 딕셔너리 하나를 돌려줍니다. `choice` 와 `score` 는 선택지 라벨과 확률, `noul` 은 `{"true": …, "false": …}` 입니다. 바로 실행할 수 있는 전체 예시는 [`examples/quickstart.py`](examples/quickstart.py) 에 있습니다.

**API**

```python
m = YurisDecision("onyul-ai/YURIS-Decision")                      # 어댑터와 바탕을 허깅페이스에서
m = YurisDecision(adapter="path/to/adapter", korean_adapter="path/to/korean",
                  base_path="path/to/base")                        # 또는 로컬 폴더에서
m.decide(state, questions)                                        # 상황 하나, 질문 하나 이상
m.decide_batch([(state_1, questions_1), (state_2, questions_2)])  # 여러 상황을 묶어서
```

**지원하는 결정 종류**

| 종류 | 질문 | `criteria` | 답 |
|---|---|---|---|
| `choice` | 2~10개 선택지 중 하나 고르기 | `{라벨: 설명}` 객체 또는 라벨 목록 | 라벨마다 확률 |
| `noul` | 이 진술은 참인가? | 생략 가능. `true` 와 `false` 의 설명을 담은 객체 | 참일 확률 |
| `score` | 순서형 척도의 등급(2~10단계) | 낮은 단계부터 쓴 설명 목록 | 등급마다 확률(`"0"`, `"1"`, …) |

질문은 `type`, `instructions`, `criteria` 를 담은 딕셔너리입니다. 프롬프트는 최대 8,000 토큰입니다. 상황이 길면 줄여서 넣고, 질문과 선택지 만으로 한도를 넘으면 자르지 않고 오류를 냅니다.

**실행 스크립트**

```bash
python run_typed_decisions.py --parquet test-00000-of-00001.parquet --adapter onyul-ai/YURIS-Decision > preds.jsonl
python run_korean_index.py  --parquet test.parquet --adapter onyul-ai/YURIS-Decision > preds_ko.jsonl
```

`--parquet` 에는 벤치마크의 시험 파일(`LocalLLaMA/typed-decisions`)이나 인덱스의 시험 파일(`bzantium/korean-jev-decision-index`)을 넣습니다. `--base_path` 로 바탕 가중치를 로컬 폴더에서 불러올 수 있습니다. RTX 3090 한 장에서 Typed Decisions 2,000결정이 옵션 회전과 함께 약 25분, 한국 인덱스는 약 9시간 걸립니다. 실행 스크립트는 상황과 질문만 읽습니다.

## 어디에 쓰면 좋은가

YURIS-Decision 은 생성된 글이 아니라 확률이 답긴 결정이 필요한 자리를 위한 모델입니다.

- **분류와 배정** — 건을 어느 팀, 대기열, 다음 단계로 보낼지 정하는 일.
- **통과 판단** — 지급·보류·기각이나 승인·반려처럼 확률에 임계값을 걸어야 하는 일.
- **등급 매기기** — 긴급도, 심각도, 우선순위를 순서형 척도에서 정하는 일.
- **검토 작업** — 응답이 수용 가능한지, 지문이 관련 있는지, 프롬프트의 독성 수준. 한국어 전문가가 학습한 공개 한국어 데이터셋이 바로 이런 과제입니다.

이 모델은 위의 두 공개 벤치마크에서만 평가했고 실제 업무에서 검증하지는 않았습니다. 확률에 임계값을 걸기 전에 자기 데이터로 보정 상태를 먼저 확인하시기 바랍니다.

## 두 모델 앙상블(0.8070)

이 모델의 확률을 Amos 1 medium 의 확률과 같은 무게로 평균하면 같은 시험 분할에서 **0.8070 (1,614 / 2,000)** 이 나옵니다(KL 0.1195, Brier 0.0614, ECE 0.1043, 95% 신뢰구간 0.787 ~ 0.827, 자가 채점, [토론 114번](https://huggingface.co/datasets/LocalLLaMA/typed-decisions/discussions/114)). 단일 모델과의 차이는 +0.0115 이고 신뢰구간이 −0.0005 ~ +0.0235 라서, 이득이 통계적으로 확인된 것은 아닙니다. 짝을 고를 때 시험 분할을 앞서 읽은 것을 알고 있었고 세 번의 채점 중 최고의 파일이므로 **순위 표에는 제출하지 않습니다.** 프롬프트·판독·조립 코드는 [`ensemble/`](ensemble/README.md) 에 공개했습니다. 공개된 확률 파일 두 개를 융합 스크립트에 넣으면 공개 파일과 바이트 단위로 같아집니다.

## 평가 파일

| 파일 | 내용 | SHA-256 |
|---|---|---|
| `eval/typed-decisions/predictions.jsonl` | 이 모델의 Typed Decisions 예측. 벤치마크 제출 형식 | `c4c380d4…bad6` |
| `eval/korean-jev-decision-index-v0.2.jsonl` | 한국어 전문가의 인덱스 전체(82,452문항) 예측. 인덱스 요청 형식 | `0aca84c5…7a4b` |
| `eval/typed-decisions/partner-amos-1-medium.jsonl` | 두 모델 앙상블이 쓰는 짝 모델의 확률 | `f273edcb…7e6f` |

다시 채점하려면 첫 번째 파일에 벤치마크의 공식 채점기를, 두 번째 파일에 인덱스의 `score.py` 를 실행하면 됩니다. 둘 다 이 문서의 숫자가 다시 나옵니다. 두 모델 앙상블 파일의 SHA-256 은 `ade4b4a5…e2de6` 이고, `ensemble/fuse_predictions.py` 로 다시 만들 수 있습니다.

## 저장소 구성

```
yuris_decision.py          공개 진입점(YurisDecision)
yuris_xl.py                추론 라이브러리(진입점이 다시 내보냄)
run_typed_decisions.py     Typed Decisions 실행 스크립트 → 제출 형식 예측
run_korean_index.py        Korean Jev Decision Index 실행 스크립트 → 인덱스 형식 예측
ensemble/                  두 모델 앙상블 — 짝 판독·융합 스크립트·설명
examples/quickstart.py     한 번의 호출로 세 결정을 내는 예시
docs/TRAINING_DATA.md      학습 출처·분할·라이선스
eval/                      공개한 예측 파일
assets/                    이 문서의 그림과 그림을 그리는 스크립트
LICENSE · NOTICE · CITATION.cff
```

어댑터 가중치는 git 에 넣지 않았습니다. [허깅페이스](https://huggingface.co/onyul-ai/YURIS-Decision)에 있습니다.

## 라이선스와 고지

어댑터와 코드는 Apache-2.0 입니다. YURIS-Decision 은 `chinhnc/Quyet-1.0-Large`(Apache-2.0, Gemma-4-31B-it 에 저자의 LoRA)와 함께 쓰며, 그 모델의 라이선스와 고지는 바뀌지 않은 채 따라갑니다. `ensemble/amos_readout.py` 는 Amos 1 medium(Apache-2.0)이 공개한 서빙 판독을 옮긴 것이고, 그 모델의 가중치는 여기 재배포하지 않습니다. 자세한 내용은 [`NOTICE`](NOTICE) 에 있습니다.

## 감사의 글

본 연구 과정 전반에 걸쳐 귀한 조언과 지원을 보내주신 **한림대학교 소프트웨어융합대학 [고영웅 교수님](https://sw.hallym.ac.kr/sw/3139/subview.do)**께 진심으로 감사드립니다. 본 성과는 (주)온율티와 한림대학교의 산학협력으로 진행되었습니다.

주식회사 온율티(ONYULTEA) · https://onyultea.kr

## 개발

개발은 온율티가 했습니다. YURIS-Decision 은 YURIS 계열의 가중치 모델이고, 같은 계열의 fitted 모델인 K-Decision-9B-v2 는 [onyul-ai/K-Decision-9B-v2](https://huggingface.co/onyul-ai/K-Decision-9B-v2) 에 있습니다. 질문과 정정은 GitHub 이슈로 부탁드립니다.

## 인용

```bibtex
@misc{onyultea2026yurisdecision,
  title        = {YURIS-Decision: a bilingual decision model by ONYULTEA},
  author       = {{ONYULTEA}},
  year         = {2026},
  howpublished = {\url{https://huggingface.co/onyul-ai/YURIS-Decision}}
}
```

## 자주 묻는 질문

**챗봇인가요?**
아닙니다. 글자를 생성하지 않습니다. 상황과 질문을 읽고 선택지마다 확률을 돌려줍니다.

**한국어 우선인가요, 영어 우선인가요?**
둘 다입니다. 한글이 든 프롬프트는 한국어 전문가 어댑터가, 나머지는 기본 어댑터가 읽습니다. 영어 벤치마크에서 기본 어댑터는 바탕 모델의 성능을 지킵니다(0.7955 대 0.791, 오차 범위 안). 학습으로 더한 것은 한국어입니다.

**한국어 점수는 무슨 뜻인가요?**
Korean Jev Decision Index v0.2 의 82,452문항 전체를 인덱스 공식 `score.py` 로 채점한 75.61 입니다. 전문가 결과입니다. 한국어 전문가가 인덱스 출처의 공개 학습·검증 분할로 학습했고, 이 인덱스에는 공식 순위표가 없습니다.

**한국어 벤치마크는 어떤 것들을 돌렸나요?**
Korean Jev Decision Index v0.2 를 이루는 공개 한국어 벤치마크 14개입니다. KoBEST 과제 5종, KMMLU(45개 과목), SQuARe, RTP-LX, NOLLI, GSM8K 한국어판, MIRACL 과 NoMIRACL, FunctionChat-Bench, RewardBench 한국어판이고, 문항은 모두 82,452개입니다. 위 표에 각 벤치마크의 문항 수와 정답률이 적혀 있습니다.

**여기서 "제로샷"은 무슨 뜻인가요?**
학습에 Typed Decisions 데이터를 쓰지 않았다는 뜻입니다. 벤치마크의 공개 `train` 분할은 후보 몇 개(어댑터 배율, 회전 규칙)를 고르는 데에만 썼고, 미리 적어 둔 규칙으로 골랐습니다. 이는 벤치마크 자체가 제로샷으로 인정하는 방식입니다. 시험 분할은 모든 선택이 끝난 뒤 한 번 읽었고, 읽은 이력은 위에 모두 적어 두었습니다.

**GPU 한 장으로 돌아가요?**
네. 바탕 모델을 4비트로 불러와 24GB GPU 한 장에 15~17GB 를 쓰고 들어갑니다. Typed Decisions 2,000결정은 RTX 3090 에서 약 25분 걸립니다.

**공개한 숫자는 검증됐나요?**
두 벤치마크의 공식 규칙으로 자가 채점했고, 공개한 예측 파일로 다시 채점할 수 있습니다. Typed Decisions 점수는 운영자 재채점을 기다리고 있고, 한국 인덱스는 제3자 재채점이 아직 없습니다.

**기본 어댑터와 `korean/` 은 어떻게 다른가요?**
기본 어댑터는 한국어 전문가의 LoRA 출력을 4분의 1로 줄여 바탕 모델의 영어 성능을 지키게 한 것입니다. `korean/` 은 영어 유지를 고려하지 않은 전문가 어댑터 그대로이고, 한글이 든 프롬프트를 읽습니다. 저장소 이름을 인자로 주면 둘을 자동으로 나눠 씁니다.

**YURIS-ZS 옆에 붙는 0.8070 과 0.8155 는 뭔가요?**
둘 다 이 모델과 짝 모델을 평균한 두 모델 파일입니다. 0.8070 은 동점 규칙이 없는 판으로, 코드와 확률 파일을 `ensemble/` 에 공개했습니다. 0.8155 는 동점 규칙을 쓴 이전 판입니다. 짝을 고를 때 시험 분할을 앞서 읽은 것을 알고 있었으므로 둘 다 벤치마크 순위 표에는 제출하지 않습니다.
