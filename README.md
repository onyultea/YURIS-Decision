# YURIS-Decision

![License](https://img.shields.io/badge/license-Apache--2.0-blue) ![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-onyul--ai%2FYURIS--Decision-yellow) ![Languages](https://img.shields.io/badge/languages-Korean%20%7C%20English-green) ![Typed Decisions](https://img.shields.io/badge/Typed%20Decisions%20(zero--shot)-0.7955-brightgreen) ![Korean Jev Decision Index](https://img.shields.io/badge/Korean%20Jev%20Decision%20Index-75.61-orange)

**A bilingual decision model by [ONYULTEA](https://onyultea.kr)** · *In collaboration with [Hallym University](https://www.hallym.ac.kr)*

Weights and model card: **[onyul-ai/YURIS-Decision on Hugging Face](https://huggingface.co/onyul-ai/YURIS-Decision)**

YURIS-Decision answers structured decisions — pick one option, yes/no with a probability, a level on an ordered scale — in one forward pass per question, with a full probability distribution and no text generation. It is a 61 M-parameter LoRA adapter (with an optional Korean specialist adapter) on the 31B open-weight decision model `chinhnc/Quyet-1.0-Large`.

## Contents

- [Results](#results)
- [How it works](#how-it-works)
- [Training](#training)
- [What "zero-shot" means here](#what-zero-shot-means-here)
- [Known limitations](#known-limitations)
- [Installation](#installation)
- [Quickstart](#quickstart)
- [Reproducing the published numbers](#reproducing-the-published-numbers)
- [Repository layout](#repository-layout)
- [License](#license)
- [Acknowledgements](#acknowledgements)
- [Citation](#citation)
- [한국어](#yuris-decision-한국어)

## Results

### Typed Decisions (English), `test` split — 400 cases, 2,000 decisions, zero-shot

| Accuracy ↑ | KL from gold ↓ | Brier ↓ | ECE ↓ |
|---|---|---|---|
| **0.7955** (1,591 / 2,000) | 0.2556 | 0.1044 | 0.0188 |

| Decision type | Accuracy | KL | Brier | ECE |
|---|---|---|---|---|
| `choice` (600) | 0.7483 | 0.2924 | 0.1195 | 0.0362 |
| `noul` (600) | 0.8717 | 0.1237 | 0.0627 | 0.0315 |
| `score` (800) | 0.7738 | 0.3268 | 0.1242 | 0.0363 |

First / last 200 cases: 0.7820 / 0.8090. Every decision was answered. Self-scored with a re-implementation of the benchmark's reference rule and submitted to the benchmark maintainers for a re-score ([discussion #115](https://huggingface.co/datasets/LocalLLaMA/typed-decisions/discussions/115)).

The base model on its own is listed at 0.791 on the benchmark's zero-shot table; 1,591 is eight decisions more. The standard error at this accuracy is about 17 decisions, so on this English benchmark the adapter's contribution is "English kept", not "English gained". What it adds is Korean.

### Korean Jev Decision Index v0.2 — 82,452 items, Korean specialist adapter

| Index | Language | Knowledge & reasoning | Retrieval | Tools | Arts |
|---|---|---|---|---|---|
| **75.61** | 80.90 | 66.70 | 59.54 | 95.69 | 80.40 |

Scored with the index's own scorer over all 82,452 test requests (self-scored; the index has no official leaderboard). The Korean specialist was trained on the public train/dev splits of the datasets the index draws its test requests from, so this is a specialist result for the index, not a zero-shot one. For orientation: a public Korean-focused 4B decision model reports 72.02 on its card; per that card, frontier-class general API models score 81–83 on a 2,102-item sample.

### Two-model ensemble — 0.8070, not for the ranked tables

Averaging this model's probabilities with those of Amos 1 medium (equal weights, no other rule) gives **0.8070 (1,614 / 2,000)** on the same test split (self-scored; [dataset thread #114](https://huggingface.co/datasets/LocalLLaMA/typed-decisions/discussions/114)). The pair was chosen with knowledge of an earlier reading of the test split and the file is the best of three scored attempts, so it is not submitted for the ranked tables. Its prompts, readout and assembly code are in [`ensemble/`](ensemble/README.md); the fusion script applied to the two published probability files reproduces the published file byte for byte.

## How it works

Nothing is generated. The state and one question go into the prompt; the logits of the option letters (A, B, C, …) at the last prompt position give the decision. For `choice` questions every cyclic re-ordering of the options is also read and the views are averaged (a geometric mean). Temperatures are the base model's published per-type constants (choice 1.3007, noul 1.4957, score 1.3159); nothing is fitted at inference time.

| Component | What it is |
|---|---|
| Base | `chinhnc/Quyet-1.0-Large`, 31B, loaded in 4-bit NF4 |
| Default adapter | the Korean specialist's LoRA output at one quarter strength — reads every prompt without Hangul |
| `korean/` adapter | the Korean specialist at full strength — reads prompts that contain Hangul |

```python
from yuris_decision import YurisDecision

m = YurisDecision("onyul-ai/YURIS-Decision")
p = m.decide("The invoice total is 1,200 USD and was approved by mail.",
             [{"type": "choice", "instructions": "Which action fits?",
               "criteria": {"pay": "Pay it", "hold": "Hold it"}},
              {"type": "noul", "instructions": "The invoice needs human review."},
              {"type": "score", "instructions": "How urgent is this?",
               "criteria": ["low", "medium", "high"]}])
# p[0] -> {"pay": .., "hold": ..}   p[1] -> {"true": .., "false": ..}   p[2] -> {"0": .., "1": .., "2": ..}
```

## Training

**Korean specialist.** A LoRA adapter (rank 8) on the attention and MLP projections of the language layers, trained in two stages on public Korean data plus in-house Korean decision sets — 31,467 decisions (KMMLU, SQuARe, KoBEST HellaSwag, MIRACL, NoMIRACL, RTP-LX). The base model was frozen. The checkpoint was chosen on held-out Korean validation records.

**Unified default adapter.** A third stage (38,029 decisions, Korean only) produced a stronger specialist; its LoRA output was then scaled down so that English behaviour stays that of the base model. The scale was chosen on the benchmark's public `train` split under a rule written down on 2026-12-16, before any comparison: the first of four candidates, in a fixed order, to lose no more than 0.7 points of the base model (base 85.73 → 81.17 / 83.83 / 84.35 / **85.35, chosen**). An English-retention check on three sets never trained on then gave +0.54, +0.53 and −0.20 points. Option rotation was chosen on a `train` subset (1,500 decisions): 0.8673 with rotation against 0.8620 without.

Sources and licences of every data set: [`docs/TRAINING_DATA.md`](docs/TRAINING_DATA.md).

## What "zero-shot" means here

- **No Typed Decisions data in training.** The adapters were trained on Korean datasets and in-house Korean decision sets only (69,496 decisions). The benchmark's states are English; an audit of the exact training prompts against the 400 test states found no identical state and no shared 100-character passage.
- **Nothing was fitted per question or per option.** No priors, no per-question temperatures, no gates, no tie rule.
- **What `train` was used for:** choosing the adapter scale and the rotation rule, by scoring candidates with `train` labels — which the benchmark's convention counts as zero-shot.
- **Selection disclosure.** The released configuration was read on `test` **once**, after every choice was made. Two earlier adapters trained on the same base (English specialists, not part of this release) had each been read once before under rules written beforehand (0.7965 on 2026-12-11, 0.7915 on 2026-12-14); for the first, an unrotated reading (0.8005) had been seen before the rotation rule was chosen, and the registration said so.
- **Base model.** Its training data is not disclosed by its author; it scores much higher on `train` (85.7 %) than on `test`, which suggests it has seen that split. Our adapters were not trained on it.

## Known limitations

- On the English benchmark the adapter is within noise of its base model; the gain is on the Korean side.
- The Korean result is a specialist result, not a zero-shot one.
- A few KMMLU train items are nearly identical to index test items (a property of that public dataset); found in an audit, left in place, effect below 0.1 point.
- `score` questions and long `choice` lists are the weakest types.
- The in-house Korean decision sets, the training code and the sample-construction recipes are not published.

## Installation

```bash
pip install torch transformers peft accelerate bitsandbytes pyarrow
```

Tested with torch 2.6.0, transformers 5.20.2, peft 0.21.2, accelerate 1.12.0 on one 24 GB GPU (about 15–17 GB in use). The base weights are downloaded from the Hub on first use.

## Quickstart

```bash
python examples/quickstart.py
```

## Reproducing the published numbers

The runners read states and questions only — never labels.

```bash
python run_typed_decisions.py --parquet test-00000-of-00001.parquet --adapter onyul-ai/YURIS-Decision > preds.jsonl
python run_korean_index.py  --parquet test.parquet --adapter onyul-ai/YURIS-Decision > preds_ko.jsonl
```

`--parquet` is the benchmark's test file (`LocalLLaMA/typed-decisions`) or the index's test file (`bzantium/korean-jev-decision-index`); `--base_path` loads the base weights from a local folder instead of the Hub. On one RTX 3090 the 2,000 Typed Decisions decisions with option rotation take about 25 minutes, the Korean index about 9 hours. The published prediction files are in [`eval/`](eval).

A re-run is not bit-exact — 4-bit arithmetic depends on how prompts are batched. Checked on the first 60 test cases (300 decisions): a fresh run with this code against the published file changed 2 argmaxes (mean absolute probability difference 0.0026), so a full re-run lands within a few decisions of 1,591.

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
LICENSE · NOTICE · CITATION.cff
```

The adapter weights are not stored in git — they are on [Hugging Face](https://huggingface.co/onyul-ai/YURIS-Decision).

## License

Apache-2.0 for the adapters and the code. YURIS-Decision loads `chinhnc/Quyet-1.0-Large` (Apache-2.0; Gemma-4-31B-it with the authors' LoRA); its license and notice stay with it unchanged. See [`NOTICE`](NOTICE).

## Acknowledgements

We sincerely thank **Prof. Youngwoong Ko** ([School of Software, Hallym University](https://sw.hallym.ac.kr)) for his invaluable guidance and support throughout this research. This work was conducted as an industry–academia collaboration between ONYULTEA and Hallym University.

Built by ONYULTEA · https://onyultea.kr

## Citation

```bibtex
@misc{onyultea2026yurisdecision,
  title        = {YURIS-Decision: a bilingual decision model by ONYULTEA},
  author       = {{ONYULTEA}},
  year         = {2026},
  howpublished = {\url{https://huggingface.co/onyul-ai/YURIS-Decision}}
}
```

---

# YURIS-Decision (한국어)

**[ONYULTEA](https://onyultea.kr)의 이중언어 결정 모델** · *[한림대학교](https://www.hallym.ac.kr) 산학협력*

가중치와 모델 카드: **[허깅페이스 onyul-ai/YURIS-Decision](https://huggingface.co/onyul-ai/YURIS-Decision)**

YURIS-Decision 은 구조화된 결정 — 선택지 하나 고르기, 확률이 붙은 예/아니오, 순서 척도에서 등급 고르기 — 을 질문당 한 번의 순전파로 답한다. 답은 선택지 위의 확률 분포이고 글자는 생성하지 않는다. 31B 공개 가중치 결정 모델 `chinhnc/Quyet-1.0-Large` 위에 얹은 6,100만 개 LoRA 어댑터(한국어 전문가 어댑터 포함)이다.

## 결과

**Typed Decisions(영어) 시험 분할 — 제로샷**

| 정확도 ↑ | KL ↓ | Brier ↓ | ECE ↓ |
|---|---|---|---|
| **0.7955** (1,591 / 2,000) | 0.2556 | 0.1044 | 0.0188 |

종류별 — `choice` 0.7483 · `noul` 0.8717 · `score` 0.7738. 벤치마크 관리자에게 재채점을 요청했다([토론 #115](https://huggingface.co/datasets/LocalLLaMA/typed-decisions/discussions/115)). 바탕 모델 단독은 제로샷 표에 0.791 로 실려 있고 8문제 더 많은 수이나 오차 범위 안이다 — 이 영어 벤치마크에서 어댑터의 몫은 "영어 유지", 더해진 것은 한국어다.

**Korean Jev Decision Index v0.2 — 한국어 전문가 어댑터**

| 지수 | 언어 | 지식·추리 | 검색 | 도구 | 예술 |
|---|---|---|---|---|---|
| **75.61** | 80.90 | 66.70 | 59.54 | 95.69 | 80.40 |

인덱스 공식 채점기로 82,452문항 전체를 자가 채점한 값이다. 이 어댑터는 인덱스 출처의 공개 학습/dev 분할로 학습했으므로 인덱스에 대해서는 제로샷이 아니다. 참고로 한국어 특화 4B 공개 결정 모델은 카드에 72.02 를 밝혔다.

### 두 모델 앙상블 — 0.8070, 순위 표용이 아님

이 모델의 확률을 Amos 1 medium 의 확률과 같은 무게로(다른 규칙 없이) 평균하면 같은 시험 분할에서 **0.8070 (1,614 / 2,000)** 이다(자가 채점, [데이터셋 토론 114번](https://huggingface.co/datasets/LocalLLaMA/typed-decisions/discussions/114)). 짝은 시험 분할을 앞서 읽은 것을 알고 골랐고 세 번의 채점 중 최고이므로 순위 표에는 제출하지 않는다. 프롬프트·판독·조립 코드는 [`ensemble/`](ensemble/README.md) 에 있고, 융합 스크립트에 공개된 확률 파일 두 개를 넣으면 공개 파일과 바이트 단위로 같아진다.

## 동작

생성은 없다. 상태와 질문 하나가 프롬프트로 들어가고 마지막 자리의 선택지 글자 로짓이 결정이 된다. `choice` 는 선택지의 모든 순환 재배치를 읽어 기하 평균낸다. 온도는 바탕 모델의 공개 상수이며 추론에서 맞추는 값은 없다. 한글이 없는 프롬프트는 기본 어댑터(한국어 전문가의 LoRA 출력을 4분의 1로), 한글이 든 프롬프트는 `korean/` 어댑터(전문가 그대로)가 읽는다.

## 학습

한국어 전문가는 언어층 주의·MLP 투영에 LoRA(랭크 8)를 두 단계(31,467결정 — KMMLU·SQuARe·KoBEST HellaSwag·MIRACL·NoMIRACL·RTP-LX·자체 세트)로 학습했다. 3차(38,029결정)의 더 강한 전문가에서 LoRA 출력을 줄여 통합 어댑터를 만들었고, 배율은 비교 전인 2026-12-16 에 적어 둔 규칙으로 벤치마크 공개 `train` 분할에서 골랐다(바탕 85.73 → 81.17 / 83.83 / 84.35 / **85.35 선택**). 회전 규칙도 `train` 부분집합에서 골랐다(0.8673 대 0.8620). 출처·라이선스: [`docs/TRAINING_DATA.md`](docs/TRAINING_DATA.md).

## 여기서 "제로샷"의 뜻

학습 데이터는 한국어만(69,496결정)이고 Typed Decisions 의 행·라벨·워크플로·질문 글은 없다 — 실제 학습 프롬프트를 시험 400케이스 상태와 대조한 감사에서 같은 상태 0건·100자 구절 공유 0건. 질문별 사전값·온도·게이트·동점 규칙은 없다. 이 구성의 시험 읽기는 정확히 한 번(2026-12-16)이다. 같은 바탕 위의 다른 어댑터 둘(미공개 영어 전문가)은 그 전에 각각 한 번씩 시험을 읽었고(0.7965·0.7915) 첫 번째의 회전 없음 값(0.8005)을 회전 규칙을 정하기 전에 봤다는 사실을 등록문에 밝혔다. 바탕 모델의 학습 데이터는 저자가 공개하지 않으며 `train` 에서 85.7% 로 훨씬 높게 나온다.

## 설치와 사용

```bash
pip install torch transformers peft accelerate bitsandbytes pyarrow
python examples/quickstart.py
```

```python
from yuris_decision import YurisDecision

m = YurisDecision("onyul-ai/YURIS-Decision")
p = m.decide("청구서 합계는 1,200달러이고 메일로 승인되었다.",
             [{"type": "choice", "instructions": "어떤 조치가 맞는가?", "criteria": {"pay": "지급한다", "hold": "보류한다"}},
              {"type": "noul", "instructions": "이 청구서는 사람의 검토가 필요하다."}])
```

공개 숫자 재현(상태·질문만 읽고 라벨은 읽지 않는다): `run_typed_decisions.py`, `run_korean_index.py` — RTX 3090 한 장에서 영어 2,000결정이 약 25분, 한국 인덱스가 약 9시간. 재실행은 4비트 묶음 계산 때문에 글자 단위로 같지 않다(앞 60케이스 300결정에서 argmax 2개 차이).

## 라이선스와 고지

어댑터와 코드는 Apache-2.0. `chinhnc/Quyet-1.0-Large` 의 라이선스와 고지는 바뀌지 않은 채 따라간다([`NOTICE`](NOTICE)).

## 감사의 글

본 연구 과정 전반에 걸쳐 귀한 조언과 지원을 보내주신 **한림대학교 소프트웨어융합대학 [고영웅 교수님](https://sw.hallym.ac.kr/sw/3139/subview.do)**께 진심으로 감사드립니다. 본 성과는 (주)온율티와 한림대학교의 산학협력으로 진행되었습니다.

주식회사 온율티(ONYULTEA) · https://onyultea.kr

© 2026 ONYULTEA × Hallym University
