# The two-model ensemble (0.8070) — how the file is built

**What it is.** The prediction file published with [dataset thread #114](https://huggingface.co/datasets/LocalLLaMA/typed-decisions/discussions/114) — accuracy **0.8070 (1,614 / 2,000)**, KL 0.1195, Brier 0.0614, ECE 0.1043 on the Typed Decisions `test` split, self-scored — is the equal-weight average of two models' probability distributions:

| | Model | How it is read | Its probabilities |
|---|---|---|---|
| A | YURIS-Decision (this repository) | `run_typed_decisions.py` — option rotation, the base model's temperatures | `eval/typed-decisions/predictions.jsonl` |
| B | Amos 1 medium (`mukaddamzaid/amos-1-medium`, Apache-2.0) | `amos_readout.py` — the model's published serving prompt and readout, four option rotations | `eval/typed-decisions/partner-amos-1-medium.jsonl` |

For every decision the fused probability is `(p_A + p_B) / 2` and the label is the first maximum. There is no prior, no temperature, no gate and no tie rule.

## Rebuild the file

```bash
python fuse_predictions.py --a ../eval/typed-decisions/predictions.jsonl --b ../eval/typed-decisions/partner-amos-1-medium.jsonl > ensemble.jsonl
sha256sum ensemble.jsonl
# ade4b4a50c93b2a84d5c4f7119ad8bf1c8787e6a7a7152e2ddbfea63679e2de6 — the published file, byte for byte
```

To read B again from the model's weights (about 20 GB of GPU memory in bf16; states and questions only, labels are never read):

```bash
python amos_readout.py --parquet test-00000-of-00001.parquet > amos.jsonl
```

`amos_readout.py` re-implements the published serving code of Amos 1 medium (the `amos.serve` package: its request parser and its decoder's rendering, codec and distribution rule) for batched reading; that code is not executed here. The prompt and the readout are described in the file's docstring. The averaged probabilities are rounded to six decimals and re-normalized between the two steps, as in the original run.

## Checks

- **Fusion.** `fuse_predictions.py` applied to the two published probability files reproduces the published file byte for byte — all 400 cases, 2,000 decisions, the SHA-256 above.
- **Partner readout.** `amos_readout.py` was run again on the first 60 test cases (300 decisions) with the model's weights and compared with the readings the published file was built from: all 300 probabilities are identical to six decimals (mean and maximum absolute difference 0.00000, no argmax different), and fusing these fresh readings with the published first-model probabilities reproduces the published file on those 60 cases exactly.

## What this file is not

- It is not one set of weights. It is a two-model recipe, published as code and as probability files; the weights of Amos 1 medium are not redistributed here.
- The pair was not chosen independently of `test`: it was picked with knowledge of a reading of the test split on 2026-12-08, and the file is the best of three scored attempts (0.8070, 0.8025, 0.7960). It is therefore **not submitted for the benchmark's ranked tables**. The single model of this repository is the zero-shot-table submission (thread #115).

---

# 두 모델 앙상블(0.8070) — 파일을 만드는 법

**무엇인가.** [데이터셋 토론 114번](https://huggingface.co/datasets/LocalLLaMA/typed-decisions/discussions/114)로 공개한 예측 파일 — Typed Decisions `test` 분할에서 정확도 **0.8070 (1,614 / 2,000)**, KL 0.1195, Brier 0.0614, ECE 0.1043, 자가 채점 — 은 두 모델의 확률 분포를 같은 무게로 평균한 것이다.

| | 모델 | 읽는 법 | 확률 파일 |
|---|---|---|---|
| A | YURIS-Decision(이 저장소) | `run_typed_decisions.py` — 옵션 회전, 바탕 모델의 온도 | `eval/typed-decisions/predictions.jsonl` |
| B | Amos 1 medium(`mukaddamzaid/amos-1-medium`, Apache-2.0) | `amos_readout.py` — 모델이 공개한 서빙 프롬프트와 판독, 옵션 4회전 | `eval/typed-decisions/partner-amos-1-medium.jsonl` |

모든 결정에서 융합 확률은 `(p_A + p_B) / 2` 이고 라벨은 첫 최댓값이다. 사전값·온도·게이트·동점 규칙은 없다.

## 파일 다시 만들기

```bash
python fuse_predictions.py --a ../eval/typed-decisions/predictions.jsonl --b ../eval/typed-decisions/partner-amos-1-medium.jsonl > ensemble.jsonl
sha256sum ensemble.jsonl
# ade4b4a50c93b2a84d5c4f7119ad8bf1c8787e6a7a7152e2ddbfea63679e2de6 — 공개 파일과 바이트 단위로 같다
```

B 를 가중치에서 다시 읽으려면(bf16 으로 GPU 메모리 약 20GB; 상태와 질문만 읽고 라벨은 읽지 않는다):

```bash
python amos_readout.py --parquet test-00000-of-00001.parquet > amos.jsonl
```

`amos_readout.py` 는 Amos 1 medium 이 공개한 서빙 코드(`amos.serve` 패키지의 요청 분석기와 디코더의 렌더링·코덱·분포 규칙)를 묶어 읽기 위해 옮긴 것이고, 그 코드를 실행하지는 않는다. 프롬프트와 판독은 파일 머리말에 적혀 있다. 평균한 확률은 원래 실행과 같이 두 단계 사이에서 소수 여섯 자리로 반올림해 다시 정규화한다.

## 검증

- **융합.** 공개된 확률 파일 두 개에 `fuse_predictions.py` 를 돌리면 공개 파일과 바이트 단위로 같다 — 400케이스·2,000결정 전체, 위의 SHA-256.
- **짝 판독.** `amos_readout.py` 로 시험 앞 60케이스(300결정)를 가중치에서 다시 읽어 공개 파일을 만든 판독값과 비교했다: 300결정의 확률이 모두 소수 여섯 자리까지 같다(평균·최대 절댓값 차 0.00000, argmax 차이 0), 이 판독값을 공개된 A 확률과 합치면 그 60케이스에서 공개 파일과 정확히 같다.

## 이 파일이 아닌 것

- 가중치 하나가 아니다. 두 모델 레시피이며 코드와 확률 파일로 공개했다. Amos 1 medium 의 가중치는 여기 재배포하지 않는다.
- 짝은 `test` 와 독립으로 고르지 않았다: 2026-12-08 에 시험 분할을 읽은 것을 알고 골랐고, 세 번의 채점 중 최고이다(0.8070, 0.8025, 0.7960). 따라서 **벤치마크 순위 표에는 제출하지 않는다.** 이 저장소의 단일 모델이 제로샷 표 제출이다(토론 115번).
