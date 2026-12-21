# YURIS-Decision — training data

Every row is counted from the sample files that were actually fed to the trainer (one row = one decision = one training sample). The base model was frozen; only the LoRA adapters were trained. **Every training sample of the released adapters is Korean**; no English text was used.

**No Typed Decisions case is in any of these files.** An audit on 2026-12-12 decoded the exact training prompts of the first two stages back to text (30.4 M characters) and compared them with the 400 Typed Decisions test states: no identical state and no shared 100-character passage. The benchmark's states are English; the third stage added Korean public data only.

## Default (unified) adapter — Korean specialist in three stages, then scaled to one quarter

Lineage: stage 1 → stage 2 (initialised from stage 1) → stage 3 (initialised from stage 2). The released default adapter is the stage-3 checkpoint with its LoRA output at one quarter strength (alpha 4 instead of 16); the weights themselves are unchanged.

| Stage | Sample file | Decisions | Sources |
|---|---|---:|---|
| 1 | `train_r6.jsonl` | 17,607 | KMMLU 6,799 · SQuARe 8,820 · KoBEST HellaSwag 1,988 |
| 2 | `train_r7.jsonl` | 13,860 | RTP-LX 3,880 · SQuARe 2,910 · KMMLU 1,632 · MIRACL 1,141 · NoMIRACL 884 · KoBEST HellaSwag 400 · in-house Korean decision sets 3,013 |
| 3 | `train_r8lite.jsonl` | 38,029 | KMMLU 15,954 · SQuARe 11,760 · RTP-LX 4,000 · NoMIRACL 1,620 · MIRACL 1,092 · KoBEST HellaSwag 600 · in-house Korean decision sets 3,003 |
| | **total** | **69,496** | |

## Korean specialist adapter (`korean/`) — stages 1 and 2

31,467 decisions (the stage-1 and stage-2 rows above). Its checkpoint (stage 2, step 359) was chosen on held-out Korean validation records, never on index test items.

## Sources and licences

| Source | Split used | License |
|---|---|---|
| KMMLU | train | CC-BY-ND-4.0 |
| SQuARe (response acceptability) | train | MIT |
| KoBEST HellaSwag | train | CC-BY-SA-4.0 |
| MIRACL, Korean | train | Apache-2.0 |
| NoMIRACL, Korean | dev | Apache-2.0 |
| RTP-LX (prompts in 27 other languages; the annotators' toxicity scores as a soft target) | — | ODC-By |
| In-house Korean decision sets (12 configurations) | — | ours |

The public sources are the train/dev splits of datasets that the Korean Jev Decision Index also draws test requests from. No index test split was used for training or for choosing a checkpoint. The Korean index result in the model card is therefore a specialist result for that index, and the card says so.

## Overlaps that were found and left in place

- Korean Jev Decision Index (82,452 test requests), audit of 2026-12-12 on the stage-1/2 samples: five KMMLU train items are nearly identical to index test items (four with the same question, one with the same passage and a different question). They were found after the data had been built and were not removed; the effect on the index is below 0.1 point. Shared 100-character passages with NoMIRACL (74 items) and KoBEST BoolQ (26) test documents come from the same Wikipedia articles with different questions. The larger stage-3 KMMLU subset was not re-audited.
- Typed Decisions: none (see above).

## Not published

The in-house Korean decision sets, the training code and the sample-construction recipes are not published. The adapters, the inference code, the prompts and the prediction files are.
