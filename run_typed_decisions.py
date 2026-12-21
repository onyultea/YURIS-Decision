"""Run YURIS-Decision on the Typed Decisions benchmark and write predictions in the submission format.

    python run_typed_decisions.py --parquet test-00000-of-00001.parquet --adapter onyul-ai/YURIS-Decision > preds.jsonl

--parquet is the benchmark file (LocalLLaMA/typed-decisions, columns id, state, questions). Labels are never read: this script only
sees the states and the questions. One JSON object per case is written to stdout, logs go to stderr:
    {"id": ..., "answers": {"<question id>": {"type": "noul", "noul": <p(true)>}
                                        or {"type": "choice", "choice": <label>, "probabilities": {label: p, ...}}}}
Score type questions are written as "choice" with labels "0", "1", ... (lowest level first); choice questions whose criteria is a list
are written the same way (labels "0", "1", ...), choice questions whose criteria is an object keep its keys as labels.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from yuris_decision import YurisDecision  # noqa: E402


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def load_cases(path: Path, limit: int, stride: int, start: int) -> list:
    import pyarrow.parquet as pq

    rows = pq.read_table(path, columns=["id", "state", "questions"]).to_pylist()
    out = []
    for r in rows[start: start + limit: stride]:
        qs = r["questions"]
        if isinstance(qs, str):
            qs = json.loads(qs)
        if isinstance(qs, dict):
            questions = [dict(v, id=str(k)) if isinstance(v, dict) else {"id": str(k)} for k, v in qs.items()]
        else:
            questions = [dict(json.loads(x) if isinstance(x, str) else x) for x in qs]
        out.append((r["id"], r["state"], questions))
    return out


def bench_state(state):
    """The benchmark's own form of a structured state: compact JSON, as in the base model's readout rule. Strings are used as they are."""
    return state if isinstance(state, str) else json.dumps(state, ensure_ascii=False, separators=(",", ":"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", required=True, help="benchmark parquet file (test or train split)")
    ap.add_argument("--adapter", default=None, help="HF repo id or folder of the YURIS-Decision LoRA adapter")
    ap.add_argument("--korean_adapter", default=None, help="optional second adapter used for prompts that contain Hangul")
    ap.add_argument("--base_path", default=None, help="load the base weights from a local folder instead of the Hub")
    ap.add_argument("--rotate", type=int, default=1, help="1: average all cyclic rotations of choice options (the published setting)")
    ap.add_argument("--temperature", type=float, default=None,
                    help="readout temperature for prompts without Hangul (None = the base model's published per-kind constants, "
                         "the published setting; 1.0 reads the letter logits untempered)")
    ap.add_argument("--batch_tokens", type=int, default=12288, help="rows x max length per forward pass")
    ap.add_argument("--limit", type=int, default=10 ** 9, help="first N cases only")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--start", type=int, default=0)
    args = ap.parse_args()

    cases = load_cases(Path(args.parquet), args.limit, args.stride, args.start)
    log(f"[run] {len(cases)} cases | {sum(len(q) for _, _, q in cases)} questions | rotate {args.rotate}")
    model = YurisDecision(adapter=args.adapter, korean_adapter=args.korean_adapter, base_path=args.base_path, log=log,
                          english_temperature=args.temperature)
    t0 = time.time()
    results = model.decide_batch([(bench_state(state), qs) for _, state, qs in cases], rotate=bool(args.rotate),
                                 batch_tokens=args.batch_tokens, log=log)
    n = 0
    for (cid, state, qs), res in zip(cases, results):
        answers = {}
        for q, probs in zip(qs, res):
            crit = q.get("criteria")
            if q.get("type") == "noul":
                answers[str(q["id"])] = {"type": "noul", "noul": probs["true"]}
            else:
                labels = list(crit.keys()) if isinstance(crit, dict) else [str(j) for j in range(len(probs))]
                pm = {lab: p for lab, p in zip(labels, probs.values())}
                answers[str(q["id"])] = {"type": "choice", "choice": max(pm, key=pm.get), "probabilities": pm}
            n += 1
        sys.stdout.write(json.dumps({"id": cid, "answers": answers}, ensure_ascii=False) + "\n")
    sys.stdout.flush()
    log(f"[run] wrote {len(cases)} cases / {n} answers in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
