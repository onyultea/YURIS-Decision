"""Run YURIS-Decision on the Korean Jev Decision Index (bzantium/korean-jev-decision-index) and write predictions in the index's format.

    python run_korean_index.py --parquet test.parquet --adapter onyul-ai/YURIS-Decision > preds.jsonl
    python score.py --predictions preds.jsonl            (the index's own scorer, run outside the data folder)

--parquet is the index file (configuration "default", split "test"; one of its columns is "sample", a JSON text). Of each sample only
"id", "state" and "question" are used; "target" (the labels) is never read. One JSON object per request is written to stdout, logs go
to stderr:
    {"id": ..., "status": "ok", "candidate_ids": [...], "probabilities": [...]}
candidate_ids are ["false", "true"] for noul questions, the criteria keys for choice questions and "0", "1", ... for score questions.
Readout: one forward pass per request, no option rotation — the setting of the published predictions.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from yuris_decision import YurisDecision, decode_text, flat_text  # noqa: E402


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def renormalised(probs) -> list:
    """Probabilities rounded to six decimals and then divided by their own sum. The index scorer accepts a sum within 1e-6 of 1;
    rounding alone leaves some rows 1-4e-6 outside that. Dividing every probability by the same number changes no answer."""
    r = [round(float(x), 6) for x in probs]
    s = sum(r)
    return [x / s for x in r]


def load_requests(path: Path, only: list, stride: int, limit: int) -> list:
    """The parsed "sample" objects, in file order: first `limit` rows, then those whose source_family contains one of `only`, then every `stride`-th."""
    import pyarrow.parquet as pq

    rows = pq.read_table(path, columns=["sample", "source_family"]).to_pylist()
    out = []
    for r in rows[:limit]:
        s = json.loads(r["sample"])
        if only and not any(o in (r["source_family"] or "") for o in only):
            continue
        out.append(s)
    return out[::stride]


def to_item(s: dict) -> tuple:
    """One index sample -> (state, [question]) in the form the model expects. Text fields are decoded the way the published predictions used."""
    q = s["question"]
    crit = q.get("criteria")
    if q["type"] == "choice":
        crit = {str(k): decode_text(v) for k, v in crit.items()}
    elif q["type"] == "score":
        crit = [flat_text(x) for x in crit]
    else:
        crit = None
    return s["state"], [{"type": q["type"], "instructions": decode_text(q.get("instructions")) or "Decide.", "criteria": crit}]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", required=True, help="index parquet file (configuration default, split test)")
    ap.add_argument("--adapter", default=None, help="HF repo id or folder of the YURIS-Decision LoRA adapter")
    ap.add_argument("--korean_adapter", default=None, help="optional second adapter used for prompts that contain Hangul")
    ap.add_argument("--base_path", default=None, help="load the base weights from a local folder instead of the Hub")
    ap.add_argument("--batch_tokens", type=int, default=12288, help="rows x max length per forward pass")
    ap.add_argument("--limit", type=int, default=10 ** 9, help="first N requests of the file only (before --only and --stride)")
    ap.add_argument("--stride", type=int, default=1, help="keep every Nth of the selected requests (for quick checks)")
    ap.add_argument("--only", default="", help="comma list of substrings; keep requests whose source_family contains one of them")
    args = ap.parse_args()

    only = [x.strip() for x in args.only.split(",") if x.strip()]
    reqs = load_requests(Path(args.parquet), only, args.stride, args.limit)
    items = [to_item(s) for s in reqs]
    empty = sum(1 for _, qs in items for x in (qs[0]["criteria"].values() if isinstance(qs[0]["criteria"], dict) else qs[0]["criteria"] or [])
                if not x)
    log(f"[run] {len(items)} requests | rotate 0{' | empty option texts (shown as the label): ' + str(empty) if empty else ''}")
    model = YurisDecision(adapter=args.adapter, korean_adapter=args.korean_adapter, base_path=args.base_path, log=log)
    t0 = time.time()
    res = model.decide_batch(items, rotate=False, batch_tokens=args.batch_tokens, log=log)
    for s, r in zip(reqs, res):
        if s["question"]["type"] == "noul":
            keys, probs = ["false", "true"], [r[0]["false"], r[0]["true"]]
        else:
            keys, probs = list(r[0].keys()), list(r[0].values())
        sys.stdout.write(json.dumps({"id": s["id"], "status": "ok", "candidate_ids": keys, "probabilities": renormalised(probs)},
                                    ensure_ascii=False) + "\n")
    sys.stdout.flush()
    log(f"[run] wrote {len(reqs)} predictions in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
