"""Average two prediction files in the submission format, with equal weight — the assembly step of the adapter-ensemble file.

    python fuse_predictions.py --a ../eval/typed-decisions/predictions.jsonl --b ../eval/typed-decisions/partner-amos-1-medium.jsonl > ensemble.jsonl

For every decision the fused probability is (p_a + p_b) / 2 and the label is the first maximum. There is no prior, no temperature,
no gate and no tie rule. With a = YURIS-Decision's published file and b = Amos 1 medium's (both in ../eval/typed-decisions/), the
output is byte-identical to the ensemble file published with dataset thread #114 (SHA-256 ade4b4a5…e2de6).

The input files are one JSON object per case:
    {"id": ..., "answers": {"<question id>": {"type": "noul", "noul": <p(true)>}
                                        or {"type": "choice", "choice": <label>, "probabilities": {label: p, ...}}}}
Labels are never read; the two files only have to cover the same cases, questions and options in the same order.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path


def lg(x: float) -> float:
    return math.log(max(float(x), 1e-9))


def softmax(z: list) -> list:
    m = max(z)
    e = [math.exp(x - m) for x in z]
    s = sum(e)
    return [x / s for x in e]


def normalized(probs: list) -> list:
    """Re-normalize a probability list through its logarithm — the step the original run applied to each component's probabilities."""
    return softmax([lg(x) for x in probs])


def read(path: Path) -> list:
    out = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    return out


def fuse(a: dict, b: dict, where: str) -> dict:
    if a["type"] != b["type"]:
        raise SystemExit(f"{where}: the two files answer with different types ({a['type']} / {b['type']})")
    if a["type"] == "noul":
        return {"type": "noul", "noul": (a["noul"] + b["noul"]) / 2}
    if list(a["probabilities"]) != list(b["probabilities"]):
        raise SystemExit(f"{where}: the two files do not have the same options in the same order")
    pm = {}
    for label in a["probabilities"]:
        pm[label] = (a["probabilities"][label] + b["probabilities"][label]) / 2
    return {"type": "choice", "choice": max(pm, key=pm.get), "probabilities": pm}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="prediction file of the first model (YURIS-Decision)")
    ap.add_argument("--b", required=True, help="prediction file of the second model (Amos 1 medium)")
    args = ap.parse_args()
    ra, rb = read(Path(args.a)), read(Path(args.b))
    by_b = {r["id"]: r["answers"] for r in rb}
    ids_a = [r["id"] for r in ra]
    if len(by_b) != len(rb) or set(by_b) != set(ids_a) or len(set(ids_a)) != len(ids_a):
        raise SystemExit("the two files do not cover the same cases")
    n = 0
    for r in ra:
        answers_b = by_b[r["id"]]
        if list(answers_b) != list(r["answers"]):
            raise SystemExit(f"{r['id']}: the two files do not have the same questions in the same order")
        answers = {qid: fuse(ans, answers_b[qid], f"{r['id']} / {qid}") for qid, ans in r["answers"].items()}
        sys.stdout.write(json.dumps({"id": r["id"], "answers": answers}, ensure_ascii=False) + "\n")
        n += len(answers)
    sys.stdout.flush()
    print(f"[fuse] {len(ra)} cases / {n} decisions | equal weights, no other rule", file=sys.stderr)
    print("FUSE_DONE", file=sys.stderr)


if __name__ == "__main__":
    main()
