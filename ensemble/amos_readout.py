"""Read Amos 1 medium (mukaddamzaid/amos-1-medium, Apache-2.0) on the Typed Decisions benchmark and write its probabilities.

    python amos_readout.py --parquet test-00000-of-00001.parquet > amos.jsonl

Amos 1 medium is the second component of the adapter-ensemble file published with dataset thread #114: its probabilities are
averaged, with equal weight, with YURIS-Decision's by fuse_predictions.py. States and questions are read; labels never are.
The output has the submission format, one JSON object per case, written to stdout (logs go to stderr):
    {"id": ..., "answers": {"<question id>": {"type": "noul", "noul": <p(true)>}
                                        or {"type": "choice", "choice": <label>, "probabilities": {label: p, ...}}}}

The prompt and the readout follow the model's published serving code (the `amos.serve` package: its request parser and its
decoder's rendering, codec and distribution rule) and the model's chat template. That code is not executed here — this file
re-implements it for batched reading:
  request   The state is used as a string, or rendered as indented JSON when it is structured. A question's text is its
            `instructions` as it is. Yes/no options read "yes: <text>" / "no: <text>" ("yes" / "no" without a text; yes is
            option A), choice options "<key>: <text>", levels are their descriptions.
  prompt    The chat template with a system line, a user turn ("Case:\\n{state}\\n\\nQuestions:\\n" + "q{i}. {question}{hint}"
            + one line per option "{code}) {option}") and an assistant turn "q1: <answer>\\nq2: <answer>". A special-token
            string inside the user text ("<...>") is made plain text by replacing "<" with "‹".
  readout   One causal forward pass per case and rotation: at the position before each <answer> marker, the next-token logits
            restricted to the option codes (A..Z, a..z, then two-letter codes) give a log-softmax over the options of that
            question. No temperature is applied (the published calibration file has none for these question types).
  rotation  --rotations N reads each case N times, with the choice options rotated by 0, 1, ..., N-1 places, and averages the
            probabilities back into the original order (yes/no and level questions are averaged over the same N passes). The
            ensemble file was built with N = 4.
  output    The averaged probabilities are rounded to six decimals and re-normalized (fuse_predictions.normalized), as in the
            original run.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import string
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fuse_predictions import normalized  # noqa: E402

ANSWER = "<answer>"
LETTERS = string.ascii_uppercase + string.ascii_lowercase      # 52 one-letter option codes; more options use two-letter codes
KINDS = ("noul", "choice", "score")                             # question types answered with an option letter
HINTS = {"score": " (levels from lowest to highest)"}
N_CODES = 255                                                   # the model's config: amos_codes
SYSTEM = ("You make decisions about a case. Read the case, then answer every question with the letter of the option "
          "that is most likely right.")
PLAIN_TEMPLATE = ("{% for m in messages %}{{ m['role'] }}:\n{% if m['content'] is string %}{{ m['content'] }}{% else %}"
                  "{% for x in m['content'] %}{{ x['text'] if x['type'] == 'text' else '' }}{% endfor %}{% endif %}"
                  "\n\n{% endfor %}")


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def load_cases(path: Path, limit: int, stride: int, start: int) -> list:
    """The benchmark file's cases in file order: (id, state, questions)."""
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


def show(x):
    """A request value as text: a string is used as it is, anything else as indented JSON."""
    return x if isinstance(x, str) else json.dumps(x, indent=2, ensure_ascii=False)


def make_question(q: dict) -> dict:
    """A benchmark question -> the readout question (type, text, options)."""
    t, c = q["type"], q.get("criteria")
    out = {"type": t, "text": show(q["instructions"])}
    if t == "noul" and c is not None:
        out["criteria"] = {k: show(v) for k, v in c.items() if k in ("true", "false") and v is not None}
    elif t in ("choice", "multi"):
        out["names"] = list(c)
        out["options"] = [k if v is None else f"{k}: {show(v)}" for k, v in c.items()]
    elif t == "score":
        out["options"] = [show(v) for v in c]
    return out


def options_of(q: dict) -> list:
    if q["type"] == "noul":
        c = q.get("criteria") or {}
        return [f"yes: {c['true']}" if c.get("true") else "yes", f"no: {c['false']}" if c.get("false") else "no"]
    return list(q["options"])


def rotate(q: dict, r: int) -> dict:
    """Choice options moved r places (levels keep their order: it carries the meaning)."""
    if q["type"] != "choice" or not r:
        return q
    s = r % len(q["options"])
    return {**q, "options": q["options"][s:] + q["options"][:s]}


def option_codes(tok, n: int) -> list:
    """The first n option codes: the 52 letters, then two-letter codes the tokenizer keeps in one token."""
    two = ("".join(p) for p in itertools.product(string.ascii_uppercase, repeat=2))
    codes = list(LETTERS)[:n] + [c for c in two if len(tok.encode(c, add_special_tokens=False)) == 1][:max(0, n - 52)]
    if len(codes) != n:
        raise SystemExit(f"the tokenizer has only {len(codes)} one-token option codes ({n} needed)")
    return codes


def render(state: str, questions: list, codes: list) -> list:
    """The chat messages, text only: system / user (state, questions, options) / assistant (one <answer> slot per question)."""
    parts = ["Case:\n", f"{state}\n\nQuestions:\n"]
    for i, q in enumerate(questions, start=1):
        parts += ["\n" if i > 1 else "", f"q{i}. {q['text']}" + HINTS.get(q["type"], "")]
        for j, o in enumerate(options_of(q) if q["type"] in KINDS else ()):
            parts += [f"\n{codes[j]}) ", o]
    answers = "\n".join(f"q{i}: {ANSWER}" for i in range(1, len(questions) + 1))
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": "".join(parts)},
            {"role": "assistant", "content": answers}]


class Codec:
    """Tokenization rules: the answer marker, the option codes, and the neutralizing of special-token strings in the user text."""

    def __init__(self, tok):
        self.tok = tok
        if getattr(tok, "chat_template", "") is None:
            tok.chat_template = PLAIN_TEMPLATE
        self.added = ANSWER not in tok.get_added_vocab()
        if self.added:                                          # not in the published tokenizer: added (no model row, never read)
            tok.add_special_tokens({"additional_special_tokens": [ANSWER]})
        self.marker = tok.convert_tokens_to_ids(ANSWER)
        self.codes = option_codes(tok, N_CODES)
        ids = [tok.encode(x, add_special_tokens=False) for x in self.codes]
        if any(len(i) != 1 for i in ids):
            raise SystemExit("an option code is not one token")
        self.letters = [i[0] for i in ids]
        self.pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        self.specials = sorted((t for t in tok.get_added_vocab() if t.startswith("<")), key=len, reverse=True)

    def defuse(self, text):
        if not isinstance(text, str) or "<" not in text:
            return text
        for t in self.specials:
            text = text.replace(t, "‹" + t[1:])
        return text

    def encode(self, state: str, questions: list):
        """-> (token ids, the position before each <answer> marker)."""
        d = self.defuse
        qs = [{**q, "text": d(q["text"]),
               **({"options": [d(o) for o in q["options"]]} if "options" in q else {}),
               **({"criteria": {k: d(v) for k, v in q["criteria"].items()}} if isinstance(q.get("criteria"), dict) else {})}
              for q in questions]
        text = self.tok.apply_chat_template(render(d(state), qs, self.codes), tokenize=False, enable_thinking=False)
        ids = self.tok(text, add_special_tokens=False)["input_ids"]
        at = [i - 1 for i, t in enumerate(ids) if t == self.marker]
        if len(at) != len(questions) or any(p < 0 for p in at):
            raise SystemExit(f"the number of answer markers differs from the number of questions ({len(at)} / {len(questions)})")
        return ids, at


def prepare(codec, cases: list, rotations: int) -> list:
    """-> per case: (id, questions, readout questions, [(ids, positions) for each rotation])."""
    units = []
    for cid, state, qs in cases:
        inner = [make_question(q) for q in qs]
        for q, z in zip(qs, inner):
            if z["type"] not in KINDS:
                raise SystemExit(f"question {q.get('id')!r} of case {cid!r} is not answered with an option letter ({z['type']!r})")
        rows = [codec.encode(show(state), [rotate(z, r) for z in inner]) for r in range(rotations)]
        units.append((cid, qs, inner, rows))
    return units


def batches(lengths: list, budget: int) -> list:
    """Rows stacked by length: (rows x longest) stays within the budget."""
    order = sorted(range(len(lengths)), key=lambda k: lengths[k])
    out, cur, width = [], [], 0
    for k in order:
        if cur and (len(cur) + 1) * max(width, lengths[k]) > budget:
            out.append(cur)
            cur, width = [], 0
        cur.append(k)
        width = max(width, lengths[k])
    if cur:
        out.append(cur)
    return out


def text_decoder(m):
    """The text decoder (the module holding the token embeddings and the layers); the vision tower is not used."""
    cands = []
    try:
        cands.append(m.get_decoder())
    except Exception:
        pass
    mm = getattr(m, "model", None)
    for name in ("language_model", "text_model", "text_decoder"):
        cands.append(getattr(mm, name, None))
    cands.append(mm)
    for c in cands:
        if c is not None and hasattr(c, "layers") and hasattr(c, "embed_tokens"):
            return c
    raise SystemExit("text decoder module not found")


def finish_logits(cfg, logits):
    """A model's last step before the logits (Granite's scaling, Gemma's softcap) — none for this model."""
    if scaling := getattr(cfg, "logits_scaling", None):
        logits = logits / scaling
    if cap := getattr(cfg, "final_logit_softcapping", None):
        logits = cap * torch.tanh(logits / cap)
    return logits


def load_model(name, device: str, n_vocab: int):
    """The model in bf16, as the published one is served. n_vocab = len(tokenizer) after the codec was built."""
    from transformers import AutoModelForImageTextToText

    torch.backends.cuda.enable_cudnn_sdp(False)        # as the published server does (bf16 cuDNN attention fails to load on pip CUDA wheels)
    m = AutoModelForImageTextToText.from_pretrained(name, dtype=torch.bfloat16)
    if m.get_input_embeddings().weight.shape[0] < n_vocab:
        m.resize_token_embeddings(n_vocab, mean_resizing=True)
    visual = getattr(getattr(m, "model", None), "visual", None)
    if visual is not None:                                # only text is read: the vision tower is not moved to the device
        m.model.visual = None
    m = m.to(device)
    m = m.eval()
    return m, text_decoder(m)


def forward(m, dec, codec, rows, device: str, head):
    """rows: [(ids, positions, readout questions)] -> per row, per question, a log-softmax over that question's options.
    Right padding (a causal model: positions before the padding are not affected)."""
    with torch.no_grad():
        width = max(len(r[0]) for r in rows)
        x = torch.full((len(rows), width), codec.pad, dtype=torch.long, device=device)
        for b, r in enumerate(rows):
            x[b, : len(r[0])] = torch.tensor(r[0], dtype=torch.long, device=device)
        h = dec(input_ids=x).last_hidden_state
        picks = [(b, p, q) for b, r in enumerate(rows) for p, q in zip(r[1], r[2])]
        ri = torch.tensor([b for b, _, _ in picks], device=device)
        ci = torch.tensor([p for _, p, _ in picks], device=device)
        cfg = getattr(m.config, "text_config", None) or m.config
        logits = finish_logits(cfg, h[ri, ci].float() @ head.float().T)
        out, t = [], 0                                  # per row a list in question order; picks runs row by row
        for r in rows:
            out.append([logits[t + k, : len(options_of(q))].log_softmax(-1).tolist() for k, q in enumerate(r[2])])
            t += len(r[2])
        return out


def answers_for(questions: list, probs: list) -> dict:
    """Questions and their probability lists (option order) -> the submission-format answers."""
    answers = {}
    for q, p in zip(questions, probs):
        crit = q.get("criteria")
        if q.get("type") == "noul":
            answers[str(q["id"])] = {"type": "noul", "noul": p[0]}
        else:
            labels = list(crit.keys()) if isinstance(crit, dict) else [str(j) for j in range(len(p))]
            pm = {lab: x for lab, x in zip(labels, p)}
            answers[str(q["id"])] = {"type": "choice", "choice": max(pm, key=pm.get), "probabilities": pm}
    return answers


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", required=True, help="benchmark parquet file (LocalLLaMA/typed-decisions)")
    ap.add_argument("--model", default="mukaddamzaid/amos-1-medium", help="HF repo id or a local folder of Amos 1 medium")
    ap.add_argument("--rotations", type=int, default=4, help="number of readings per case with the choice options rotated (4 = the published file)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch_tokens", type=int, default=12288, help="rows x max length per forward pass")
    ap.add_argument("--limit", type=int, default=10 ** 9, help="first N cases only")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--start", type=int, default=0)
    args = ap.parse_args()
    if args.rotations < 1 or args.batch_tokens < 256 or args.start < 0 or args.stride < 1:
        raise SystemExit("--rotations must be at least 1, --batch_tokens at least 256, --start at least 0, --stride at least 1")

    t0 = time.time()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    codec = Codec(tok)
    cases = load_cases(Path(args.parquet), args.limit, args.stride, args.start)
    units = prepare(codec, cases, args.rotations)
    lens = [len(ids) for u in units for ids, _ in u[3]]
    log(f"[amos] {len(units)} cases / {sum(len(u[1]) for u in units)} questions | rotations {args.rotations} | answer marker id {codec.marker}"
        f"{' (added to the tokenizer)' if codec.added else ''} | {len(codec.letters)} one-token option codes | padding id {codec.pad} | "
        f"prompt tokens: mean {sum(lens) / max(len(lens), 1):.0f}, max {max(lens) if lens else 0} | {len(batches(lens, args.batch_tokens))} batches "
        f"at {args.batch_tokens} tokens | prepared in {time.time() - t0:.1f}s")
    n_rows = len(lens)

    m, dec = load_model(args.model, args.device, len(tok))
    head = m.get_output_embeddings().weight[codec.letters]           # the output head's rows for the option codes
    mem = f" | {torch.cuda.memory_allocated() / 2 ** 30:.2f} GiB on the device" if args.device == "cuda" else ""
    log(f"[amos] model loaded in {time.time() - t0:.0f}s | decoder {type(dec).__name__}, {len(dec.layers)} layers{mem}")

    flat = [(u_i, r, ids, at) for u_i, u in enumerate(units) for r, (ids, at) in enumerate(u[3])]
    plan = batches([len(f[2]) for f in flat], args.batch_tokens)
    out, done_tok = {}, 0
    t1 = time.time()
    for n, grp in enumerate(plan, 1):
        rows = [(flat[k][2], flat[k][3], units[flat[k][0]][2]) for k in grp]
        for k, one in zip(grp, forward(m, dec, codec, rows, args.device, head)):
            out[(flat[k][0], flat[k][1])] = one
        done_tok += sum(len(r[0]) for r in rows)
        if n % 20 == 0 or n == len(plan):
            el = time.time() - t1
            log(f"[batch {n}/{len(plan)}] {sum(len(g) for g in plan[:n])}/{n_rows} rows | {done_tok / 1000:.0f}k tokens | "
                f"{done_tok / max(el, 1e-9):.0f} tokens/s | {el:.0f}s")

    n_dec = 0
    for u_i, (cid, qs, inner, _rows) in enumerate(units):
        probs = []
        for j, z in enumerate(inner):
            k = len(options_of(z))
            p = [0.0] * k
            for r in range(args.rotations):              # in rotation r the original option a sits at place (a - s) % k
                s = r % k if z["type"] == "choice" else 0
                for a in range(k):
                    p[a] += math.exp(out[(u_i, r)][j][(a - s) % k]) / args.rotations
            probs.append(normalized([round(x, 6) for x in p]))
        sys.stdout.write(json.dumps({"id": cid, "answers": answers_for(qs, probs)}, ensure_ascii=False) + "\n")
        n_dec += len(qs)
    sys.stdout.flush()
    log(f"[amos] wrote {len(units)} cases / {n_dec} answers | {done_tok / 1000:.0f}k tokens | {time.time() - t1:.0f}s")
    log("AMOS_READOUT_DONE")


if __name__ == "__main__":
    main()
