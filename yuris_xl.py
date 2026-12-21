"""YURIS-Decision inference: a 31B decision model (Quyet-1.0-Large + LoRA) read with one forward pass per question.

Nothing is generated. The prompt ends right before the answer and the logits of the option letters (A, B, C, ...) at that position
give the decision. "choice" questions are also read with every cyclic rotation of the option list and the views are averaged
(geometric mean). Temperatures are the base model's published constants; nothing is fitted here.

Prompt format, option wording, per-kind temperatures, state truncation and limits follow the public Quyet package (prompt v2):
https://huggingface.co/chinhnc/Quyet-1.0-Large

Requires: torch, transformers, peft, accelerate, bitsandbytes (4-bit), pyarrow (only for the benchmark runners).

    from yuris_decision import YurisDecision
    m = YurisDecision("onyul-ai/YURIS-Decision")
    p = m.decide("The invoice total is 1,200 USD and was approved by mail.",
                 [{"type": "choice", "instructions": "Which action fits?", "criteria": {"pay": "Pay it", "hold": "Hold it"}},
                  {"type": "noul", "instructions": "The invoice needs human review."}])
    # p[0] == {"pay": 0.71, "hold": 0.29}
    # p[1] == {"true": 0.93, "false": 0.07}

Runners: run_typed_decisions.py (Typed Decisions parquet -> predictions) and run_korean_index.py (Korean Jev Decision Index parquet
-> predictions). Both read states and questions only, never labels.

Question types (same as the typed-decisions benchmark):
    {"type": "choice", "instructions": str, "criteria": {label: description} or [label, ...]}
    {"type": "score",  "instructions": str, "criteria": [level description, ...]}        # lowest first
    {"type": "noul",   "instructions": str, "criteria": {"true": ..., "false": ...}}    # true / false

State. A string is used as it is. A structured state (an object) is written as text first, one part per line
("name: value"; a list value becomes a "name:" line followed by "- item" lines). That is the rendering the Korean expert was
trained with and the one used for the Korean Jev Decision Index predictions (run_korean_index.py). The Typed Decisions runner keeps
the benchmark's own form of the state, so its predictions do not depend on this rendering.
"""
from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path

import torch

BASE_MODEL = "chinhnc/Quyet-1.0-Large"          # Apache-2.0: Gemma-4-31B-it + the authors' LoRA
BASE_REVISION = "9a0f051112ba4301f6e4c8b87fc088ce00b11aae"
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
MAX_LETTERS = 10
SYSTEM = ("You are a decision model. Read the state and the question, then choose exactly one option. "
          "Base the decision only on the state and the option descriptions. Reply with the option letter only.")
KIND = {"choice": "Choose the option that fits best.",
        "score": "Choose the level that fits best (levels are ordered from lowest to highest).",
        "noul": "Choose A if the statement is true for this state, B if it is not."}
CLOSING = "Answer with one letter."
TEMPERATURES = {"choice": 1.3007, "score": 1.3159, "noul": 1.4957}       # quyet_config.json of the base model
LIMITS = {"max_state_tokens": 6000, "max_prompt_tokens": 8000, "min_state_tokens": 256}
PROMPT_VERSION = 2
HANGUL = re.compile("[\uac00-\ud7a3\u1100-\u11ff\u3130-\u318f]")


# ---------------------------------------------------------------- readout rule (public Quyet package)
def describe(value):
    """Option description: a string as is, any other JSON value as compact JSON, falsy values as "no description"."""
    if not value:
        return None
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, separators=(", ", ": "), default=str)


def parse_question(q: dict):
    """Question -> (type, instructions, labels, option texts)."""
    t, instr, crit = q.get("type"), q.get("instructions"), q.get("criteria")
    if t not in KIND:
        raise ValueError(f"unknown question type {t!r}")
    if t == "choice":
        if isinstance(crit, dict):
            pairs = [(str(k), describe(v)) for k, v in crit.items()]
        elif isinstance(crit, list):
            pairs = [(str(k), None) for k in crit]
        else:
            raise ValueError("choice criteria must be an object {label: description} or a list of labels")
    elif t == "score":
        if not isinstance(crit, list):
            raise ValueError("score criteria must be a list of level descriptions, lowest first")
        pairs = [(str(i), describe(c)) for i, c in enumerate(crit)]
    else:
        crit = {} if crit is None else crit
        if not isinstance(crit, dict):
            raise ValueError("noul criteria must be an object with optional keys true and false")
        pairs = [("true", describe(crit.get("true"))), ("false", describe(crit.get("false")))]
    if not 2 <= len(pairs) <= MAX_LETTERS:
        raise ValueError(f"{t} needs 2..{MAX_LETTERS} options")
    return t, instr, tuple(k for k, _ in pairs), tuple(v for _, v in pairs)


def option_texts(d) -> list:
    t, _, labels, texts = d
    if t == "noul":
        return [texts[0] or "true", texts[1] or "false"]
    if t == "score":
        return [x if x is not None else str(i) for i, x in enumerate(texts)]
    return [x if x is not None else k for k, x in zip(labels, texts)]


def rotate_decision(d, k: int):
    """Choice only: position j shows option (j + k) mod n."""
    t, instr, labels, texts = d
    k %= len(labels)
    return t, instr, labels[k:] + labels[:k], texts[k:] + texts[:k]


def unrotate(z: list, k: int) -> list:
    """Letter logits read from a rotated prompt -> original option order."""
    n = len(z)
    out = [0.0] * n
    for p in range(n):
        out[(p + k) % n] = z[p]
    return out


def serialize_state(state, compact: bool = True) -> str:
    if isinstance(state, str):
        return state
    if compact:
        return json.dumps(state, ensure_ascii=False, separators=(",", ":"))
    return json.dumps(state, ensure_ascii=False, indent=1)


def truncate_state(tok, state, max_tokens: int, compact: bool = True):
    """(state text, token count before truncation, truncated?). Lists keep the tail, everything else keeps the head."""
    s = serialize_state(state, compact)
    ids = tok(s, add_special_tokens=False)["input_ids"]
    if len(ids) <= max_tokens:
        return s, len(ids), False
    is_list = isinstance(state, list)
    keep = ids[-max_tokens:] if is_list else ids[:max_tokens]
    return ("… " if is_list else "") + tok.decode(keep) + ("" if is_list else " …"), len(ids), True


def build_prompt(tok, state_text: str, d, version: int = PROMPT_VERSION) -> str:
    opts = "\n".join(f"{LETTERS[i]}. {t}" for i, t in enumerate(option_texts(d)))
    user = f"State:\n{state_text}\n\nQuestion: {d[1]}\n{KIND[d[0]]}\n\nOptions:\n{opts}"
    if version == 1:
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": f"{user}\n\n{CLOSING}"}]
    else:
        msgs = [{"role": "user", "content": user}]
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def temperature(qtype: str, k: int) -> float:
    return float(TEMPERATURES.get(qtype, 1.0))


def softmax_t(logits, t: float) -> list:
    z = [x / t for x in logits]
    m = max(z)
    e = [math.exp(x - m) for x in z]
    s = sum(e)
    return [x / s for x in e]


def letter_ids(tok, n: int = MAX_LETTERS) -> list:
    ids = []
    for letter in LETTERS[:n]:
        enc = tok.encode(letter, add_special_tokens=False)
        if len(enc) != 1:
            raise ValueError(f"letter {letter} is not a single token: {enc}")
        ids.append(enc[0])
    return ids


def prompt_ids(tok, state, decisions: list, version: int = PROMPT_VERSION):
    """Token ids per question. The state is shortened until the longest prompt fits max_prompt_tokens.
    Returns (ids per decision, truncated?, state token count, state text)."""
    compact = version == 2
    cap = LIMITS["max_state_tokens"]
    for _ in range(4):
        state_text, n_state, truncated = truncate_state(tok, state, cap, compact)
        ids = [tok(build_prompt(tok, state_text, d, version), add_special_tokens=False)["input_ids"] for d in decisions]
        over = max(len(x) for x in ids) - LIMITS["max_prompt_tokens"]
        if over <= 0:
            return ids, truncated, n_state, state_text
        cap = min(cap, n_state) - over - 16
        if cap < LIMITS["min_state_tokens"]:
            raise ValueError("question and options take all the room (prompt over the limit)")
    raise ValueError(f"prompt is over {LIMITS['max_prompt_tokens']} tokens")


def is_korean(text: str) -> bool:
    return bool(HANGUL.search(text or ""))


def flat_text(s) -> str:
    """One line: line breaks and repeated whitespace collapsed."""
    return " ".join(str(s if s is not None else "").split())


def decode_text(s) -> str:
    """Instruction or option text. A string is flattened (a JSON string is unwrapped first); an object becomes its text parts joined by spaces."""
    if s is None:
        return ""
    try:
        v = json.loads(s) if isinstance(s, str) else s
    except ValueError:
        return flat_text(s)
    if isinstance(v, str):
        return flat_text(v)
    if isinstance(v, dict):
        head = ("question", "instruction", "instructions", "task")
        parts = [flat_text(v[k]) for k in head if isinstance(v.get(k), str)]
        parts += [f"{flat_text(k)}: {flat_text(x)}" for k, x in v.items() if k not in head and isinstance(x, str)]
        return " ".join(p for p in parts if p)
    if isinstance(v, list):
        return " ".join(flat_text(x) for x in v)
    return flat_text(v)


def render_state(st) -> str:
    """Structured state -> text, one part per line ("name: value"; a list value becomes "name:" + "- item" lines). Strings as they are."""
    if isinstance(st, str):
        return st
    if isinstance(st, dict):
        lines = []
        for k, v in st.items():
            if isinstance(v, list):
                lines.append(f"{k}:")
                lines += [json.dumps(x, ensure_ascii=False) if isinstance(x, (dict, list)) else f"- {flat_text(x)}" for x in v]
            else:
                lines.append(f"{k}: {json.dumps(v, ensure_ascii=False) if isinstance(v, dict) else v}")
        return "\n".join(lines)
    return flat_text(st)


def tok_ids(tok, text: str) -> list:
    return tok(text, add_special_tokens=False)["input_ids"]


def _geo_mean(ps: list) -> list:
    """Geometric mean of view probabilities, renormalised (the same rule the benchmark predictions use)."""
    if len(ps) == 1:
        return ps[0]
    k = len(ps[0])
    lg = [sum(math.log(max(p[a], 1e-12)) for p in ps) / len(ps) for a in range(k)]
    m = max(lg)
    e = [math.exp(x - m) for x in lg]
    s = sum(e)
    return [x / s for x in e]


# ---------------------------------------------------------------- model
def _pad_rows(seqs: list):
    width = max(len(s) for s in seqs)
    x = torch.zeros((len(seqs), width), dtype=torch.long)
    for b, s in enumerate(seqs):
        x[b, : len(s)] = torch.tensor(s, dtype=torch.long)
    return x, torch.tensor([len(s) for s in seqs], dtype=torch.long)


def _batches(lengths: list, budget: int) -> list:
    """Index groups (similar lengths together) with rows x max_length <= budget."""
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


def _hub_file(adapter: str, filename: str, subfolder: str = "") -> Path:
    """One file of an adapter repository on the Hub, in the local cache (downloaded there if needed)."""
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(adapter, filename, subfolder=subfolder or None))


def _adapter_dir(adapter: str, subfolder: str = "") -> Path:
    """The adapter's folder on disk: `adapter` itself when it is a local folder, otherwise its Hub snapshot folder (downloaded if needed)."""
    local = Path(adapter) / subfolder
    if (local / "adapter_config.json").is_file():
        return local
    _hub_file(adapter, "adapter_model.safetensors", subfolder)
    return _hub_file(adapter, "adapter_config.json", subfolder).parent


def _has_korean_folder(adapter: str) -> bool:
    """True if `adapter` (a local folder or a Hub repository) holds korean/adapter_config.json. Works offline once the file is in the cache."""
    p = Path(adapter)
    if p.is_dir():
        return (p / "korean" / "adapter_config.json").is_file()
    try:
        _hub_file(adapter, "adapter_config.json", "korean")
        return True
    except Exception:                                   # no korean/ in the repository, or it cannot be reached: the caller goes on without it
        return False


_NAME_IN_KEY = re.compile(r"\.(lora_[A-Za-z]+(?:_\d+)?)\.[^.]+\.weight$")      # ...lora_A.default.weight: an adapter name left inside the key


def adapter_tensors(adapter: str) -> dict:
    """The LoRA tensors of an adapter checkpoint, keyed without an adapter name (base_model.model....lora_A.weight).
    `adapter` is a local folder or a Hub repository (its default branch). Keys that carry an adapter name (...lora_A.default.weight) are normalised."""
    from safetensors.torch import load_file

    path = Path(adapter) / "adapter_model.safetensors"
    if not path.is_file():
        path = _hub_file(adapter, "adapter_model.safetensors")
    return {_NAME_IN_KEY.sub(r".\1.weight", k): v for k, v in load_file(str(path)).items()}


def fill_adapter(model, name: str, tensors: dict) -> None:
    """Copy `tensors` into the adapter called `name`. Stops if a single weight would be left without a value."""
    params = {n: p for n, p in model.named_parameters() if ".lora_" in n and f".{name}." in n}
    want = {n.replace(f".{name}.", "."): n for n in params}
    missing = [k for k in want if k not in tensors]
    extra = [k for k in tensors if k not in want]
    if not want or missing or extra:
        raise RuntimeError(f"adapter '{name}' does not match its checkpoint: {len(missing)} weights without a value, "
                           f"{len(extra)} unused checkpoint entries")
    with torch.no_grad():
        for ck, mk in want.items():
            params[mk].copy_(tensors[ck].to(params[mk].dtype))


def check_adapters(model) -> None:
    """Every loaded adapter must be able to change the model. An adapter whose lora_B weights are all zero was never trained or was not loaded."""
    mass: dict = {}
    for name, p in model.named_parameters():
        if ".lora_B." in name:
            adapter = name.split(".lora_B.")[1].split(".")[0]
            mass[adapter] = mass.get(adapter, 0.0) + float(p.detach().float().abs().sum())
    dead = sorted(a for a, v in mass.items() if v == 0.0)
    if dead or not mass:
        raise RuntimeError(f"adapter(s) {dead or ['<none>']} carry no trained weights, so the model would answer with the base model alone")


def load_experts(model, adapter: str, korean_adapter: str | None = None):
    """Attach the LoRA expert(s) to a loaded base model. Returns (the PEFT model, where the Korean expert came from or None).
    adapter / korean_adapter: HF repo id or local folder of a PEFT LoRA adapter.
    If korean_adapter is not given and `adapter` holds a `korean/` sub-folder (the YURIS-Decision repository layout), that sub-folder is used.
    Without a Korean expert every prompt is read by the only adapter."""
    from peft import PeftModel

    # Everything is loaded from folders on disk. A Hub repository is resolved with hf_hub_download first, because PEFT's own Hub loading
    # mis-handles subfolder= when it runs offline (it looks for korean/korean/…).
    en = _adapter_dir(adapter)                                   # a local folder, or the Hub snapshot folder of the adapter
    ko = _adapter_dir(korean_adapter) if korean_adapter else ((en / "korean") if _has_korean_folder(adapter) else None)
    slots = [(en, "default")]
    if ko is None:
        model = PeftModel.from_pretrained(model, str(en))
    else:
        model = PeftModel.from_pretrained(model, str(en), adapter_name="default", is_trainable=False)
        model.load_adapter(str(ko), adapter_name="ko")
        slots.append((ko, "ko"))
    for path, name in slots:
        # Weights are copied explicitly from the checkpoint files. Loading them through PEFT alone is not enough: adapter files whose keys
        # carry an adapter name (...lora_A.default.weight) would silently overwrite the "default" adapter and leave the new one empty.
        fill_adapter(model, name, adapter_tensors(str(path)))
    check_adapters(model)
    return model, (None if ko is None else (korean_adapter or f"{adapter}/korean"))


def plan_prompts(tok, items: list, rotate: bool) -> tuple:
    """items -> (token id lists, Korean flags, views). views[i][q] = [(rotation, index into the id lists), ...], rotation 0 first."""
    seqs, flags, views = [], [], []
    for state, questions in items:
        ds = [parse_question(q) for q in questions]
        ids, _, _, state_text = prompt_ids(tok, render_state(state), ds)
        kf = is_korean(state_text) or any(is_korean(d[1] or "") for d in ds) or any(is_korean(t or "") for d in ds for t in option_texts(d))
        item_views = []
        for d, x in zip(ds, ids):
            v = [(0, len(seqs))]
            seqs.append(x)
            flags.append(kf)
            if rotate and d[0] == "choice":
                for k in range(1, len(d[2])):
                    v.append((k, len(seqs)))
                    seqs.append(tok_ids(tok, build_prompt(tok, state_text, rotate_decision(d, k))))
                    flags.append(kf)
            item_views.append(v)
        views.append(item_views)
    return seqs, flags, views


class YurisXL:
    """Base model (4-bit nf4 by default) + one LoRA adapter, or two adapters routed by script:
    prompts that contain Hangul use the Korean adapter, everything else the default one."""

    def __init__(self, adapter: str | None = None, korean_adapter: str | None = None, base_path: str | None = None,
                 load_in_4bit: bool = True, embed_on_cpu: bool = True, revision: str | None = BASE_REVISION, log=print,
                 english_temperature: float | None = None):
        """adapter / korean_adapter: HF repo id or local folder of a PEFT LoRA adapter.
        If korean_adapter is not given and `adapter` holds a `korean/` sub-folder (the YURIS-Decision repository layout), that sub-folder is used.
        base_path: load the base weights from this local folder instead of the Hub (same revision).
        english_temperature: readout temperature for prompts without Hangul (the default adapter). None = the base model's published
        per-kind constants, which is what the released predictions use. The Korean adapter always keeps the published constants."""
        from transformers import AutoTokenizer, Gemma4ForConditionalGeneration

        self.temp_en = english_temperature

        src = base_path or BASE_MODEL
        self.tok = AutoTokenizer.from_pretrained(src, **({} if base_path else {"revision": revision}))
        self.pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        self.lid = letter_ids(self.tok)
        kw = {"dtype": torch.bfloat16, "device_map": {"": 0}, "low_cpu_mem_usage": True}
        if load_in_4bit:
            from transformers import BitsAndBytesConfig

            kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                                           bnb_4bit_compute_dtype=torch.bfloat16)
        if not base_path:
            kw["revision"] = revision
        t0 = time.time()
        model = Gemma4ForConditionalGeneration.from_pretrained(src, **kw)
        model.config.use_cache = False
        if adapter:
            model, korean = load_experts(model, adapter, korean_adapter)
            self.has_adapter = True
        else:
            korean, self.has_adapter = None, False
        model.eval()
        self.model = model
        self.core = model.get_base_model() if self.has_adapter else model
        self.text = self.core.model.language_model
        emb = self.text.embed_tokens
        self.padding_idx = emb.padding_idx
        self.scale = emb.embed_scale.detach().to(device="cpu", dtype=torch.bfloat16) if hasattr(emb, "embed_scale") else None
        self.cap = self.core.config.text_config.final_logit_softcapping
        self.W = self.core.lm_head.weight.data[self.lid].detach().clone()       # the 10 letter rows of lm_head
        # The embedding table is 262,144 x 5,376 (2.6 GiB in bf16). Keeping it in pinned CPU memory and uploading only the rows
        # of a batch leaves that much VRAM for whatever else shares the card (it changes nothing numerically).
        if embed_on_cpu:
            self.table = emb.weight.data.to("cpu").pin_memory()
            emb.weight.data = torch.empty((emb.weight.shape[0], 0), dtype=emb.weight.dtype, device=emb.weight.device)
            torch.cuda.empty_cache()
        else:
            self.table = None
        log(f"[yuris-decision] loaded {BASE_MODEL} + adapter={adapter or '-'} korean={korean or '-'} in {time.time() - t0:.0f}s | "
            f"allocated {torch.cuda.memory_allocated() / 2**30:.2f} GiB")

    def _use(self, korean: bool):
        if self.has_adapter and hasattr(self.model, "set_adapter") and "ko" in getattr(self.model, "peft_config", {}):
            self.model.set_adapter("ko" if korean else "default")

    @torch.no_grad()
    def _letters(self, x: torch.Tensor, lens: torch.Tensor) -> torch.Tensor:
        """Letter logits [rows, 10] at the last real token of each row (same computation as the model's forward)."""
        if self.table is None:
            h = self.text.embed_tokens(x.to("cuda"))
        else:
            h = torch.nn.functional.embedding(x, self.table, padding_idx=self.padding_idx)
        if self.scale is not None:
            h = h * self.scale
        h = h.to("cuda", non_blocking=True)
        out = self.text(inputs_embeds=h, attention_mask=(x != self.pad_id).long().to("cuda", non_blocking=True), use_cache=False)
        hs = out.last_hidden_state[torch.arange(h.shape[0], device="cuda"), lens.to("cuda") - 1]
        z = hs @ self.W.t()
        if self.cap is not None:
            z = torch.tanh(z / self.cap) * self.cap
        return z

    def _read(self, seqs: list, korean_flags: list, batch_tokens: int, log=None) -> list:
        out: list = [None] * len(seqs)
        plan = _batches([len(s) for s in seqs], batch_tokens)
        done = 0
        t1 = time.time()
        for n, grp in enumerate(plan, 1):
            for korean in (False, True):                    # a batch holds one language so the adapter is set once
                part = [j for j in grp if korean_flags[j] == korean]
                if not part:
                    continue
                x, lens = _pad_rows([seqs[j] for j in part])
                self._use(korean)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    z = self._letters(x, lens)
                for b, j in enumerate(part):
                    out[j] = z[b].float().tolist()
            done += len(grp)
            if log and (n % 50 == 0 or n == len(plan)):
                log(f"[yuris-decision] batch {n}/{len(plan)} | {done}/{len(seqs)} prompts | {time.time() - t1:.0f}s")
        return out

    def decide_batch(self, items: list, rotate: bool = True, batch_tokens: int = 12288, log=None) -> list:
        """items: [(state, [question, ...]), ...] -> for each item a list with one {label: probability} per question.
        Labels: criteria keys for choice, "0".."n-1" for score, "true"/"false" for noul."""
        seqs, flags, views = plan_prompts(self.tok, items, rotate)
        logits = self._read(seqs, flags, batch_tokens, log)
        out = []
        for (state, questions), item_views in zip(items, views):
            ds = [parse_question(q) for q in questions]
            res = []
            for d, v in zip(ds, item_views):
                k = len(d[2])
                ps = []
                for rk, j in v:
                    z = logits[j][:k]
                    if rk:
                        z = unrotate(z, rk)
                    ps.append(softmax_t(z, self.temp_en if (self.temp_en and not flags[j]) else temperature(d[0], k)))
                probs = _geo_mean(ps)
                labels = ("true", "false") if d[0] == "noul" else d[2]
                res.append({lab: probs[a] for a, lab in enumerate(labels)})
            out.append(res)
        return out

    def decide(self, state, questions: list, rotate: bool = True, batch_tokens: int = 12288) -> list:
        return self.decide_batch([(state, questions)], rotate, batch_tokens)[0]
