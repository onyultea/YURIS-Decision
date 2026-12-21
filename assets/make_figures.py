"""Figures for the YURIS-Decision README. Standard library only; writes the SVG files next to this script.

    python make_figures.py

Every number below is copied from the source named beside it; nothing is estimated here.
Sources: eval/typed-decisions/predictions.jsonl scored with the benchmark's reference rule (the maintainers' score_one),
the case-level bootstrap of the same file (10,000 resamples, seed 20261222), the official Korean index scorer's report for the
Korean adapter, the benchmark's dataset card (reference rows, base model listing) and the maintainers' re-score of K-Decision-9B-v2.
"""
from __future__ import annotations

from pathlib import Path

OUT = Path(__file__).resolve().parent

INK, MUTED, PAPER, CARD, LINE = "#0F1B2D", "#5A6B84", "#F5F7FB", "#FFFFFF", "#DCE3EE"
TEAL, AMBER, SLATE, SKY, VIOLET, ROSE = "#12A594", "#E39A1B", "#8A99AE", "#3B82C4", "#7C5CBF", "#D65A7A"
FONT = "'Pretendard','Segoe UI','Apple SD Gothic Neo','Malgun Gothic','Noto Sans KR',Helvetica,Arial,sans-serif"

# ---- Typed Decisions (test split, 400 cases, 2,000 decisions)
SINGLE = {"acc": 0.7955, "n": 1591, "ci": (0.7760, 0.8150), "kl": 0.2556, "brier": 0.1044, "ece": 0.0188}
ENSEMBLE = {"acc": 0.8070, "n": 1614, "ci": (0.7870, 0.8270)}
KINDS = [  # label, short, decisions, accuracy, CI, KL, Brier, ECE
    ("Choice", "choice", 600, 0.7483, (0.7121, 0.7836), 0.2924, 0.1195, 0.0362),
    ("Yes / No", "noul", 600, 0.8717, (0.8416, 0.9003), 0.1237, 0.0627, 0.0315),
    ("Level (score)", "score", 800, 0.7738, (0.7450, 0.8025), 0.3268, 0.1242, 0.0363),
]
BASE_LISTED = 0.791            # the benchmark's zero-shot table, entry "Quyet-1.0-Large" (1,583 / 2,000)
V2_FITTED = 0.8305              # the maintainers' re-score of K-Decision-9B-v2 (fitted track)
TEACHER = 0.735                 # dataset card: the gold teacher's self-agreement
PRIOR = 0.470                   # dataset card: reference row "Prior"

# ---- Korean Jev Decision Index v0.2 (official score.py, 82,452 items, Korean specialist adapter)
KO_INDEX, KO_ITEMS = 75.61, 82452
KO_AREAS = [("Tools", 95.69, VIOLET), ("Language", 80.90, SKY), ("Arts", 80.40, ROSE),
            ("Knowledge & reasoning", 66.70, AMBER), ("Retrieval", 59.54, TEAL)]
KO_UNITS = [  # area, unit, skill, items
    ("Language", "KoBEST SentiNeg", 97.84, "370"), ("Language", "KoBEST BoolQ", 96.30, "1,404"),
    ("Language", "KoBEST WiC", 88.73, "1,260"), ("Language", "RTP-LX toxicity", 68.55, "1,096"),
    ("Language", "SQuARe response acceptability", 53.09, "12,198"),
    ("Knowledge & reasoning", "KoBEST COPA", 97.56, "901"), ("Knowledge & reasoning", "KoBEST HellaSwag", 95.18, "498"),
    ("Knowledge & reasoning", "GSM8K (Korean)", 77.47, "1,598"), ("Knowledge & reasoning", "KMMLU (45 subjects)", 60.23, "34,996"),
    ("Knowledge & reasoning", "NOLLI", 3.07, "23,084"),
    ("Retrieval", "MIRACL + NoMIRACL", 59.54, "938"),
    ("Tools", "FunctionChat-Bench", 95.69, "1,323"),
    ("Arts", "multilingual RewardBench (Korean)", 80.40, "2,786"),
]
AREA_COLOR = {"Language": SKY, "Knowledge & reasoning": AMBER, "Retrieval": TEAL, "Tools": VIOLET, "Arts": ROSE}

# ---- training: adapter scale candidates on the benchmark's public train split (1,200 cases, 6,000 decisions)
SCALE = [(1, 81.17), (2, 83.83), (3, 84.35), (4, 85.35)]
SCALE_BASE = 85.73


def esc(s) -> str:
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def text(x, y, s, size=14, fill=INK, weight=400, anchor="start", op=1.0, ls=0) -> str:
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-family="{FONT}" font-size="{size}" font-weight="{weight}" fill="{fill}" '
            f'text-anchor="{anchor}" opacity="{op}" letter-spacing="{ls}">{esc(s)}</text>')


def rect(x, y, w, h, fill=CARD, r=10, stroke="none", sw=1, op=1.0) -> str:
    return (f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(w, 0):.1f}" height="{h:.1f}" rx="{r}" fill="{fill}" '
            f'stroke="{stroke}" stroke-width="{sw}" opacity="{op}"/>')


def line(x1, y1, x2, y2, stroke=LINE, sw=1, dash="") -> str:
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" stroke-width="{sw}"{d}/>'


def document(w, h, body, defs="") -> str:
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img">'
            f'<defs>{defs}</defs>{"".join(body)}</svg>')


DEFS = ('<linearGradient id="band" x1="0" y1="0" x2="1" y2="0"><stop offset="0" stop-color="#0B2242"/>'
        '<stop offset="1" stop-color="#175A78"/></linearGradient>'
        '<pattern id="dots" width="26" height="26" patternUnits="userSpaceOnUse"><circle cx="2" cy="2" r="1.4" fill="#FFFFFF" opacity="0.07"/></pattern>')


def band(w, h, title, sub) -> list:
    return [f'<rect width="{w}" height="{h}" fill="url(#band)"/>', f'<rect width="{w}" height="{h}" fill="url(#dots)"/>',
            text(40, h / 2 - 4, title, 25, "#FFFFFF", 700), text(40, h / 2 + 22, sub, 13.5, "#B9D2E6")]


def panel(x, y, w, h, title, sub=None) -> list:
    out = [rect(x, y, w, h, CARD, r=16, stroke=LINE), text(x + 24, y + 36, title, 17, INK, 700)]
    if sub:
        out.append(text(x + 24, y + 58, sub, 12.5, MUTED))
    return out


def cover() -> str:
    W, H = 1200, 430
    b = [f'<rect width="{W}" height="{H}" fill="url(#band)"/>', f'<rect width="{W}" height="{H}" fill="url(#dots)"/>']
    b.append(rect(56, 44, 236, 30, "#FFFFFF", r=15, op=0.10))
    b.append(text(174, 64, "ONYULTEA  ·  DECISION MODEL", 12.5, "#BFE7E0", 600, "middle", ls=1.6))
    b.append(text(56, 146, "YURIS-Decision", 58, "#FFFFFF", 700))
    b.append(text(56, 186, "A bilingual decision model — Korean and English", 21, "#CFE3F2"))
    b.append(text(56, 216, "한국어와 영어로 구조화된 결정을 내리는 모델", 17.5, "#9FC3DC"))
    stats = [("0.7955", "Typed Decisions · zero-shot · test", 222), ("75.61", "Korean Jev Decision Index", 210),
             ("61M", "LoRA parameters on a 31B base", 238)]
    x = 56
    for big, small, w in stats:
        b.append(rect(x, 262, w, 112, "#FFFFFF", r=14, op=0.08))
        b.append(text(x + 18, 312, big, 34, "#FFFFFF", 700))
        b.append(text(x + 18, 343, small, 12.5, "#B9D2E6"))
        x += w + 14
    # an illustrative decision: one question, one probability per option (no real output)
    px, py, pw, ph = 806, 58, 338, 314
    b.append(rect(px, py, pw, ph, "#FFFFFF", r=16, op=0.10))
    b.append(text(px + 22, py + 36, "One question, one forward pass", 14, "#CFE3F2", 600))
    for i, (lab, frac) in enumerate([("A", 0.62), ("B", 0.27), ("C", 0.08), ("D", 0.03)]):
        y = py + 74 + i * 46
        b.append(text(px + 22, y + 16, lab, 15, "#FFFFFF", 700))
        b.append(rect(px + 48, y, pw - 70, 22, "#FFFFFF", r=11, op=0.10))
        b.append(rect(px + 48, y, (pw - 70) * frac, 22, TEAL if i == 0 else "#CFE3F2", r=11, op=1.0 if i == 0 else 0.55))
    b.append(text(px + 22, py + ph - 18, "No text is generated — the answer is a probability per option.", 11.5, "#B9D2E6"))
    b.append(text(56, 412, "Illustrative layout. Weights, code and prediction files are public.", 12, "#9FC3DC"))
    return document(W, H, b, DEFS)


def scoreboard() -> str:
    W, H = 1200, 668
    b = band(W, 84, "Scoreboard", "Two public benchmarks · scored with each benchmark's own rule")
    # left: Typed Decisions
    x, y, w, h = 40, 108, 700, 540
    b += panel(x, y, w, h, "Typed Decisions (English) — accuracy on the test split",
               "400 cases · 2,000 decisions · scored against the benchmark's gold labels")
    lab_r, bx, bw = x + 262, x + 276, 300
    lo, hi = 0.40, 0.86

    def px(v):
        return bx + (v - lo) / (hi - lo) * bw

    rows = [("K-Decision-9B-v2 · fitted track", "trained on the benchmark's train split", V2_FITTED, SLATE, None),
            ("YURIS-ZS ensemble · two models", "not submitted for ranking", ENSEMBLE["acc"], AMBER, ENSEMBLE["ci"]),
            ("YURIS-Decision · zero-shot", "this repository · 95% CI 0.776–0.815", SINGLE["acc"], TEAL, SINGLE["ci"]),
            ("Base model · Quyet-1.0-Large", "the benchmark's zero-shot listing", BASE_LISTED, "#C3CEDD", None)]
    top, pitch = y + 96, 70
    bot = top + len(rows) * pitch
    for t in (0.40, 0.50, 0.60, 0.70, 0.80):
        b.append(line(px(t), top - 14, px(t), bot, LINE, 1))
        b.append(text(px(t), bot + 22, f"{t:.2f}", 12, MUTED, 400, "middle"))
    for v in (TEACHER, PRIOR):
        b.append(line(px(v), top - 14, px(v), bot, INK, 1.2, "5 4"))
    for i, (name, sub, v, color, ci) in enumerate(rows):
        yy = top + i * pitch
        b.append(text(lab_r, yy + 6, name, 14.5, INK, 700, "end"))
        b.append(text(lab_r, yy + 25, sub, 11.5, MUTED, 400, "end"))
        b.append(rect(bx, yy + 10, bw, 20, PAPER, r=10))
        b.append(rect(bx, yy + 10, px(v) - bx, 20, color, r=10))
        if ci:
            b.append(line(px(ci[0]), yy + 20, px(ci[1]), yy + 20, INK, 1.8))
            b.append(line(px(ci[0]), yy + 13, px(ci[0]), yy + 27, INK, 1.8))
            b.append(line(px(ci[1]), yy + 13, px(ci[1]), yy + 27, INK, 1.8))
        b.append(text(x + w - 24, yy + 25, f"{v:.4f}", 14.5, INK, 700, "end"))
    b.append(text(x + 24, y + h - 46, "Whiskers: 95% interval from a case-level bootstrap (10,000 resamples).", 11.5, MUTED))
    b.append(text(x + 24, y + h - 27, "Dashed lines: the gold teacher's self-agreement (0.735) and the reference row “Prior” (0.470).", 11.5, MUTED))
    # right: Korean Jev Decision Index
    x2, y2, w2, h2 = 760, 108, 400, 540
    b += panel(x2, y2, w2, h2, "Korean Jev Decision Index v0.2", f"skill score, 0–100 · {KO_ITEMS:,} items · official scorer")
    ix, iw = x2 + 24, w2 - 48
    b.append(text(ix, y2 + 124, f"{KO_INDEX:.2f}", 46, TEAL, 700))
    b.append(text(ix, y2 + 148, "overall index · Korean specialist adapter", 12.5, MUTED))
    ry = y2 + 176
    for name, v, color in KO_AREAS:
        b.append(text(ix, ry + 14, name, 14, INK, 600))
        b.append(text(ix + iw, ry + 14, f"{v:.2f}", 14.5, INK, 700, "end"))
        b.append(rect(ix, ry + 24, iw, 14, PAPER, r=7))
        b.append(rect(ix, ry + 24, iw * v / 100, 14, color, r=7))
        ry += 62
    b.append(line(ix + iw * KO_INDEX / 100, y2 + 174, ix + iw * KO_INDEX / 100, ry - 20, INK, 1.2, "5 4"))
    b.append(text(x2 + 24, y2 + h2 - 27, "Dashed line: the overall index. The index has no official leaderboard.", 11.5, MUTED))
    return document(W, H, b, DEFS)


def by_type() -> str:
    W, H = 1200, 440
    b = band(W, 84, "Typed Decisions by decision type", f"YURIS-Decision · zero-shot · overall accuracy {SINGLE['acc']:.4f} "
                                                       f"({SINGLE['n']:,} / 2,000) · 95% CI 0.776–0.815")
    cw, gap, top, ch = 360, 20, 108, 292
    mx = {"kl": max(k[5] for k in KINDS), "brier": max(k[6] for k in KINDS), "ece": max(k[7] for k in KINDS)}
    for i, (label, _short, n, acc, ci, kl, brier, ece) in enumerate(KINDS):
        x = 40 + i * (cw + gap)
        b.append(rect(x, top, cw, ch, CARD, r=16, stroke=LINE))
        b.append(text(x + 24, top + 38, label, 19, INK, 700))
        b.append(text(x + 24, top + 60, f"{n} decisions", 12.5, MUTED))
        b.append(text(x + cw - 24, top + 56, f"{acc * 100:.1f}%", 38, TEAL, 700, "end"))
        ix, iw = x + 24, cw - 48
        b.append(rect(ix, top + 90, iw, 16, PAPER, r=8))
        b.append(rect(ix, top + 90, iw * acc, 16, TEAL, r=8))
        b.append(line(ix + iw * SINGLE["acc"], top + 88, ix + iw * SINGLE["acc"], top + 108, INK, 1.4, "3 3"))
        b.append(line(ix + iw * ci[0], top + 80, ix + iw * ci[1], top + 80, INK, 2))
        b.append(line(ix + iw * ci[0], top + 74, ix + iw * ci[0], top + 86, INK, 2))
        b.append(line(ix + iw * ci[1], top + 74, ix + iw * ci[1], top + 86, INK, 2))
        b.append(text(ix, top + 128, f"95% CI {ci[0] * 100:.1f}–{ci[1] * 100:.1f}  ·  dotted tick: overall {SINGLE['acc'] * 100:.1f}", 11.5, MUTED))
        for j, (name, key, val) in enumerate((("KL from gold ↓", "kl", kl), ("Brier ↓", "brier", brier), ("ECE ↓", "ece", ece))):
            yy = top + 166 + j * 40
            b.append(text(ix, yy, name, 13, INK, 600))
            b.append(text(ix + iw, yy, f"{val:.4f}", 13.5, INK, 700, "end"))
            b.append(rect(ix, yy + 8, iw, 8, PAPER, r=4))
            b.append(rect(ix, yy + 8, iw * val / mx[key], 8, SLATE, r=4))
    b.append(text(40, H - 18, "Lower is better for KL, Brier and ECE. Small bars are scaled to the highest value of that metric among the "
                              "three types.", 11.5, MUTED))
    return document(W, H, b, DEFS)


def korean_units() -> str:
    rows = KO_UNITS
    W, H = 1200, 222 + len(rows) * 42
    b = band(W, 84, "Korean Jev Decision Index v0.2 — 13 public Korean benchmarks",
             f"YURIS-Decision, Korean specialist adapter · skill score 0–100 · overall {KO_INDEX:.2f} on {KO_ITEMS:,} items")
    tx, bx, bw = 40, 452, 528
    top = 136

    def px(v):
        return bx + bw * v / 100

    b.append(text(1156, top - 14, "items", 12, MUTED, 600, "end"))
    for t in (0, 25, 50, 75, 100):
        b.append(line(px(t), top - 4, px(t), top + len(rows) * 42 - 6, LINE, 1))
        b.append(text(px(t), top + len(rows) * 42 + 12, str(t), 12, MUTED, 400, "middle"))
    b.append(line(px(KO_INDEX), top - 12, px(KO_INDEX), top + len(rows) * 42 - 6, INK, 1.2, "5 4"))
    b.append(text(px(KO_INDEX) + 6, top - 16, f"overall {KO_INDEX:.2f}", 12, INK, 700))
    for i, (area, unit, v, items) in enumerate(rows):
        yy = top + i * 42
        if i == 0 or rows[i - 1][0] != area:
            b.append(rect(tx, yy + 2, 166, 24, AREA_COLOR[area], r=12, op=0.16))
            b.append(text(tx + 83, yy + 19, area, 12, INK, 700, "middle"))
        b.append(text(tx + 182, yy + 20, unit, 14, INK, 600))
        b.append(rect(bx, yy + 4, bw, 18, PAPER, r=9))
        b.append(rect(bx, yy + 4, px(v) - bx, 18, AREA_COLOR[area], r=9))
        b.append(text(px(v) + 8, yy + 19, f"{v:.2f}", 13.5, INK, 700))
        b.append(text(1156, yy + 19, items, 12.5, MUTED, 400, "end"))
    b.append(text(tx, H - 18, "Skill: chance-corrected, clipped at 0 and 100. Items: requests per unit. NOLLI (3.07) and SQuARe (53.09) are the "
                              "weakest units; both are listed under Known limitations.", 11.5, MUTED))
    return document(W, H, b, DEFS)


def how_it_works() -> str:
    W, H = 1200, 372
    b = band(W, 84, "How it works", "Nothing is generated: the logits of the option letters at the last prompt position are the answer")
    steps = [("State + question", ["A case (text or structured JSON)", "and one question with its options:", "pick one, yes / no, or a level."]),
             ("One prompt", ["The state, the question and the", "options, each with a letter — A, B, C, …", "— in the base model's format."]),
             ("One forward pass", ["The model runs once per question.", "At the last position it scores every", "letter of the vocabulary."]),
             ("Probabilities", ["The option letters' scores become", "a probability distribution over the", "options. Nothing else is produced."])]
    bw, gap, top, bh = 254, 36, 110, 176
    for i, (title, lines) in enumerate(steps):
        x = 46 + i * (bw + gap)
        b.append(rect(x, top, bw, bh, CARD, r=16, stroke=LINE))
        b.append(f'<circle cx="{x + 30}" cy="{top + 32}" r="13" fill="{TEAL}"/>')
        b.append(text(x + 30, top + 37, str(i + 1), 13.5, "#FFFFFF", 700, "middle"))
        b.append(text(x + 52, top + 37, title, 16, INK, 700))
        for j, s in enumerate(lines):
            b.append(text(x + 22, top + 76 + j * 22, s, 12.5, MUTED))
        if i < 3:
            ax = x + bw + 9
            b.append(line(ax, top + bh / 2, ax + 18, top + bh / 2, SLATE, 2.2))
            b.append(f'<path d="M{ax + 12},{top + bh / 2 - 5} L{ax + 19},{top + bh / 2} L{ax + 12},{top + bh / 2 + 5}" fill="none" stroke="{SLATE}" stroke-width="2.2"/>')
    ry = top + bh + 30
    b.append(text(46, ry + 5, "Choice questions are read once per rotation of the options, and the readings are averaged:", 13.5, INK, 600))
    for i, order in enumerate(("A B C D", "B C D A", "C D A B", "D A B C")):
        x = 46 + i * 112
        b.append(rect(x, ry + 18, 98, 30, "#E6F4F1", r=15))
        b.append(text(x + 49, ry + 38, order, 13, TEAL, 700, "middle", ls=1.5))
    b.append(text(520, ry + 38, "→  one probability per option, in the original order", 13, MUTED))
    return document(W, H, b, DEFS)


def training() -> str:
    W, H = 1200, 440
    b = band(W, 84, "Choosing the adapter scale", "Four candidates in a fixed order, scored on the benchmark's public train split (1,200 cases, 6,000 decisions)")
    x0, x1, y0, y1 = 120, 1080, 116, 344
    lo, hi = 80.0, 87.0

    def py(v):
        return y1 - (v - lo) / (hi - lo) * (y1 - y0)

    for t in range(80, 88):
        b.append(line(x0, py(t), x1, py(t), LINE, 1))
        b.append(text(x0 - 12, py(t) + 4, str(t), 12, MUTED, 400, "end"))
    slot = (x1 - x0) / len(SCALE)
    for i, (k, v) in enumerate(SCALE):
        cx = x0 + slot * (i + 0.5)
        chosen = k == SCALE[-1][0]
        b.append(rect(cx - 62, py(v), 124, y1 - py(v), TEAL if chosen else SLATE, r=8, op=1.0 if chosen else 0.75))
        if chosen:
            b.append(text(cx, py(v) + 30, f"{v:.2f}", 16, "#FFFFFF", 700, "middle"))
        else:
            b.append(text(cx, py(v) - 10, f"{v:.2f}", 16, INK, 700, "middle"))
        b.append(text(cx, y1 + 24, f"candidate {k}", 13, INK, 600, "middle"))
        if chosen:
            b.append(text(cx, y1 + 44, "chosen", 12, TEAL, 700, "middle"))
    b.append(line(x0, py(SCALE_BASE), x1, py(SCALE_BASE), AMBER, 1.8, "6 4"))
    b.append(text(x0 + 6, py(SCALE_BASE) - 9, f"base model {SCALE_BASE:.2f}", 12.5, AMBER, 700))
    b.append(text(x0, H - 26, "Rule, written down before scoring: take the first candidate that keeps at least 85.03 (the base model minus 0.7 points). "
                              "The vertical axis starts at 80.", 12, MUTED))
    return document(W, H, b, DEFS)


FIGURES = {"cover.svg": cover, "scoreboard.svg": scoreboard, "typed-by-type.svg": by_type,
           "korean-by-unit.svg": korean_units, "how-it-works.svg": how_it_works, "training.svg": training}

if __name__ == "__main__":
    for name, fn in FIGURES.items():
        (OUT / name).write_text(fn(), encoding="utf-8", newline="\n")
        print(f"wrote {name}")
