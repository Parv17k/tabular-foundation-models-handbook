"""Generate the handbook's SVG diagrams from one shared visual system.

Run:  python assets/src/make_diagrams.py
Writes every diagram to assets/*.svg. Each diagram is drawn on its own light
card with a subtle border, so it reads well in both GitHub light and dark mode.
Only plain SVG primitives are used (no external fonts, no foreignObject).
"""
from __future__ import annotations

from pathlib import Path
from xml.sax.saxutils import escape

OUT = Path(__file__).resolve().parents[1]

# ----------------------------------------------------------------- palette
INK = "#0F172A"        # primary text
MUTED = "#475569"      # secondary text
FAINT = "#94A3B8"      # tertiary text / guides
LINE = "#E2E8F0"       # borders
BG = "#FFFFFF"
SOFT = "#F8FAFC"

BLUE, BLUE_BG = "#4F46E5", "#EEF2FF"      # context / training rows / learning
TEAL, TEAL_BG = "#0F766E", "#F0FDFA"      # model / transformer
AMBER, AMBER_BG = "#B45309", "#FFFBEB"    # queries / test rows / predictions
ROSE, ROSE_BG = "#BE123C", "#FFF1F2"      # risk / caution
SLATE_BG = "#F1F5F9"

FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
MONO = "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"


# ----------------------------------------------------------------- primitives
def svg(w: int, h: int, body: str, title: str) -> str:
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-label="{escape(title)}">
<title>{escape(title)}</title>
<defs>
  <marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{MUTED}"/></marker>
  <marker id="arrB" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{BLUE}"/></marker>
  <marker id="arrT" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{TEAL}"/></marker>
  <marker id="arrA" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{AMBER}"/></marker>
  <marker id="arrR" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{ROSE}"/></marker>
  <linearGradient id="hero" x1="0" y1="0" x2="1" y2="1">
    <stop offset="0" stop-color="#EEF2FF"/><stop offset="0.55" stop-color="#F8FAFC"/><stop offset="1" stop-color="#F0FDFA"/>
  </linearGradient>
</defs>
<rect x="1" y="1" width="{w-2}" height="{h-2}" rx="18" fill="{BG}" stroke="{LINE}" stroke-width="2"/>
{body}
</svg>
"""


def rect(x, y, w, h, fill=SOFT, stroke=LINE, rx=12, sw=1.5, dash=None, opacity=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    o = f' fill-opacity="{opacity}"' if opacity is not None else ""
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}"{o} stroke="{stroke}" stroke-width="{sw}"{d}/>'


def text(x, y, s, size=15, weight=400, fill=INK, anchor="start", family=FONT, italic=False, ls=None):
    st = ' font-style="italic"' if italic else ""
    l = f' letter-spacing="{ls}"' if ls is not None else ""
    return (f'<text x="{x}" y="{y}" font-family="{family}" font-size="{size}" font-weight="{weight}" '
            f'fill="{fill}" text-anchor="{anchor}"{st}{l}>{escape(s)}</text>')


def lines(x, y, rows, size=14, gap=20, **kw):
    return "".join(text(x, y + i * gap, r, size=size, **kw) for i, r in enumerate(rows))


def arrow(x1, y1, x2, y2, color=MUTED, marker="arr", sw=2, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return (f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{sw}"{d} '
            f'marker-end="url(#{marker})"/>')


def path(d, color=MUTED, marker="arr", sw=2, dash=None, fill="none"):
    da = f' stroke-dasharray="{dash}"' if dash else ""
    m = f' marker-end="url(#{marker})"' if marker else ""
    return f'<path d="{d}" fill="{fill}" stroke="{color}" stroke-width="{sw}"{da}{m}/>'


def pill(x, y, s, fill, color, size=12, pad=10, h=24, weight=600):
    w = int(len(s) * size * 0.6) + 2 * pad
    return (rect(x, y, w, h, fill=fill, stroke=fill, rx=h / 2, sw=1)
            + text(x + w / 2, y + h / 2 + size * 0.36, s, size=size, weight=weight, fill=color, anchor="middle")), w


def box(x, y, w, h, title, body=(), accent=BLUE, bg=BLUE_BG, tsize=16, bsize=13.5, gap=19):
    out = rect(x, y, w, h, fill=bg, stroke=accent, rx=14, sw=1.6)
    out += text(x + 16, y + 28, title, size=tsize, weight=700, fill=accent)
    out += lines(x + 16, y + 52, body, size=bsize, gap=gap, fill=INK)
    return out


def heading(x, y, title, subtitle=None):
    out = text(x, y, title, size=22, weight=700)
    if subtitle:
        out += text(x, y + 26, subtitle, size=14.5, fill=MUTED)
    return out


def grid(x, y, rows, cols, cw, ch, fills, stroke=BG):
    """fills: function(r, c) -> colour."""
    out = ""
    for r in range(rows):
        for c in range(cols):
            out += f'<rect x="{x + c * cw}" y="{y + r * ch}" width="{cw - 3}" height="{ch - 3}" rx="4" fill="{fills(r, c)}" stroke="{stroke}"/>'
    return out


# ----------------------------------------------------------------- diagrams
def banner():
    W, H = 1200, 420
    b = f'<rect x="2" y="2" width="{W-4}" height="{H-4}" rx="17" fill="url(#hero)"/>'
    b += text(64, 92, "THE ENGINEERING HANDBOOK", size=14, weight=700, fill=BLUE, ls=2.5)
    b += text(64, 150, "Tabular Foundation Models", size=50, weight=800)
    b += text(64, 194, "From zero-shot baselines to production scale", size=22, fill=MUTED)
    # model chips
    x = 64
    for name in ["TabPFN", "TabICL", "Mitra", "LimiX", "Kumo Tabular", "GBDTs"]:
        p, w = pill(x, 222, name, "#FFFFFF", INK, size=13, h=28)
        b += rect(x, 222, w, 28, fill="#FFFFFF", stroke=LINE, rx=14, sw=1.2) + p.split("/>", 1)[1]
        x += w + 8
    # stats
    stats = [("10", "chapters"), ("88", "verified references"), ("23", "runnable scripts"), ("Nov 2026", "facts last verified")]
    x = 64
    for big, small in stats:
        b += rect(x, 280, 148, 82, fill="#FFFFFF", stroke=LINE, rx=14)
        b += text(x + 16, 316, big, size=26, weight=800, fill=TEAL)
        b += text(x + 16, 344, small, size=13, fill=MUTED)
        x += 160
    # illustration: context + queries -> transformer -> probabilities
    gx, gy = 700, 70
    b += text(gx, gy, "context: your labelled rows", size=12.5, weight=600, fill=BLUE)
    b += grid(gx, gy + 10, 6, 5, 30, 22, lambda r, c: BLUE if c == 4 else BLUE_BG)
    b += text(gx, gy + 168, "queries: rows to predict", size=12.5, weight=600, fill=AMBER)
    b += grid(gx, gy + 178, 3, 5, 30, 22, lambda r, c: "#FDE68A" if c == 4 else AMBER_BG)
    b += text(gx + 4 * 30 + 13, gy + 178 + 16, "?", size=14, weight=800, fill=AMBER, anchor="middle")
    b += text(gx + 4 * 30 + 13, gy + 178 + 38, "?", size=14, weight=800, fill=AMBER, anchor="middle")
    b += text(gx + 4 * 30 + 13, gy + 178 + 60, "?", size=14, weight=800, fill=AMBER, anchor="middle")
    b += arrow(gx + 160, 205, gx + 205, 205, color=TEAL, marker="arrT", sw=2.5)
    b += rect(gx + 212, 130, 112, 150, fill=TEAL_BG, stroke=TEAL, rx=16, sw=2)
    for i in range(4):
        b += rect(gx + 228, 148 + i * 30, 80, 20, fill="#FFFFFF", stroke=TEAL, rx=6, sw=1.2)
    b += text(gx + 268, 300, "pretrained", size=12.5, weight=600, fill=TEAL, anchor="middle")
    b += text(gx + 268, 316, "transformer", size=12.5, weight=600, fill=TEAL, anchor="middle")
    b += arrow(gx + 330, 205, gx + 360, 205, color=TEAL, marker="arrT", sw=2.5)
    for i, p in enumerate([0.86, 0.12, 0.58]):
        yy = 168 + i * 34
        b += rect(gx + 366, yy, 70, 18, fill=SLATE_BG, stroke=SLATE_BG, rx=5)
        b += rect(gx + 366, yy, int(70 * p), 18, fill=AMBER, stroke=AMBER, rx=5)
        b += text(gx + 444, yy + 14, f"{p:.2f}", size=12.5, weight=600, fill=INK, family=MONO)
    b += text(gx + 366, 300, "predictions in", size=12.5, weight=600, fill=AMBER)
    b += text(gx + 366, 316, "one forward pass", size=12.5, weight=600, fill=AMBER)
    return svg(W, H, b, "Tabular Foundation Models handbook banner")


def roadmap():
    W, H = 1200, 470
    b = heading(40, 52, "Learning roadmap", "Ten chapters, from first principles to production. Follow the whole path, or jump to your track.")
    cols = [
        ("FOUNDATIONS", BLUE, BLUE_BG, [("01", "Tabular foundations", "trees, inductive bias, baselines"),
                                       ("02", "TabPFN & in-context learning", "attention, PFNs, priors"),
                                       ("03", "The modern landscape", "models, benchmarks, leaderboards")]),
        ("PRACTICE", TEAL, TEAL_BG, [("04", "Data & preprocessing", "leakage, splits, context curation"),
                                    ("05", "Overcoming scale limits", "KV cache, retrieval, fine-tuning"),
                                    ("06", "Evaluation & interpretability", "calibration, conformal, SHAP")]),
        ("PRODUCTION", AMBER, AMBER_BG, [("07", "Production & MLOps", "serving, distillation, monitoring"),
                                        ("09", "Industry applications", "product roles, applied evidence"),
                                        ("10", "Production problems playbook", "failure modes and fixes")]),
    ]
    x0, cw, gap = 40, 360, 20
    for i, (label, acc, bg, items) in enumerate(cols):
        x = x0 + i * (cw + gap)
        b += rect(x, 100, cw, 300, fill=bg, stroke=bg, rx=16)
        b += text(x + 20, 130, label, size=13, weight=800, fill=acc, ls=2)
        for j, (num, title, sub) in enumerate(items):
            y = 148 + j * 82
            b += rect(x + 16, y, cw - 32, 68, fill="#FFFFFF", stroke=LINE, rx=12)
            b += f'<circle cx="{x + 46}" cy="{y + 34}" r="18" fill="{acc}"/>'
            b += text(x + 46, y + 39.5, num, size=14, weight=800, fill="#FFFFFF", anchor="middle")
            b += text(x + 76, y + 30, title, size=15.5, weight=700)
            b += text(x + 76, y + 51, sub, size=13, fill=MUTED)
        if i < 2:
            b += arrow(x + cw + 2, 250, x + cw + gap - 2, 250, color=FAINT, sw=2)
    b += rect(40, 414, 1120, 40, fill=ROSE_BG, stroke=ROSE_BG, rx=12)
    b += f'<circle cx="68" cy="434" r="13" fill="{ROSE}"/>' + text(68, 439, "08", size=12, weight=800, fill="#FFFFFF", anchor="middle")
    b += text(92, 439.5, "Interview prep: 46 questions with model answers, 4 coding exercises, junior to staff level, and a 7-day study plan", size=14.5, weight=600, fill=ROSE)
    return svg(W, H, b, "Learning roadmap of the handbook")


def icl_vs_classic():
    W, H = 1200, 430
    b = heading(40, 52, "Classic training vs. in-context learning", "Where does the learning happen?")
    # classic lane
    b += rect(40, 90, 1120, 130, fill=SOFT, stroke=LINE, rx=16)
    b += text(64, 120, "CLASSIC ML", size=13, weight=800, fill=MUTED, ls=2)
    b += text(64, 140, "e.g. XGBoost, MLP", size=12.5, fill=MUTED)
    b += box(230, 112, 190, 88, "Your data", ["labelled rows"], accent=BLUE, bg=BLUE_BG)
    b += arrow(424, 156, 470, 156)
    b += box(474, 112, 250, 88, "Training loop", ["hundreds of boosting or", "gradient steps on YOUR data"], accent=ROSE, bg=ROSE_BG)
    b += arrow(728, 156, 774, 156)
    b += box(778, 112, 160, 88, "Fitted model", ["new parameters"], accent=TEAL, bg=TEAL_BG)
    b += arrow(942, 156, 988, 156)
    b += box(992, 112, 148, 88, "Predict", ["cheap: walk", "the trees"], accent=AMBER, bg=AMBER_BG)
    # tfm lane
    b += rect(40, 236, 1120, 170, fill=SOFT, stroke=LINE, rx=16)
    b += text(64, 266, "TABULAR", size=13, weight=800, fill=MUTED, ls=2)
    b += text(64, 284, "FOUNDATION", size=13, weight=800, fill=MUTED, ls=2)
    b += text(64, 302, "MODEL", size=13, weight=800, fill=MUTED, ls=2)
    b += text(64, 322, "e.g. TabPFN, TabICL", size=12.5, fill=MUTED)
    b += rect(230, 252, 494, 52, fill="#FFFFFF", stroke=LINE, rx=12, dash="5 4")
    b += text(246, 274, "ONCE, BY THE MODEL AUTHORS", size=11.5, weight=800, fill=FAINT, ls=1.5)
    b += text(246, 294, "pretrain on ~10⁸ synthetic datasets: learns how to learn", size=14, weight=600, fill=TEAL)
    b += arrow(640, 305, 640, 317, color=TEAL, marker="arrT", sw=2.4)
    b += box(230, 318, 250, 72, "Your data = context", ["labelled rows + rows to predict"], accent=BLUE, bg=BLUE_BG, gap=18)
    b += arrow(484, 354, 530, 354)
    b += box(534, 318, 250, 72, "One forward pass", ["no training on your data"], accent=TEAL, bg=TEAL_BG)
    b += arrow(788, 354, 834, 354)
    b += box(838, 318, 302, 72, "Predictive distribution", ["heavier compute moves to prediction"], accent=AMBER, bg=AMBER_BG)
    return svg(W, H, b, "Classic training compared with in-context learning")


def pfn_pipeline():
    W, H = 1200, 500
    b = heading(40, 52, "How a Prior-Data Fitted Network is built and used", "Pretraining turns Bayesian inference into ordinary supervised learning (Müller et al., ICLR 2022).")
    b += rect(40, 96, 820, 340, fill=SOFT, stroke=LINE, rx=16)
    b += text(60, 124, "PRETRAINING (ONCE)", size=13, weight=800, fill=MUTED, ls=2)
    # step 1 prior: SCM graph
    b += box(60, 140, 240, 236, "1  Sample a mechanism", ["from the prior: a random", "structural causal model"], accent=BLUE, bg=BLUE_BG)
    nodes = [(110, 268), (180, 240), (250, 268), (145, 330), (225, 330)]
    for (x1, y1), (x2, y2) in [(nodes[0], nodes[3]), (nodes[1], nodes[3]), (nodes[1], nodes[4]), (nodes[2], nodes[4]), (nodes[0], nodes[1])]:
        b += arrow(x1, y1, x2 - (x2 - x1) * 0.18, y2 - (y2 - y1) * 0.18, color=BLUE, marker="arrB", sw=1.6)
    for i, (x, y) in enumerate(nodes):
        fill = AMBER if i == 4 else "#FFFFFF"
        b += f'<circle cx="{x}" cy="{y}" r="13" fill="{fill}" stroke="{BLUE}" stroke-width="1.8"/>'
    b += text(240, 362, "target", size=11.5, weight=600, fill=AMBER, anchor="middle")
    b += arrow(304, 258, 336, 258)
    # step 2 dataset with hidden label
    b += box(340, 140, 230, 236, "2  Generate a dataset", ["hide some labels"], accent=TEAL, bg=TEAL_BG)
    b += grid(362, 212, 6, 5, 36, 24, lambda r, c: (AMBER_BG if r >= 4 else BLUE_BG) if c < 4 else ("#FDE68A" if r >= 4 else BLUE))
    b += text(362 + 4 * 36 + 16, 212 + 4 * 24 + 17, "?", size=14, weight=800, fill=AMBER, anchor="middle")
    b += text(362 + 4 * 36 + 16, 212 + 5 * 24 + 17, "?", size=14, weight=800, fill=AMBER, anchor="middle")
    b += arrow(574, 258, 606, 258)
    # step 3 train
    b += box(610, 140, 230, 236, "3  Predict hidden labels", ["transformer sees the rest", "of the dataset; update", "weights with cross-entropy"], accent=ROSE, bg=ROSE_BG)
    b += rect(650, 268, 150, 78, fill="#FFFFFF", stroke=ROSE, rx=12)
    b += text(725, 300, "loss = −log q(y | x, D)", size=13, weight=600, fill=ROSE, anchor="middle", family=MONO)
    b += text(725, 326, "≈ KL to the true posterior", size=12.5, fill=MUTED, anchor="middle")
    b += path("M 725 378 C 725 408, 180 408, 180 382", color=FAINT, dash="6 5")
    b += text(452, 420, "repeat ~10⁸ times with fresh mechanisms", size=13, weight=600, fill=MUTED, anchor="middle")
    # inference
    b += arrow(864, 258, 896, 258, color=TEAL, marker="arrT", sw=2.5)
    b += rect(900, 96, 260, 340, fill=AMBER_BG, stroke=AMBER, rx=16, sw=1.6)
    b += text(920, 124, "INFERENCE, EVERY DATASET", size=12.5, weight=800, fill=AMBER, ls=1)
    b += lines(920, 160, ["Your real table becomes the", "context. One forward pass", "returns p(y | x, D): an", "approximate posterior", "predictive distribution."], size=14.5, gap=22)
    b += lines(920, 290, ["No gradient steps.", "No hyperparameter search."], size=14.5, gap=22, weight=700, fill=AMBER)
    b += rect(916, 350, 228, 70, fill="#FFFFFF", stroke=AMBER, rx=12, sw=1)
    b += text(930, 374, "TabPFN v2, Nature 2025:", size=12.5, weight=700, fill=AMBER)
    b += text(930, 394, "beats a 4-hour tuned ensemble", size=12.5, fill=INK)
    b += text(930, 411, "in 2.8 seconds (classification)", size=12.5, fill=INK)
    b += text(40, 470, "The prior is the product: a PFN can only approximate Bayesian prediction for the kinds of data its prior can generate.", size=14.5, weight=600, fill=MUTED)
    return svg(W, H, b, "Prior-Data Fitted Network pretraining and inference pipeline")


def two_way_attention():
    W, H = 1200, 470
    b = heading(40, 52, "TabPFN v2: one representation per cell, two kinds of attention", "Hollmann et al., Nature 637, 319–326 (2025)")
    gx, gy, cw, ch = 70, 120, 74, 44
    rows, cols = 6, 5
    def fill(r, c):
        if r == 2 and c == 1:
            return TEAL
        if r == 2:
            return "#C7D2FE" if r < 4 else AMBER_BG
        if c == 1:
            return "#99F6E4" if r < 4 else "#FDE68A"
        return BLUE_BG if r < 4 else AMBER_BG
    b += grid(gx, gy, rows, cols, cw, ch, fill)
    heads = ["age", "income", "tenure", "region", "target"]
    for c, hname in enumerate(heads):
        b += text(gx + c * cw + cw / 2 - 1, gy - 12, hname, size=13, weight=600, fill=MUTED, anchor="middle")
    for r in range(rows):
        lab = f"train {r + 1}" if r < 4 else f"test {r - 3}"
        b += text(gx - 10, gy + r * ch + 27, lab, size=12.5, weight=600, fill=BLUE if r < 4 else AMBER, anchor="end")
    b += text(gx + 4 * cw + cw / 2 - 1, gy + 4 * ch + 28, "?", size=16, weight=800, fill=AMBER, anchor="middle")
    b += text(gx + 4 * cw + cw / 2 - 1, gy + 5 * ch + 28, "?", size=16, weight=800, fill=AMBER, anchor="middle")
    # row attention: along the highlighted row (train 3)
    y_row = gy + 2 * ch + (ch - 3) / 2
    b += f'<line x1="{gx + 10}" y1="{y_row}" x2="{gx + cols * cw - 14}" y2="{y_row}" stroke="#FFFFFF" stroke-width="7" stroke-linecap="round"/>'
    b += (f'<line x1="{gx + 12}" y1="{y_row}" x2="{gx + cols * cw - 16}" y2="{y_row}" stroke="{BLUE}" stroke-width="2.6" '
          f'marker-start="url(#arrB)" marker-end="url(#arrB)"/>')
    # column attention: down the highlighted column, training rows only
    x_col = gx + cw + (cw - 3) / 2
    b += f'<line x1="{x_col}" y1="{gy + 8}" x2="{x_col}" y2="{gy + 4 * ch - 12}" stroke="#FFFFFF" stroke-width="7" stroke-linecap="round"/>'
    b += (f'<line x1="{x_col}" y1="{gy + 10}" x2="{x_col}" y2="{gy + 4 * ch - 14}" stroke="{TEAL}" stroke-width="2.6" '
          f'marker-start="url(#arrT)" marker-end="url(#arrT)"/>')
    # test rows read from training rows only
    b += path(f"M {gx + 3 * cw + 36} {gy + 5 * ch + 32} L {gx + 3 * cw + 36} {gy + 3 * ch + 12}", color=AMBER, marker="arrA", sw=2.4, dash="5 4")
    # legend / explanation
    lx = 520
    b += box(lx, 100, 300, 136, "Step 1 · Row attention", ["each cell looks at the other", "features of the same row:", "how do this row's values relate?"], accent=BLUE, bg=BLUE_BG)
    b += box(lx + 320, 100, 300, 136, "Step 2 · Column attention", ["each cell looks at the same", "feature in other rows: how", "does this value compare?"], accent=TEAL, bg=TEAL_BG)
    b += box(lx, 254, 620, 112, "Test rows attend to training rows only", ["predictions do not depend on which other test rows share the batch,", "and the training-side computation can be cached (KV cache)"], accent=AMBER, bg=AMBER_BG)
    b += rect(lx, 382, 620, 56, fill=SOFT, stroke=LINE, rx=12)
    b += text(lx + 16, 405, "Why per-cell? Column order does not matter (equivariance), and each feature", size=13.5, fill=INK)
    b += text(lx + 16, 425, "is treated individually, like a tree split. Cost: attention over rows AND columns.", size=13.5, fill=INK)
    b += text(gx, gy + rows * ch + 30, "Dark cell: the cell being updated. Blue: its row. Teal: its column.", size=12.5, fill=MUTED, italic=True)
    b += text(gx, gy + rows * ch + 49, "Dashed amber: test rows read from training rows only.", size=12.5, fill=MUTED, italic=True)
    return svg(W, H, b, "TabPFN v2 two-way attention over table cells")


def timeline():
    W, H = 1200, 500
    b = heading(40, 52, "Five years of tabular foundation models", "Largest stated training-set size of the TabPFN line, plus other milestones. Dates are first arXiv versions.")
    # capacity bars (log scale): 1K, 10K, 50K, 1M
    base_y, top = 400, 140
    import math

    def yv(n):
        return base_y - (math.log10(n) - 2.5) / (6.2 - 2.5) * (base_y - top)
    xs = {"2022": 140, "2023": 290, "2025": 520, "2025b": 700, "2026": 900, "2026b": 1060}
    for v, lab in [(1e3, "1K"), (1e4, "10K"), (1e5, "100K"), (1e6, "1M")]:
        y = yv(v)
        b += f'<line x1="70" y1="{y:.1f}" x2="1150" y2="{y:.1f}" stroke="{LINE}" stroke-dasharray="3 5"/>'
        b += text(62, y + 4, lab, size=12, fill=FAINT, anchor="end", family=MONO)
    bars = [("2023", 1e3, "TabPFN v1", "ICLR 2023"), ("2025", 1e4, "TabPFN v2", "Nature, Jan 2025"),
            ("2025b", 5e4, "TabPFN-2.5", "Nov 2025"), ("2026", 1e6, "TabPFN-3", "May 2026"), ("2026b", 1e6, "TabPFN-3.5", "Sep 2026")]
    for key, n, name, when in bars:
        x = xs[key]
        y = yv(n)
        b += rect(x - 34, y, 68, base_y - y, fill=BLUE_BG, stroke=BLUE, rx=8, sw=1.6)
        b += text(x, y - 26, name, size=14, weight=700, fill=BLUE, anchor="middle")
        b += text(x, y - 9, when, size=12, fill=MUTED, anchor="middle")
    # PFN marker
    b += f'<circle cx="{xs["2022"]}" cy="{base_y - 6}" r="9" fill="{TEAL}"/>'
    b += text(xs["2022"], base_y - 60, "PFNs", size=14, weight=700, fill=TEAL, anchor="middle")
    b += text(xs["2022"], base_y - 43, "ICLR 2022", size=12, fill=MUTED, anchor="middle")
    b += text(xs["2022"], base_y - 26, "the theory", size=12, fill=MUTED, anchor="middle")
    # axis
    b += f'<line x1="70" y1="{base_y}" x2="1150" y2="{base_y}" stroke="{FAINT}" stroke-width="1.5"/>'
    # other milestones row
    ms = [(380, "TabICL", "Feb 2025 · ICML 2025", TEAL), (520, "TabArena", "Jun 2025 · living benchmark", ROSE),
          (640, "LimiX · Mitra", "Sep–Oct 2025", TEAL), (790, "TabICLv2", "Feb 2026 · ICML 2026", TEAL),
          (980, "Mitra-v2 · LimiX-2", "Sep 2026", TEAL), (1100, "Kumo Tabular", "Nov 2026", TEAL)]
    for i, (x, name, sub, col) in enumerate(ms):
        yy = 432 if i % 2 == 0 else 474
        b += f'<line x1="{x}" y1="{base_y}" x2="{x}" y2="{yy - 16}" stroke="{col}" stroke-width="1.2" stroke-dasharray="2 3"/>'
        b += f'<circle cx="{x}" cy="{base_y}" r="5" fill="{col}"/>'
        b += text(x, yy, name, size=13, weight=700, fill=col, anchor="middle")
        b += text(x, yy + 16, sub, size=11.5, fill=MUTED, anchor="middle")
    return svg(W, H + 20, b, "Timeline of tabular foundation models 2022 to 2026")


def scale_toolbox():
    W, H = 1200, 470
    b = heading(40, 52, "The scale toolbox", "Identify which limit you hit, then pick the cheapest remedy that works on your validation split.")
    cards = [
        ("Too many ROWS", BLUE, BLUE_BG, [("scale-ready checkpoints", "TabPFN-3/3.5, TabICLv2, Kumo"), ("subsample + ensemble", "stratified, bagged contexts"),
                                          ("retrieved local contexts", "kNN per query batch"), ("compress or fine-tune", "TuneTables, fine-tuning")]),
        ("Too many FEATURES", TEAL, TEAL_BG, [("check the checkpoint's range", "pretraining width matters"), ("feature selection", "fitted inside each CV fold"),
                                              ("feature-subsampling", "ensembles over column subsets"), ("wide-table checkpoints", "e.g. TabPFN-Wide")]),
        ("Too many CLASSES", AMBER, AMBER_BG, [("decomposition wrappers", "error-correcting output codes"), ("native many-class models", "TabICL, Mitra-v2"),
                                               ("hierarchical grouping", "coarse classes, then fine"), ("protect rare classes", "stratify every context")]),
        ("LATENCY / MEMORY", ROSE, ROSE_BG, [("cache the context", "KV cache, fit once"), ("chunk and batch", "never predict row by row"),
                                             ("lower precision", "int8 / fp8 cache, offloading"), ("distil", "GBDT or MLP student on CPU")]),
    ]
    x = 40
    for title, acc, bg, items in cards:
        b += rect(x, 100, 266, 290, fill=bg, stroke=acc, rx=16, sw=1.6)
        b += text(x + 20, 134, title, size=16.5, weight=800, fill=acc)
        b += f'<line x1="{x + 20}" y1="148" x2="{x + 246}" y2="148" stroke="{acc}" stroke-opacity="0.35"/>'
        for j, (main, sub) in enumerate(items):
            yy = 182 + j * 54
            b += f'<circle cx="{x + 26}" cy="{yy - 5}" r="3.5" fill="{acc}"/>'
            b += text(x + 38, yy, main, size=14.5, weight=600, fill=INK)
            b += text(x + 38, yy + 19, sub, size=12.5, fill=MUTED)
        x += 284
    b += rect(40, 404, 1120, 46, fill=SOFT, stroke=LINE, rx=12)
    b += text(60, 433, "Always compare with a tuned GBDT at the same data size: at large scale it is often equally accurate and far cheaper.", size=14.5, weight=600, fill=MUTED)
    return svg(W, H, b, "Toolbox of techniques for scaling tabular foundation models")


def production_architecture():
    W, H = 1200, 566
    b = heading(40, 52, "A tabular foundation model in production", "Three versioned artifacts in, three serving patterns out, and a gated loop that keeps the context fresh.")
    # artifacts
    arts = [("Pretrained weights", "pinned version + checksum", TEAL, TEAL_BG, "license"),
            ("Code + configuration", "preprocessing, ensemble size, precision", MUTED, SLATE_BG, None),
            ("Context snapshot", "your labelled rows: immutable, hashed", BLUE, BLUE_BG, "sensitive")]
    for i, (t, s_, acc, bg, tag) in enumerate(arts):
        y = 104 + i * 92
        b += rect(40, y, 290, 76, fill=bg, stroke=acc, rx=14, sw=1.6)
        b += text(58, y + 32, t, size=16, weight=700, fill=acc if acc != MUTED else INK)
        b += text(58, y + 55, s_, size=13, fill=MUTED)
        if tag:
            tw = len(tag) * 7 + 18
            b += rect(318 - tw, y + 12, tw, 22, fill=ROSE_BG, stroke=ROSE, rx=11, sw=1)
            b += text(318 - tw / 2, y + 27.5, tag, size=11.5, weight=700, fill=ROSE, anchor="middle")
        b += arrow(334, y + 38, 398, 200 + i * 22, color=FAINT, sw=1.8)
    # fitted model
    b += rect(404, 170, 200, 104, fill=TEAL, stroke=TEAL, rx=16)
    b += text(504, 212, "Fitted TFM", size=19, weight=800, fill="#FFFFFF", anchor="middle")
    b += text(504, 236, "weights + context", size=13, fill="#CCFBF1", anchor="middle")
    b += text(504, 254, "+ KV cache", size=13, fill="#CCFBF1", anchor="middle")
    # serving patterns
    pats = [("A · Batch scoring", "GPU job, minutes to hours"), ("B · Online service", "cached context, micro-batching"),
            ("C · Distilled student", "GBDT / MLP on CPU, sub-ms")]
    for i, (t, s) in enumerate(pats):
        y = 104 + i * 92
        b += arrow(608, 222, 676, y + 38, color=TEAL, marker="arrT", sw=1.8)
        b += rect(680, y, 270, 76, fill=AMBER_BG, stroke=AMBER, rx=14, sw=1.6)
        b += text(698, y + 32, t, size=16, weight=700, fill=AMBER)
        b += text(698, y + 55, s, size=13, fill=MUTED)
        b += arrow(954, y + 38, 1000, y + 38, color=FAINT, sw=1.8)
    b += rect(1004, 104, 156, 260, fill=SOFT, stroke=LINE, rx=14)
    b += text(1082, 222, "Products", size=16, weight=700, anchor="middle")
    b += text(1082, 244, "& decisions", size=16, weight=700, anchor="middle")
    # monitoring loop
    b += rect(40, 406, 1120, 136, fill=SOFT, stroke=LINE, rx=16, dash="6 5")
    b += text(60, 432, "MONITORING & CONTEXT REFRESH LOOP", size=13, weight=800, fill=MUTED, ls=2)
    steps = [("Log", "inputs, outputs,", "model card"), ("Monitor", "drift, delayed labels,", "latency, memory"),
             ("Validate", "release eval suite on", "candidate snapshot"), ("Shadow, canary", "compare with the", "current context"),
             ("Promote", "new hashed", "snapshot")]
    for i, (t, s1, s2) in enumerate(steps):
        x = 60 + i * 218
        b += rect(x, 442, 192, 80, fill="#FFFFFF", stroke=LINE, rx=12)
        b += text(x + 16, 468, t, size=15, weight=700, fill=BLUE)
        b += text(x + 16, 489, s1, size=12.5, fill=MUTED)
        b += text(x + 16, 506, s2, size=12.5, fill=MUTED)
        if i < 4:
            b += arrow(x + 194, 482, x + 216, 482, color=BLUE, marker="arrB", sw=1.8)
    b += path("M 1028 446 L 1028 386 L 185 386 L 185 372", color=BLUE, marker="arrB", sw=1.8, dash="6 5")
    b += rect(460, 376, 320, 22, fill=BG, stroke=BG, rx=6)
    b += text(620, 392, "a context refresh is a gated, reversible release", size=12.5, weight=600, fill=BLUE, anchor="middle")
    return svg(W, H, b, "Production architecture for tabular foundation models")


def decision_flow():
    W, H = 1200, 520
    b = heading(40, 52, "Which model should I start with?", "A starting heuristic. Your validation split, latency budget and license constraints decide.")
    # root
    b += rect(470, 92, 260, 60, fill=SLATE_BG, stroke=FAINT, rx=14)
    b += text(600, 128, "How many training rows?", size=16, weight=700, anchor="middle")
    opts = [(60, "up to ~100K", "Try a TFM first", ["TabPFN-3.5 · TabICLv2 · Mitra-v2", "with a GBDT as sanity baseline"], BLUE, BLUE_BG),
            (440, "100K – 1M", "Run both, side by side", ["scale-ready TFM on GPU", "vs. tuned GBDT"], TEAL, TEAL_BG),
            (820, "> 1M or < 1 ms", "Start with a GBDT", ["LightGBM · XGBoost · CatBoost", "or a TFM-distilled student"], AMBER, AMBER_BG)]
    for x, edge, title, body, acc, bg in opts:
        b += path(f"M 600 152 C 600 180, {x + 160} 170, {x + 160} 206", color=FAINT, marker="arr", sw=1.8)
        p, w = pill(x + 160 - 55, 168, edge, "#FFFFFF", MUTED, size=12, h=22)
        b += p
        b += box(x, 210, 320, 110, title, body, accent=acc, bg=bg, tsize=17, bsize=14, gap=22)
        b += arrow(x + 160, 324, x + 160, 356, color=FAINT, sw=1.8)
    b += rect(60, 360, 1080, 64, fill="#FFFFFF", stroke=FAINT, rx=14)
    b += text(600, 388, "Does it beat the baseline on YOUR split (time / group aware)", size=16, weight=700, anchor="middle")
    b += text(600, 410, "by more than the fold-to-fold variation?", size=16, weight=700, anchor="middle")
    b += rect(60, 440, 520, 56, fill=TEAL_BG, stroke=TEAL, rx=14)
    b += text(80, 474, "Yes: check latency, cost and license; serve with a cached context", size=14.5, weight=600, fill=TEAL)
    b += rect(620, 440, 520, 56, fill=ROSE_BG, stroke=ROSE, rx=14)
    b += text(640, 474, "No: ship the simpler model, or distil / ensemble", size=14.5, weight=600, fill=ROSE)
    return svg(W, H, b, "Decision flow for choosing a tabular model")


DIAGRAMS = {
    "banner": banner, "roadmap": roadmap, "icl_vs_classic": icl_vs_classic, "pfn_pipeline": pfn_pipeline,
    "two_way_attention": two_way_attention, "timeline": timeline, "scale_toolbox": scale_toolbox,
    "production_architecture": production_architecture, "decision_flow": decision_flow,
}

if __name__ == "__main__":
    for name, fn in DIAGRAMS.items():
        (OUT / f"{name}.svg").write_text(fn(), encoding="utf-8")
        print("wrote", OUT / f"{name}.svg")
