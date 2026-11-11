"""Overview figure of the JMLR paper, one row of four panels with straight arrows (version 3).
Run: python3 make_overview3.py ; export: /opt/homebrew/bin/drawio -x -f pdf --crop -o ../fig_overview_jmlr.pdf fig_overview_jmlr.drawio
Numbers are copied from results_macros.tex of the paper."""
import re
from drawio_lib import *

GREENF, T_GREEN = "#2E8B57", "#E3F4E8"
d = Diagram("overview")
WP, HP, GAP = 372, 770, 64
FS, FM, FL = 14, 16, 20

def shift(i0, dx, dy):
    def fx(m): return '%s x="%s" y="%s"' % (m.group(1), float(m.group(2)) + dx, float(m.group(3)) + dy)
    for k in range(i0, len(d.cells)):
        d.cells[k] = re.sub(r'(<mxGeometry|<mxPoint) x="([-\d.]+)" y="([-\d.]+)"', fx, d.cells[k])

def txt(x, y, w, h, t, size=FS, **k): return d.text(x, y, w, h, t, size=size, **k)
def card(x, y, w, h, t, stroke, bold=False, size=FS, fill="#FFFFFF"):
    return d.box(x, y, w, h, t, fill=fill, stroke=stroke, size=size, style="fontStyle=1;" if bold else "")
def hline(x1, x2, y, **k): return d.line(x1, y, x2, y, arrow=True, **k)
W = WP - 28

def head(letter, title, fill, stroke):
    d.panel(0, 0, WP, HP, "%s. %s" % (letter, title), fill, stroke, size=FL)
    d.badge(WP - 58, 10, "NEW")

def panel_a():
    head("A", "Exact labels, no humans", T_BLUE, BLUE)
    txt(14, 44, 220, 24, "Synthetic problems", FM, style="fontStyle=1;")
    b = d.node(210, 70, "b", fill=T_GREY, stroke=GREY, d=40, size=FM)
    s1 = d.box(14, 128, 84, 52, "Exact solver", size=FS)
    a = d.node(124, 134, "a", fill=T_GREY, stroke=GREY, d=40, size=FM)
    c = d.node(210, 134, "c", fill=T_ORANGE, stroke=ORANGE, d=40, size=FM)
    y = d.node(296, 134, "y", fill=T_ORANGE, stroke=ORANGE, d=40, size=FM)
    d.edge(s1, a, orth=True); d.edge(a, c, orth=True); d.edge(b, c, orth=True); d.edge(c, y, orth=True)
    txt(14, 190, W, 44, "Graph G*: the true value of every step. Orange nodes are needed for the answer.", FS)
    d.line(14, 246, WP - 14, 246, color=BLUE, sw=1, dashed=True)
    txt(14, 252, W, 24, "Real maths word problems", FM, style="fontStyle=1;")
    d.box(14, 282, W, 58, "Question: Tom buys 4 boxes of 12 pens and gives away 9. How many are left?", fill="#FFFFFF", size=13)
    for k, (t, f, s_) in enumerate([("1  4 x 12 = 48", T_AQUA, AQUA), ("2  48 - 9 = 39", T_AQUA, AQUA), ("3  39 / 4 = 9", T_RED, RED)]):
        d.box(14, 350 + k * 36, 190, 30, t, fill=f, stroke=s_, size=13)
    txt(212, 386, 140, 30, "first failing line", 13, color=RED)
    txt(14, 460, W, 24, "The model writes a numbered ledger.", FS)
    card(14, 492, W, 78, "A free checker tests the arithmetic, the source of every number and the order of the lines.", YELLOW, fill=T_YELLOW)
    card(14, 582, W, 74, "Every label comes from a program. No human and no second model is used.", BLUE, bold=True, size=FM)
    card(14, 668, W, 90, "Also new: a benchmark of 504,000 exact-graph problems and GraphWord, 37,800 word problems.", BLUE)

def panel_b():
    head("B", "See failure early", T_YELLOW, YELLOW)
    for k, hh in enumerate([60, 36, 72, 48, 66, 30]):
        d.rect(18 + k * 16, 130 - hh * 0.9, 11, hh * 0.9, ORANGE, "#1A1A1A")
    txt(10, 136, 110, 42, "Hidden states of the model", 12, align="center")
    hline(112, 140, 94)
    d.box(140, 58, 90, 72, "Linear probe", fill="#FFFFFF", size=FS)
    hline(230, 252, 94)
    d.box(252, 52, 104, 84, "Wrong value in the next 3 lines?", fill=T_RED, stroke=RED, size=13)
    txt(14, 196, W, 24, "Area under the curve on held-out lines", FM, style="fontStyle=1;")
    items = [("Hidden-state probe", 0.64, 0.76, ORANGE), ("Trained 7B reward model", 0.46, 0.57, GREY)]
    x0, y0, pw = 176, 242, 100
    for k, (lab, lo, hi, col) in enumerate(items):
        yy = y0 + k * 44
        txt(4, yy - 8, 168, 40, lab, 13, align="right")
        d.rect(x0, yy, pw, 22, "#F4F4F4"); d.rect(x0 + pw * lo, yy, pw * (hi - lo), 22, col)
        txt(x0 + pw + 4, yy - 3, 90, 28, "%.2f to %.2f" % (lo, hi), 12)
    cx = x0 + pw * 0.5
    d.line(cx, y0 - 10, cx, y0 + 76, dashed=True); txt(cx - 30, y0 + 78, 60, 20, "chance", 12, align="center")
    card(14, 356, W, 100, "The probe beats token confidence for most models. It beats a trained 7B reward model on all five models that have both runs.", YELLOW)
    card(14, 470, W, 100, "Limit: the monitor does not travel to new task families. 50 to 100 labelled problems are enough to train a new one.", YELLOW)
    card(14, 584, W, 74, "With an honest threshold the warning is rare but clean.", YELLOW)

def panel_c():
    head("C", "Where to go back", T_GREEN, GREENF)
    txt(14, 44, W, 24, "A failing ledger of five lines. Write again from one line.", 13)
    bx = 130
    for k in range(1, 6):
        yy = 80 + (k - 1) * 38
        f, s_ = (T_RED, RED) if k == 5 else (T_AQUA, AQUA)
        d.box(14, yy, 104, 30, "line %d%s" % (k, " fails" if k == 5 else ""), fill=f, stroke=s_, size=13)
    d.rect(bx, 80 + 4 * 38 + 5, 120 * 0.06 / 0.2, 20, RED)
    txt(bx + 120 * 0.06 / 0.2 + 6, 80 + 4 * 38 + 1, 200, 28, "0.06 failing line", 13)
    d.rect(bx, 80 + 1 * 38 + 5, 120 * 0.13 / 0.2, 20, GREENF)
    txt(bx + 120 * 0.13 / 0.2 + 6, 80 + 1 * 38 + 1, 160, 28, "0.13 three lines earlier", 13)
    txt(14, 276, W, 44, "Bars: chance that writing again from the line fixes the answer (Qwen3-4B, true rates).", 12, color="#555555")
    card(14, 330, W, 100, "Exhaustive ground truth: the model writes again from every earlier line of every failing ledger. 523 to 600 ledgers for each of six models.", GREENF)
    card(14, 444, W, 82, "The best line is often an earlier line than the failing one (five of six models).", GREENF, bold=True, size=FM)
    card(14, 540, W, 94, "A hint helps a go-back for five of six models. Qwen3-8B: 0.10 without a hint, 0.23 with one.", GREENF)
    card(14, 648, W, 100, "Reverse-order probability rollback loses to a restart. An oracle line gains 6 points.", GREENF)

def panel_d():
    head("D", "Choose and verify", T_VIOLET, VIOLET)
    p1 = d.box(14, 56, 100, 56, "Plain answer", fill="#FFFFFF", size=13)
    p2 = d.box(14, 128, 100, 56, "Ledger as a verifier", fill=T_YELLOW, stroke=YELLOW, size=13)
    ck = d.box(150, 82, 92, 76, "Checker passes?", fill="#FFFFFF", size=13)
    ok = d.box(276, 56, 80, 50, "Verified", fill=T_AQUA, stroke=AQUA, size=FS, style="fontStyle=1;")
    no = d.box(276, 134, 80, 50, "Not backed", fill=T_GREY, stroke=GREY, size=13)
    d.edge(p1, ck, orth=True); d.edge(p2, ck, orth=True); d.edge(ck, ok, orth=True); d.edge(ck, no, orth=True)
    txt(14, 204, W, 24, "Accuracy on GSM8K (Qwen3-4B)", FM, style="fontStyle=1;")
    for k, (lab, v_, col) in enumerate([("Plain CoT", 0.92, GREY), ("Ledger answer", 0.79, YELLOW), ("Self-consistency", 0.93, VIOLET)]):
        yy = 242 + k * 34
        txt(4, yy - 5, 130, 28, lab, 13, align="right")
        d.rect(140, yy, 160 * v_ * 0.86, 20, col)
        txt(140 + 160 * v_ * 0.86 + 4, yy - 4, 60, 28, "%.2f" % v_, 12)
    card(14, 356, W, 66, "A backed answer is right 0.90 to 1.00 of the time.", VIOLET, bold=True, size=FM)
    card(14, 436, W, 108, "Repair, ledger voting, reverse search and check, hint and restart (30 runs) never beat plain self-consistency in accuracy.", VIOLET)
    card(14, 558, W, 74, "A trained reward model judges finished answers better (0.88 to 0.95 against 0.64 to 0.81).", VIOLET, size=13)
    card(14, 646, W, 106, "Audit of the study itself: seven measurement problems corrected, four earlier claims withdrawn.", ORANGE, bold=True, size=FS, fill=T_ORANGE)

for k, fn in enumerate([panel_a, panel_b, panel_c, panel_d]):
    i0 = len(d.cells); fn(); shift(i0, k * (WP + GAP), 0)
for k in range(3):
    x1 = k * (WP + GAP) + WP + 6; x2 = x1 + GAP - 12
    d.line(x1, HP / 2, x2, HP / 2, color="#8C8C8C", sw=5, arrow=True)

LY = HP + 24
items = [("labels and data", T_BLUE, BLUE), ("monitor and checker", T_YELLOW, YELLOW), ("repair", T_GREEN, GREENF),
         ("selection and verification", T_VIOLET, VIOLET), ("wrong step", T_RED, RED), ("needed value or audit", T_ORANGE, ORANGE)]
x = 0
for lab, f, s_ in items:
    d.rect(x, LY, 20, 20, f, s_); txt(x + 26, LY - 3, 260, 26, lab, 15)
    x += 56 + 9 * len(lab)
d.badge(x + 10, LY - 1, "NEW"); txt(x + 62, LY - 3, 300, 26, "first shown in this study", 15)
d.save("fig_overview_jmlr.drawio")
print("ok")
