"""Overview figure of the JMLR paper, 2x2 panels read A to D (version 4).
Run: python3 make_overview3.py ; export: /opt/homebrew/bin/drawio -x -f pdf --crop -o ../fig_overview_jmlr.pdf fig_overview_jmlr.drawio
Numbers are copied from results_macros.tex of the paper."""
import re
from drawio_lib import *

GREENF, T_GREEN = "#2E8B57", "#E3F4E8"
d = Diagram("overview")
WP, HP, GAP = 470, 725, 56
FS, FM, FL = 17, 19, 23

def shift(i0, dx, dy):
    def fx(m): return '%s x="%s" y="%s"' % (m.group(1), float(m.group(2)) + dx, float(m.group(3)) + dy)
    for k in range(i0, len(d.cells)):
        d.cells[k] = re.sub(r'(<mxGeometry|<mxPoint) x="([-\d.]+)" y="([-\d.]+)"', fx, d.cells[k])

def txt(x, y, w, h, t, size=FS, **k): return d.text(x, y, w, h, t, size=size, **k)
def card(x, y, w, h, t, stroke, bold=False, size=FS, fill="#FFFFFF"):
    return d.box(x, y, w, h, t, fill=fill, stroke=stroke, size=size, style="fontStyle=1;" if bold else "")
def hline(x1, x2, y, **k): return d.line(x1, y, x2, y, arrow=True, **k)
W = WP - 28
import math
def stack(y, items, gap=10):
    for it in items:
        t, stroke = it[0], it[1]
        kw = it[2] if len(it) > 2 else {}
        sz = kw.get("size", FS)
        lines = max(1, math.ceil(len(t) * 0.53 * sz / (W - 16)))
        h = int(lines * sz * 1.28 + 22)
        card(14, y, W, h, t, stroke, **kw)
        y += h + gap
    return y

def head(letter, title, fill, stroke):
    d.panel(0, 0, WP, HP, "%s. %s" % (letter, title), fill, stroke, size=FL)
    d.badge(WP - 58, 10, "NEW")

def panel_a():
    head("A", "Exact labels, no humans", T_BLUE, BLUE)
    txt(14, 50, 300, 26, "Synthetic problems", FM, style="fontStyle=1;")
    b = d.node(270, 78, "b", fill=T_GREY, stroke=GREY, d=46, size=FM)
    s1 = d.box(14, 140, 110, 56, "Exact solver", size=FS)
    a = d.node(160, 146, "a", fill=T_GREY, stroke=GREY, d=46, size=FM)
    c = d.node(270, 146, "c", fill=T_ORANGE, stroke=ORANGE, d=46, size=FM)
    y = d.node(380, 146, "y", fill=T_ORANGE, stroke=ORANGE, d=46, size=FM)
    d.edge(s1, a, orth=True); d.edge(a, c, orth=True); d.edge(b, c, orth=True); d.edge(c, y, orth=True)
    txt(14, 202, W, 50, "Graph G*: the true value of every step. Orange nodes are needed for the answer.", FS)
    d.line(14, 262, WP - 14, 262, color=BLUE, sw=1, dashed=True)
    txt(14, 268, W, 26, "Real maths word problems", FM, style="fontStyle=1;")
    d.box(14, 298, W, 60, "Question: Tom buys 4 boxes of 12 pens and gives away 9. How many are left?", fill="#FFFFFF", size=15)
    for k, (t, f, s_) in enumerate([("1  4 x 12 = 48", T_AQUA, AQUA), ("2  48 - 9 = 39", T_AQUA, AQUA), ("3  39 / 4 = 9", T_RED, RED)]):
        d.box(14, 366 + k * 36, 230, 30, t, fill=f, stroke=s_, size=15)
    txt(254, 438, 190, 30, "first failing line", 15, color=RED)
    txt(14, 474, W, 26, "The model writes a numbered ledger.", FS)
    stack(506, [("A free checker tests the arithmetic, the source of every number and the order of the lines.", YELLOW, dict(fill=T_YELLOW)),
                ("Every label comes from a program. No human and no second model is used.", BLUE, dict(bold=True, size=FM))])

def panel_b():
    head("B", "See failure early", T_YELLOW, YELLOW)
    for k, hh in enumerate([60, 36, 72, 48, 66, 30]):
        d.rect(24 + k * 18, 140 - hh * 0.9, 12, hh * 0.9, ORANGE, "#1A1A1A")
    txt(10, 146, 140, 44, "Hidden states of the model", 14, align="center")
    hline(138, 170, 104)
    d.box(170, 66, 110, 76, "Linear probe", fill="#FFFFFF", size=FS)
    hline(280, 306, 104)
    d.box(306, 58, 138, 92, "Wrong value in the next 3 lines?", fill=T_RED, stroke=RED, size=15)
    txt(14, 206, W, 26, "Area under the curve on held-out lines", FM, style="fontStyle=1;")
    items = [("Hidden-state probe", 0.64, 0.76, ORANGE), ("Trained 7B reward model", 0.46, 0.57, GREY)]
    x0, y0, pw = 230, 256, 130
    for k, (lab, lo, hi, col) in enumerate(items):
        yy = y0 + k * 48
        txt(4, yy - 8, 218, 40, lab, 15, align="right")
        d.rect(x0, yy, pw, 24, "#F4F4F4"); d.rect(x0 + pw * lo, yy, pw * (hi - lo), 24, col)
        txt(x0 + pw + 6, yy - 3, 90, 28, "%.2f to %.2f" % (lo, hi), 14)
    cx = x0 + pw * 0.5
    d.line(cx, y0 - 10, cx, y0 + 82, dashed=True); txt(cx - 30, y0 + 84, 60, 20, "chance", 14, align="center")
    stack(376, [("The probe beats token confidence for most models. It beats a trained 7B reward model on all five models that have both runs.", YELLOW),
                ("Limit: the monitor does not travel to new task families. 50 to 100 labelled problems are enough to train a new one.", YELLOW),
                ("With an honest threshold the warning is rare but clean.", YELLOW)])

def panel_c():
    head("C", "Where to go back", T_GREEN, GREENF)
    txt(14, 50, W, 26, "A failing ledger of five lines. Write again from one line.", 15)
    bx = 150
    for k in range(1, 6):
        yy = 86 + (k - 1) * 40
        f, s_ = (T_RED, RED) if k == 5 else (T_AQUA, AQUA)
        d.box(14, yy, 124, 32, "line %d%s" % (k, " fails" if k == 5 else ""), fill=f, stroke=s_, size=15)
    d.rect(bx, 86 + 4 * 40 + 5, 140 * 0.06 / 0.2, 22, RED)
    txt(bx + 140 * 0.06 / 0.2 + 6, 86 + 4 * 40 + 1, 260, 30, "0.06 failing line", 15)
    d.rect(bx, 86 + 1 * 40 + 5, 140 * 0.13 / 0.2, 22, GREENF)
    txt(bx + 140 * 0.13 / 0.2 + 6, 86 + 1 * 40 + 1, 220, 30, "0.13 three lines earlier", 15)
    txt(14, 290, W, 46, "Bars: chance that writing again from the line fixes the answer (Qwen3-4B, true rates).", 14, color="#555555")
    stack(346, [("Exhaustive ground truth: the model writes again from every earlier line of every failing ledger (523 to 600 ledgers for each of six models).", GREENF),
                ("The best line is often an earlier line than the failing one (five of six models).", GREENF, dict(bold=True, size=FM)),
                ("A hint helps a go-back for five of six models. Qwen3-8B: 0.10 without a hint, 0.23 with one.", GREENF),
                ("Reverse-order probability rollback loses to a restart. An oracle line gains 6 points.", GREENF)])

def panel_d():
    head("D", "Choose and verify", T_VIOLET, VIOLET)
    p1 = d.box(14, 60, 124, 58, "Plain answer", fill="#FFFFFF", size=15)
    p2 = d.box(14, 134, 124, 58, "Ledger as a verifier", fill=T_YELLOW, stroke=YELLOW, size=15)
    ck = d.box(190, 84, 112, 80, "Checker passes?", fill="#FFFFFF", size=15)
    ok = d.box(350, 56, 96, 52, "Verified", fill=T_AQUA, stroke=AQUA, size=FS, style="fontStyle=1;")
    no = d.box(350, 140, 96, 52, "Not backed", fill=T_GREY, stroke=GREY, size=15)
    d.edge(p1, ck, orth=True); d.edge(p2, ck, orth=True); d.edge(ck, ok, orth=True); d.edge(ck, no, orth=True)
    txt(14, 210, W, 26, "Accuracy on GSM8K (Qwen3-4B)", FM, style="fontStyle=1;")
    for k, (lab, v_, col) in enumerate([("Plain CoT", 0.92, GREY), ("Ledger answer", 0.79, YELLOW), ("Self-consistency", 0.93, VIOLET)]):
        yy = 250 + k * 36
        txt(4, yy - 5, 170, 30, lab, 15, align="right")
        d.rect(182, yy, 200 * v_ * 0.9, 22, col)
        txt(182 + 200 * v_ * 0.9 + 4, yy - 4, 60, 30, "%.2f" % v_, 14)
    stack(366, [("A backed answer is right 0.90 to 1.00 of the time.", VIOLET, dict(bold=True, size=FM)),
                ("Repair, ledger voting, reverse search and check, hint and restart (30 runs) never beat plain self-consistency in accuracy.", VIOLET),
                ("A trained reward model judges finished answers better (0.88 to 0.95 against 0.64 to 0.81).", VIOLET),
                ("Audit of the study itself: seven measurement problems corrected, four earlier claims withdrawn.", ORANGE, dict(bold=True, fill=T_ORANGE))])

GY = HP + GAP
for k, fn in enumerate([panel_a, panel_b, panel_c, panel_d]):
    i0 = len(d.cells); fn(); shift(i0, (k % 2) * (WP + GAP), (k // 2) * GY)
AY = HP / 2; 
d.line(WP + 6, AY, WP + GAP - 6, AY, color="#8C8C8C", sw=5, arrow=True)
d.line(WP + GAP + WP / 2, HP + 4, WP + GAP + WP / 2, HP + GAP / 2, color="#8C8C8C", sw=5)
d.line(WP + GAP + WP / 2, HP + GAP / 2, WP / 2, HP + GAP / 2, color="#8C8C8C", sw=5)
d.line(WP / 2, HP + GAP / 2, WP / 2, GY - 4, color="#8C8C8C", sw=5, arrow=True)
d.line(WP + 6, GY + AY, WP + GAP - 6, GY + AY, color="#8C8C8C", sw=5, arrow=True)

LY = 2 * HP + GAP + 30
items = [("labels and data", T_BLUE, BLUE), ("monitor and checker", T_YELLOW, YELLOW), ("repair", T_GREEN, GREENF),
         ("selection and verification", T_VIOLET, VIOLET), ("wrong step", T_RED, RED), ("needed value or audit", T_ORANGE, ORANGE)]
x = 0
for lab, f, s_ in items:
    d.rect(x, LY, 22, 22, f, s_); txt(x + 28, LY - 3, 300, 28, lab, 16)
    x += 62 + 9.2 * len(lab)
d.badge(x + 8, LY, "NEW"); txt(x + 60, LY - 3, 330, 28, "first shown in this study", 16)
d.save("fig_overview_jmlr.drawio")
print("ok")
