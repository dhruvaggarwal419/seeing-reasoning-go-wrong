"""Overview figure of the JMLR paper, 2 x 2 layout (version 2).
Run: python3 make_overview2.py ; export: /opt/homebrew/bin/drawio -x -f pdf --crop -o ../fig_overview_jmlr.pdf fig_overview_jmlr.drawio
Numbers are copied from results_macros.tex of the paper."""
import re
from drawio_lib import *

SERIF = "fontFamily=Times New Roman;"
GREENF, T_GREEN = "#2E8B57", "#E3F4E8"
d = Diagram("overview")
WP, HP, GAP = 470, 672, 56
FS, FM, FL = 14, 16, 19   # small, medium, large font

def shift(i0, dx, dy):
    def fx(m): return '%s x="%s" y="%s"' % (m.group(1), float(m.group(2)) + dx, float(m.group(3)) + dy)
    for k in range(i0, len(d.cells)):
        d.cells[k] = re.sub(r'(<mxGeometry|<mxPoint) x="([-\d.]+)" y="([-\d.]+)"', fx, d.cells[k])

def txt(x, y, w, h, t, size=FS, **k): return d.text(x, y, w, h, t, size=size, **k)
def card(x, y, w, h, t, stroke, bold=False, size=FS, fill="#FFFFFF"):
    return d.box(x, y, w, h, t, fill=fill, stroke=stroke, size=size, style="fontStyle=1;" if bold else "")

# ---------------------------------------------------------------- panel A
def panel_a():
    d.panel(0, 0, WP, HP, "A. Exact labels without humans", T_BLUE, BLUE, size=FL)
    d.badge(WP - 60, 10, "NEW")
    txt(14, 44, WP - 28, 24, "Synthetic problems with a known answer", FM, style="fontStyle=1;")
    s1 = d.box(14, 76, 110, 56, "Exact solver", fill="#FFFFFF", size=FM)
    nodes = [(190, 74, "a", False), (190, 126, "b", False), (258, 98, "c", True), (326, 98, "y", True)]
    ids = [d.node(x, y, l, fill=(T_ORANGE if n else T_GREY), stroke=(ORANGE if n else GREY), d=38, size=FM) for x, y, l, n in nodes]
    d.edge(s1, ids[0]); d.edge(ids[0], ids[2]); d.edge(ids[1], ids[2]); d.edge(ids[2], ids[3])
    txt(14, 172, WP - 28, 40, "Graph G*: the true value of every step. Orange nodes are needed for the answer.", FS)
    j0 = len(d.cells)
    d.line(14, 192, WP - 14, 192, color=BLUE, sw=1, dashed=True)
    txt(14, 200, WP - 28, 24, "Real maths word problems", FM, style="fontStyle=1;")
    d.box(14, 230, 200, 64, "Question: Tom buys 4 boxes of 12 pens and gives away 9. How many are left?", fill="#FFFFFF", size=13)
    for k, (t, f, s_) in enumerate([("1  4 x 12 = 48", T_AQUA, AQUA), ("2  48 - 9 = 39", T_AQUA, AQUA), ("3  39 / 4 = 9", T_RED, RED)]):
        d.box(236, 230 + k * 36, 150, 30, t, fill=f, stroke=s_, size=13)
    d.text(390, 262, 74, 40, "first failing line", size=12, color=RED)
    txt(14, 326, 210, 50, "The model writes a numbered ledger.", FS)
    card(14, 384, WP - 28, 64, "A free checker tests the arithmetic, the source of every number and the order of the lines.", YELLOW, size=FS, fill=T_YELLOW)
    card(14, 462, WP - 28, 60, "Every label comes from a program. No human and no second model is used.", BLUE, bold=True, size=FM)
    card(14, 534, WP - 28, 90, "Also new: a benchmark of 504,000 exact-graph problems and GraphWord, 37,800 word problems built from exact graphs.", BLUE, size=FS)
    shift(j0, 0, 34)

# ---------------------------------------------------------------- panel B
def panel_b():
    d.panel(0, 0, WP, HP, "B. See a failure before it is written", T_YELLOW, YELLOW, size=FL)
    d.badge(WP - 60, 10, "NEW")
    for k, hh in enumerate([60, 36, 72, 48, 66, 30]):
        d.rect(24 + k * 17, 130 - hh * 0.9, 12, hh * 0.9, ORANGE, "#1A1A1A")
    txt(14, 138, 130, 40, "Hidden states of the model", 13, align="center")
    d.line(122, 100, 160, 100, arrow=True)
    d.box(160, 62, 110, 76, "Linear probe", fill="#FFFFFF", size=FM)
    d.line(270, 100, 304, 100, arrow=True)
    d.box(304, 62, 150, 76, "Wrong value in the next 3 lines?", fill=T_RED, stroke=RED, size=FS)
    txt(14, 192, WP - 28, 24, "Area under the curve on held-out lines", FM, style="fontStyle=1;")
    items = [("Hidden-state probe", 0.64, 0.76, ORANGE), ("Trained 7B reward model", 0.46, 0.57, GREY)]
    x0, y0, pw = 212, 232, 150
    for k, (lab, lo, hi, col) in enumerate(items):
        yy = y0 + k * 40
        txt(8, yy - 4, 198, 28, lab, FS, align="right")
        d.rect(x0, yy, pw, 22, "#F4F4F4")
        d.rect(x0 + pw * lo, yy, pw * (hi - lo), 22, col)
        txt(x0 + pw + 6, yy - 3, 96, 28, "%.2f to %.2f" % (lo, hi), 13)
    cx = x0 + pw * 0.5
    d.line(cx, y0 - 10, cx, y0 + 76, dashed=True)
    txt(cx - 30, y0 + 78, 60, 20, "chance", 12, align="center")
    card(14, 344, WP - 28, 82, "The probe beats token confidence for most models. It beats a trained 7B reward model on all five models that have both runs.", YELLOW, size=FS)
    card(14, 440, WP - 28, 82, "Limit: the monitor does not travel to new task families. 50 to 100 labelled problems are enough to train a new one.", YELLOW, size=FS)
    card(14, 536, WP - 28, 60, "With an honest threshold the warning is rare but clean.", YELLOW, size=FS)

# ---------------------------------------------------------------- panel C
def panel_c():
    d.panel(0, 0, WP, HP, "C. Where to go back after a failure", T_GREEN, GREENF, size=FL)
    d.badge(WP - 60, 10, "NEW")
    txt(14, 44, WP - 28, 24, "A failing ledger of five lines. Write again from one line.", FS)
    bx = 140
    for k in range(1, 6):
        yy = 80 + (k - 1) * 36
        f, s_ = (T_RED, RED) if k == 5 else (T_AQUA, AQUA)
        d.box(14, yy, 112, 28, "line %d%s" % (k, " fails" if k == 5 else ""), fill=f, stroke=s_, size=13)
    d.rect(bx, 80 + 4 * 36 + 4, 150 * 0.06 / 0.2, 20, RED)
    txt(bx + 150 * 0.06 / 0.2 + 6, 80 + 4 * 36, 260, 28, "0.06 at the failing line", FS)
    d.rect(bx, 80 + 1 * 36 + 4, 150 * 0.13 / 0.2, 20, GREENF)
    txt(bx + 150 * 0.13 / 0.2 + 6, 80 + 1 * 36, 220, 28, "0.13 three lines earlier", FS)
    txt(14, 264, WP - 28, 40, "Bars: chance that writing again from the line fixes the answer (Qwen3-4B, true rates).", 12, color="#555555")
    card(14, 314, WP - 28, 72, "Exhaustive ground truth: the model writes again from every earlier line of every failing ledger. 523 to 600 ledgers for each of six models.", GREENF, size=FS)
    card(14, 400, WP - 28, 64, "The best line is often an earlier line than the failing one (five of six models).", GREENF, bold=True, size=FM)
    card(14, 478, WP - 28, 64, "A hint helps a go-back for five of six models. Qwen3-8B: 0.10 without a hint, 0.23 with one.", GREENF, size=FS)
    card(14, 556, WP - 28, 64, "Reverse-order probability rollback loses to a restart. An oracle line gains 6 points.", GREENF, size=FS)

# ---------------------------------------------------------------- panel D
def panel_d():
    d.panel(0, 0, WP, HP, "D. Choose and verify the answer", T_VIOLET, VIOLET, size=FL)
    d.badge(WP - 60, 10, "NEW")
    d.box(14, 58, 124, 58, "Plain answer (free CoT)", fill="#FFFFFF", size=FS)
    d.box(14, 130, 124, 58, "Ledger used only as a verifier", fill=T_YELLOW, stroke=YELLOW, size=FS)
    d.box(178, 82, 120, 84, "Checker passes?", fill="#FFFFFF", size=FM)
    d.line(138, 87, 178, 112, arrow=True); d.line(138, 159, 178, 136, arrow=True)
    d.box(340, 58, 116, 52, "Verified", fill=T_AQUA, stroke=AQUA, size=FM, style="fontStyle=1;")
    d.box(340, 130, 116, 52, "Not backed", fill=T_GREY, stroke=GREY, size=FS)
    d.line(298, 110, 340, 84, arrow=True); d.line(298, 138, 340, 156, arrow=True)
    txt(14, 206, WP - 28, 24, "Accuracy on GSM8K (Qwen3-4B)", FM, style="fontStyle=1;")
    for k, (lab, v_, col) in enumerate([("Plain CoT", 0.92, GREY), ("Ledger answer", 0.79, YELLOW), ("Self-consistency", 0.93, VIOLET)]):
        yy = 240 + k * 32
        txt(8, yy - 4, 160, 26, lab, FS, align="right")
        d.rect(176, yy, 200 * v_, 20, col)
        txt(176 + 200 * v_ + 6, yy - 4, 60, 26, "%.2f" % v_, 13)
    card(14, 344, WP - 28, 60, "A backed answer is right 0.90 to 1.00 of the time.", VIOLET, bold=True, size=FM)
    card(14, 418, WP - 28, 82, "Repair, ledger voting, reverse search and check, hint and restart (30 runs) never beat plain self-consistency in accuracy.", VIOLET, size=FS)
    card(14, 514, WP - 28, 50, "A trained reward model judges finished answers better (0.88 to 0.95 against 0.64 to 0.81).", VIOLET, size=13)
    card(14, 574, WP - 28, 56, "Audit of the study itself: seven measurement problems corrected, four earlier claims withdrawn.", ORANGE, bold=True, size=13, fill=T_ORANGE)

for (fn, dx, dy) in [(panel_a, 0, 0), (panel_b, WP + GAP, 0), (panel_c, 0, HP + GAP), (panel_d, WP + GAP, HP + GAP)]:
    i0 = len(d.cells); fn(); shift(i0, dx, dy)

# flow arrows between panels
mid = HP / 2
d.bigarrow(WP + 4, mid - 22, GAP - 8, 44, "#BBBBBB")
d.bigarrow(WP + 4, HP + GAP + mid - 22, GAP - 8, 44, "#BBBBBB")
# B -> C elbow: down from B bottom, left across the gap, down into C
bx_ = WP + GAP + WP / 2
d.line(bx_, HP + 2, bx_, HP + GAP / 2, color="#999999", sw=3)
d.line(bx_, HP + GAP / 2, WP / 2, HP + GAP / 2, color="#999999", sw=3)
d.line(WP / 2, HP + GAP / 2, WP / 2, HP + GAP - 2, color="#999999", sw=3, arrow=True)

# legend
LY = 2 * HP + GAP + 24
items = [("labels and data", T_BLUE, BLUE), ("monitor and checker", T_YELLOW, YELLOW), ("repair", T_GREEN, GREENF),
         ("selection and verification", T_VIOLET, VIOLET), ("wrong step", T_RED, RED), ("needed value or audit", T_ORANGE, ORANGE)]
x = 0
for lab, f, s_ in items:
    d.rect(x, LY, 20, 20, f, s_); txt(x + 26, LY - 3, 230, 26, lab, 14)
    x += 36 + 8 * len(lab)
d.badge(x + 10, LY - 1, "NEW"); txt(x + 62, LY - 3, 260, 26, "first shown in this study", 14)
d.save("fig_overview_jmlr.drawio")
print("ok")
