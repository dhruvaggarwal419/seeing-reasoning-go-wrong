"""Builds the overview figure of the JMLR paper as a draw.io source.
Run: python3 make_overview.py  ->  fig_overview_jmlr.drawio
Export: /opt/homebrew/bin/drawio -x -f pdf --crop -o ../fig_overview_jmlr.pdf fig_overview_jmlr.drawio
Numbers are copied from results_macros.tex of the paper."""
from drawio_lib import *

SERIF = "fontFamily=Times New Roman;"
GREENF, T_GREEN = "#2E8B57", "#E3F4E8"
d = Diagram("overview")

def title(x, y, w, text, color):
    d.text(x, y, w, 30, text, size=17, align="left", style="fontStyle=1;" + SERIF.replace("fontFamily", "fontFamily"), color=color)

H = 556
# ---------------- input visual (left)
d.text(0, 20, 190, 26, "Input: one reasoning task", size=14, align="center", style="fontStyle=1;")
d.box(0, 52, 190, 70, "Question: Tom buys 4 boxes of 12 pens and gives away 9 pens. How many are left?", fill="#FFFFFF", size=11)
lines = [("1  4 x 12 = 48", T_AQUA, AQUA), ("2  48 - 9 = 39", T_AQUA, AQUA), ("3  39 / 4 = 9", T_RED, RED), ("Answer: 9", T_RED, RED)]
d.text(0, 130, 190, 22, "Chain of thought (ledger)", size=12, align="center")
for k, (t, f, s) in enumerate(lines):
    d.box(10, 156 + k * 36, 170, 30, t, fill=f, stroke=s, size=12)
d.text(0, 304, 190, 36, "Line 3 is the first wrong line. The answer is wrong.", size=11, align="center", color=RED)

# arrow from input to panel A
d.bigarrow(198, 200, 36, 40, "#BBBBBB")

# ---------------- panel A: exact labels
XA, WA = 240, 330
d.panel(XA, 0, WA, H, "A. Exact labels, no human", T_BLUE, BLUE)
d.badge(XA + WA - 60, 8, "NEW")
d.text(XA + 12, 40, WA - 24, 24, "Synthetic problems", size=13, align="left", style="fontStyle=1;")
s1 = d.box(XA + 12, 70, 90, 54, "Exact solver", fill="#FFFFFF", size=12)
# mini graph
nodes = [(XA + 150, 76, "a", False), (XA + 150, 118, "b", False), (XA + 200, 96, "c", True), (XA + 252, 96, "y", True)]
ids = []
for (x, y, l, need) in nodes:
    ids.append(d.node(x, y, l, fill=(T_ORANGE if need else T_GREY), stroke=(ORANGE if need else GREY), d=32, size=12))
d.edge(s1, ids[0]); 
d.edge(ids[0], ids[2]); d.edge(ids[1], ids[2]); d.edge(ids[2], ids[3])
d.text(XA + 12, 150, WA - 24, 34, "Graph G*: the true value of every step and what the answer needs", size=11, align="left")
d.line(XA + 12, 196, XA + WA - 12, 196, color=BLUE, sw=1, dashed=True)
d.text(XA + 12, 202, WA - 24, 24, "Real maths word problems", size=13, align="left", style="fontStyle=1;")
l1 = d.box(XA + 12, 234, 96, 54, "Model writes a numbered ledger", fill="#FFFFFF", size=11)
l2 = d.box(XA + 128, 234, 190, 54, "Free checker: arithmetic, source of each number, order of lines", fill=T_YELLOW, stroke=YELLOW, size=11)
d.edge(l1, l2)
d.text(XA + 12, 296, WA - 24, 40, "Output: the first failing line. Cost: almost zero. Exactly repeatable.", size=11, align="left")
d.box(XA + 12, 350, WA - 24, 70, "Labels for every step come from a program. No human and no second model is used.", fill="#FFFFFF", stroke=BLUE, size=12, style="fontStyle=1;")
d.box(XA + 12, 436, WA - 24, 100, "Also new: a benchmark of 504,000 exact-graph problems and GraphWord, 37,800 word problems built from exact graphs", fill="#FFFFFF", stroke=BLUE, size=11)

d.bigarrow(576, 200, 34, 40, "#BBBBBB")

# ---------------- panel B: early warning
XB, WB = 616, 330
d.panel(XB, 0, WB, H, "B. See the failure before it is written", T_YELLOW, YELLOW)
d.badge(XB + WB - 60, 8, "NEW")
# hidden state bars
for k, hh in enumerate([60, 36, 72, 48, 66, 30]):
    d.rect(XB + 14 + k * 14, 112 - hh * 0.8 + 20, 10, hh * 0.8, ORANGE, "#1A1A1A")
d.text(XB + 6, 128, 110, 34, "Hidden states of the model", size=11, align="center")
p1 = d.box(XB + 130, 60, 92, 56, "Linear probe", fill="#FFFFFF", size=13)
d.line(XB + 100, 88, XB + 130, 88, arrow=True)
d.box(XB + 238, 60, 80, 56, "Wrong value in the next 3 lines?", fill=T_RED, stroke=RED, size=11)
d.line(XB + 222, 88, XB + 238, 88, arrow=True)
d.text(XB + 12, 176, WB - 24, 24, "Area under the curve on held-out lines", size=12, align="left", style="fontStyle=1;")
hbars_items = [("Hidden-state probe", 0.64, 0.76, ORANGE), ("Trained 7B reward model", 0.46, 0.57, GREY)]
x0, y0, pw = XB + 150, 214, 120
for k, (lab, lo, hi, col) in enumerate(hbars_items):
    yy = y0 + k * 34
    d.text(XB + 8, yy - 4, 140, 26, lab, size=11, align="right")
    d.rect(x0, yy, pw, 18, "#F4F4F4")
    d.rect(x0 + pw * lo, yy, pw * (hi - lo), 18, col)
    d.text(x0 + pw + 4, yy - 3, 60, 24, f"{lo:.2f} to {hi:.2f}", size=10)
cx = x0 + pw * 0.5
d.line(cx, y0 - 8, cx, y0 + 64, dashed=True)
d.text(cx - 20, y0 + 64, 40, 18, "chance", size=10, align="center")
d.box(XB + 12, 310, WB - 24, 84, "The probe beats token confidence for most models. It beats a trained 7B reward model on all five models that have both runs.", fill="#FFFFFF", stroke=YELLOW, size=11)
d.box(XB + 12, 408, WB - 24, 60, "Honest limit: the monitor does not travel to new task families. 50 to 100 labelled problems are enough to train a new one.", fill="#FFFFFF", stroke=YELLOW, size=11)
d.box(XB + 12, 480, WB - 24, 56, "With an honest threshold the warning is rare but clean.", fill="#FFFFFF", stroke=YELLOW, size=11)

d.bigarrow(952, 200, 34, 40, "#BBBBBB")

# ---------------- panel C: repair
XC, WC = 992, 360
d.panel(XC, 0, WC, H, "C. Where to go back after a failure", T_GREEN, GREENF)
d.badge(XC + WC - 60, 8, "NEW")
d.text(XC + 12, 38, WC - 24, 22, "A failing ledger of five lines. Write again from one line.", size=11, align="left")
for k in range(1, 6):
    yy = 64 + (k - 1) * 30
    f, s_ = (T_RED, RED) if k == 5 else (T_AQUA, AQUA)
    d.box(XC + 14, yy, 96, 24, "line %d%s" % (k, " fails" if k == 5 else ""), fill=f, stroke=s_, size=11)
bx = XC + 124
d.rect(bx, 64 + 4 * 30 + 4, 140 * 0.06 / 0.2, 16, RED)
d.text(bx + 140 * 0.06 / 0.2 + 4, 64 + 4 * 30 + 1, 150, 22, "0.06 at the failing line", size=11)
d.rect(bx, 64 + 1 * 30 + 4, 140 * 0.13 / 0.2, 16, GREENF)
d.text(bx + 140 * 0.13 / 0.2 + 4, 64 + 1 * 30 + 1, 130, 22, "0.13 three lines earlier", size=11)
d.text(XC + 12, 222, WC - 24, 30, "Bars: chance that writing again from the line fixes the answer (Qwen3-4B, true rates)", size=10, align="left", color="#555555")
d.box(XC + 12, 262, WC - 24, 64, "Exhaustive ground truth: the model writes again from every earlier line of every failing ledger. 523 to 600 ledgers for each of six models.", fill="#FFFFFF", stroke=GREENF, size=11)
d.box(XC + 12, 338, WC - 24, 58, "The best line is often an earlier line than the failing one (five of six models).", fill="#FFFFFF", stroke=GREENF, size=12, style="fontStyle=1;")
d.box(XC + 12, 408, WC - 24, 62, "A hint helps a go-back for five of six models. Qwen3-8B: 0.10 without a hint, 0.23 with one.", fill="#FFFFFF", stroke=GREENF, size=11)
d.box(XC + 12, 482, WC - 24, 54, "Reverse-order probability rollback loses to a restart. An oracle gains 6 points.", fill="#FFFFFF", stroke=GREENF, size=11)

d.bigarrow(1358, 200, 34, 40, "#BBBBBB")

# ---------------- panel D: select and verify
XD, WD = 1398, 350
d.panel(XD, 0, WD, H, "D. Choose and verify the answer", T_VIOLET, VIOLET)
d.badge(XD + WD - 60, 8, "NEW")
a1 = d.box(XD + 14, 60, 100, 52, "Plain answer (free CoT)", fill="#FFFFFF", size=12)
a2 = d.box(XD + 14, 126, 100, 52, "Ledger used only as a verifier", fill=T_YELLOW, stroke=YELLOW, size=12)
v = d.box(XD + 150, 82, 100, 78, "Checker passes?", fill="#FFFFFF", size=12)
d.line(XD + 114, 86, XD + 150, 106, arrow=True); d.line(XD + 114, 152, XD + 150, 138, arrow=True)
ok = d.box(XD + 262, 62, 72, 48, "Verified", fill=T_AQUA, stroke=AQUA, size=13, style="fontStyle=1;")
no = d.box(XD + 262, 130, 72, 48, "Not backed", fill=T_GREY, stroke=GREY, size=12)
d.line(XD + 250, 100, XD + 262, 88, arrow=True); d.line(XD + 250, 140, XD + 262, 152, arrow=True)
d.text(XD + 12, 190, WD - 24, 20, "Accuracy on GSM8K (Qwen3-4B)", size=11, align="left", style="fontStyle=1;")
cb = [("Plain CoT", 0.92, GREY), ("Ledger answer", 0.79, YELLOW), ("Self-consistency", 0.93, VIOLET)]
for k, (lab, v_, col) in enumerate(cb):
    yy = 214 + k * 22
    d.text(XD + 8, yy - 3, 116, 22, lab, size=10, align="right")
    d.rect(XD + 130, yy, 150 * v_, 14, col)
    d.text(XD + 130 + 150 * v_ + 4, yy - 3, 50, 20, "%.2f" % v_, size=10)
d.box(XD + 12, 292, WD - 24, 54, "A backed answer is right 0.90 to 1.00 of the time.", fill="#FFFFFF", stroke=VIOLET, size=12, style="fontStyle=1;")
d.box(XD + 12, 358, WD - 24, 70, "Repair, ledger voting, reverse search and check, hint and restart (CHR, 30 runs) never beat plain self-consistency in accuracy.", fill="#FFFFFF", stroke=VIOLET, size=11)
d.box(XD + 12, 438, WD - 24, 44, "A trained reward model judges finished answers better (0.88 to 0.95 against 0.64 to 0.81).", fill="#FFFFFF", stroke=VIOLET, size=11)
d.box(XD + 12, 490, WD - 24, 56, "Audit of the study itself: seven measurement problems corrected, four earlier claims withdrawn.", fill=T_ORANGE, stroke=ORANGE, size=11, style="fontStyle=1;")

# ---------------- legend
LY = H + 24
d.rect(0, LY, 18, 18, T_BLUE, BLUE); d.text(24, LY - 3, 150, 24, "labels and data", size=12)
d.rect(190, LY, 18, 18, T_YELLOW, YELLOW); d.text(214, LY - 3, 150, 24, "monitor and checker", size=12)
d.rect(380, LY, 18, 18, T_GREEN, GREENF); d.text(404, LY - 3, 150, 24, "repair", size=12)
d.rect(480, LY, 18, 18, T_VIOLET, VIOLET); d.text(504, LY - 3, 170, 24, "selection and verification", size=12)
d.rect(700, LY, 18, 18, T_RED, RED); d.text(724, LY - 3, 150, 24, "wrong step", size=12)
d.rect(850, LY, 18, 18, T_ORANGE, ORANGE); d.text(874, LY - 3, 220, 24, "needed value or audit", size=12)
d.badge(1100, LY - 1, "NEW"); d.text(1152, LY - 3, 240, 24, "first shown in this study", size=12)

d.save("fig_overview_jmlr.drawio")
print("ok")
