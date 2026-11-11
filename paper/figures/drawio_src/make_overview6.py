"""Overview figure, version 5: one compact row of four panels, little text.
Run: python3 make_overview5.py ; export: /opt/homebrew/bin/drawio -x -f pdf --crop -o ../fig_overview_jmlr.pdf fig_overview_jmlr.drawio"""
import re
from drawio_lib import *
GREENF, T_GREEN = "#2E8B57", "#E3F4E8"
d = Diagram("overview")
WP, HP, GAP = 300, 372, 46
FS, FM, FL = 16, 18, 22

def shift(i0, dx, dy):
    def fx(m): return '%s x="%s" y="%s"' % (m.group(1), float(m.group(2)) + dx, float(m.group(3)) + dy)
    for k in range(i0, len(d.cells)):
        d.cells[k] = re.sub(r'(<mxGeometry|<mxPoint) x="([-\d.]+)" y="([-\d.]+)"', fx, d.cells[k])
def txt(x, y, w, h, t, size=FS, **k): return d.text(x, y, w, h, t, size=size, **k)
def head(letter, title, fill, stroke):
    d.panel(0, 0, WP, HP, "%s  %s" % (letter, title), fill, stroke, size=FL)
def foot(text, stroke, color=None, fill="#FFFFFF"):
    d.box(12, 310, WP - 24, 50, text, fill=fill, stroke=stroke, size=FM, sw=2, style="fontStyle=1;")

def panel_a():
    head("A", "Exact labels", T_BLUE, BLUE)
    s1 = d.box(12, 66, 76, 44, "Solver", size=FS)
    a = d.node(108, 68, "a", fill=T_GREY, stroke=GREY, d=40, size=FS)
    b = d.node(172, 50, "b", fill=T_GREY, stroke=GREY, d=40, size=FS)
    c = d.node(172, 108, "c", fill=T_ORANGE, stroke=ORANGE, d=40, size=FS)
    y = d.node(240, 108, "y", fill=T_ORANGE, stroke=ORANGE, d=40, size=FS)
    d.edge(s1, a, orth=True); d.edge(a, c, orth=True); d.edge(b, c, orth=True); d.edge(c, y, orth=True)
    d.line(12, 168, WP - 12, 168, color=BLUE, sw=1, dashed=True)
    for k, (t, f, s_, m, mc) in enumerate([("4 x 12 = 48", T_AQUA, AQUA, "\u2713", AQUA), ("48 - 9 = 39", T_AQUA, AQUA, "\u2713", AQUA), ("39 / 4 = 9", T_RED, RED, "\u2717", RED)]):
        d.box(12, 184 + k * 40, 200, 32, t, fill=f, stroke=s_, size=FS)
        txt(222, 183 + k * 40, 60, 34, m, 26, color=mc, style="fontStyle=1;")
    foot("Labels from code", BLUE)

def panel_b():
    head("B", "See it early", T_YELLOW, YELLOW)
    for k, hh in enumerate([48, 28, 56, 38, 52, 24]):
        d.rect(14 + k * 12, 100 - hh, 9, hh, ORANGE, "#1A1A1A")
    d.line(92, 78, 112, 78, arrow=True)
    d.box(112, 56, 70, 44, "Probe", fill="#FFFFFF", size=FS)
    d.line(182, 78, 202, 78, arrow=True)
    d.rect(204, 56, 84, 44, T_RED, RED); txt(204, 56, 84, 44, "\u26A0", 28, align="center", color=RED)
    for k in range(5):
        f, s_ = (T_RED, RED) if k == 4 else (T_AQUA, AQUA)
        d.node(14 + k * 54, 148, "%d" % (k + 1), fill=f, stroke=s_, d=34, size=15)
        if k < 4: d.line(48 + k * 54, 165, 68 + k * 54, 165, arrow=True)
    txt(14 + 2 * 54 - 22, 118, 80, 26, "\u25BC warn", 15, align="center", color=ORANGE, style="fontStyle=1;")
    txt(14 + 4 * 54 - 10, 186, 56, 26, "\u2717", 24, align="center", color=RED, style="fontStyle=1;")
    x0, pw = 14, 140
    mp = lambda v: x0 + pw * (v - 0.4) / 0.4
    for k, (lab, lo, hi, col) in enumerate([("Probe", 0.64, 0.76, ORANGE), ("7B PRM", 0.46, 0.57, GREY)]):
        yy = 224 + k * 30
        txt(x0, yy - 2, 0, 0, "", 12)
        d.rect(x0, yy, pw, 20, "#F4F4F4"); d.rect(mp(lo), yy, mp(hi) - mp(lo), 20, col)
        txt(x0 + pw + 6, yy - 4, 130, 28, "%s %.2f-%.2f" % (lab, lo, hi), 14)
    d.line(mp(0.5), 216, mp(0.5), 282, dashed=True)
    txt(x0 + 6, 282, 120, 22, "AUC, chance dashed", 12, color="#555555")
    foot("Probe sees it first", YELLOW)

def panel_c():
    head("C", "Go back", T_GREEN, GREENF)
    ys = []
    for k in range(1, 6):
        yy = 56 + (k - 1) * 41
        ys.append(yy)
        f, s_ = (T_RED, RED) if k == 5 else (T_AQUA, AQUA)
        d.box(12, yy, 96, 32, "line %d" % k, fill=f, stroke=s_, size=FS)
    y5, y2 = ys[4] + 16, ys[1] + 16
    d.line(108, y5, 134, y5, color=GREENF, sw=3); d.line(134, y5, 134, y2, color=GREENF, sw=3); d.line(134, y2, 110, y2, color=GREENF, sw=3, arrow=True)
    d.rect(150, ys[1] + 5, 126, 22, GREENF); txt(150, ys[1] + 3, 126, 26, "0.13", FS, align="center", color="#FFFFFF", style="fontStyle=1;")
    d.rect(150, ys[4] + 5, 58, 22, RED); txt(150, ys[4] + 3, 58, 26, "0.06", FS, align="center", color="#FFFFFF", style="fontStyle=1;")
    txt(150, 258, 140, 22, "chance of a fix", 12, color="#555555")
    foot("Best line is earlier", GREENF)

def panel_d():
    head("D", "Trust it", T_VIOLET, VIOLET)
    p = d.box(12, 58, 66, 40, "Answer", size=15)
    k = d.box(100, 54, 88, 48, "Checker", fill=T_YELLOW, stroke=YELLOW, size=FS)
    v = d.box(210, 58, 78, 40, "\u2713 Tag", fill=T_AQUA, stroke=AQUA, size=FS, style="fontStyle=1;")
    d.edge(p, k, orth=True); d.edge(k, v, orth=True)
    txt(12, 112, WP - 24, 50, "0.90-1.00", 34, align="center", color=VIOLET, style="fontStyle=1;")
    txt(12, 160, WP - 24, 24, "of tagged answers are right", 14, align="center")
    d.line(30, 192, WP - 30, 192, color=VIOLET, sw=1, dashed=True)
    for k_, (lab, v_, col) in enumerate([("Plain", 0.92, GREY), ("Ledger", 0.79, YELLOW), ("SC", 0.93, VIOLET)]):
        yy = 204 + k_ * 20
        txt(12, yy - 4, 60, 24, lab, 13, align="right")
        d.rect(78, yy, 160 * v_, 14, col)
        txt(78 + 160 * v_ + 4, yy - 5, 44, 22, "%.2f" % v_, 12)
    foot("Tag, not a new winner", VIOLET)

for k, fn in enumerate([panel_a, panel_b, panel_c, panel_d]):
    i0 = len(d.cells); fn(); shift(i0, k * (WP + GAP), 0)
for k in range(3):
    x1 = k * (WP + GAP) + WP + 6
    d.line(x1, HP / 2, x1 + GAP - 12, HP / 2, color="#8C8C8C", sw=6, arrow=True)
total = 4 * WP + 3 * GAP
d.box(total / 2 - 200, HP + 18, 400, 36, "Audit: 7 measurement errors found and fixed", fill=T_ORANGE, stroke=ORANGE, size=FM, sw=2, style="fontStyle=1;")
d.save("fig_overview_jmlr.drawio")
print("ok")
