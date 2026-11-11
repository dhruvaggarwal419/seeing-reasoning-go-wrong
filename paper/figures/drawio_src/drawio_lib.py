from xml.sax.saxutils import escape

FONT = "fontFamily=Helvetica;fontColor=#1A1A1A;"
# palette (validated categorical palette of the dataviz skill, light mode)
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948")
GREY = "#8C8C8C"
# light tints for panels and node fills
T_BLUE, T_ORANGE, T_AQUA, T_YELLOW, T_MAGENTA, T_RED, T_GREY, T_VIOLET = (
    "#E6F0FB", "#FCE3D8", "#E2F5EE", "#FDF1D6", "#FBE6EE", "#FADBDB", "#EFEFEF", "#E7E4F6")


def q(s):
    return escape(s, {'"': "&quot;"})


class Diagram:
    def __init__(self, name):
        self.name, self.cells, self.n = name, [], 2

    def _id(self):
        self.n += 1
        return f"c{self.n}"

    def _v(self, style, x, y, w, h, text=""):
        i = self._id()
        self.cells.append(f'<mxCell id="{i}" value="{q(text)}" style="{style}" vertex="1" parent="1">'
                          f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')
        return i

    def box(self, x, y, w, h, text="", fill="#FFFFFF", stroke="#1A1A1A", size=13, rounded=True,
            sw=1.3, style=""):
        st = (f"rounded={1 if rounded else 0};arcSize=8;whiteSpace=wrap;html=1;strokeColor={stroke};"
              f"fillColor={fill};strokeWidth={sw};{FONT}fontSize={size};verticalAlign=middle;align=center;"
              f"spacing=4;" + style)
        return self._v(st, x, y, w, h, text)

    def panel(self, x, y, w, h, title, fill, stroke, size=15):
        self.box(x, y, w, h, "", fill=fill, stroke=stroke, sw=2, style="arcSize=3;")
        self.text(x + 10, y + 6, w - 20, 40, title, size=size, align="left", style="fontStyle=1;")

    def text(self, x, y, w, h, text, size=13, align="left", style="", color=None):
        st = (f"text;html=1;strokeColor=none;fillColor=none;whiteSpace=wrap;{FONT}fontSize={size};"
              f"align={align};verticalAlign=middle;spacing=2;" + (f"fontColor={color};" if color else "") + style)
        return self._v(st, x, y, w, h, text)

    def node(self, x, y, label, fill="#FFFFFF", stroke="#1A1A1A", d=40, size=12, dashed=False, sw=1.4,
             fcolor=None):
        st = (f"ellipse;whiteSpace=wrap;html=1;aspect=fixed;strokeColor={stroke};fillColor={fill};"
              f"strokeWidth={sw};{FONT}fontSize={size};" + ("dashed=1;" if dashed else "")
              + (f"fontColor={fcolor};" if fcolor else ""))
        return self._v(st, x, y, d, d, label)

    def rect(self, x, y, w, h, fill, stroke="none"):
        return self._v(f"rounded=0;html=1;fillColor={fill};strokeColor={stroke};", x, y, w, h)

    def line(self, x1, y1, x2, y2, color="#1A1A1A", sw=1.2, dashed=False, arrow=False):
        i = self._id()
        st = (f"html=1;rounded=0;strokeColor={color};strokeWidth={sw};"
              + ("endArrow=block;endFill=1;" if arrow else "endArrow=none;") + ("dashed=1;" if dashed else ""))
        self.cells.append(f'<mxCell id="{i}" style="{st}" edge="1" parent="1"><mxGeometry relative="1" as="geometry">'
                          f'<mxPoint x="{x1}" y="{y1}" as="sourcePoint"/><mxPoint x="{x2}" y="{y2}" as="targetPoint"/>'
                          f'</mxGeometry></mxCell>')
        return i

    def edge(self, a, b, label="", color="#1A1A1A", sw=1.4, orth=False, dashed=False, size=12, ports=""):
        st = (f"endArrow=block;endFill=1;html=1;rounded=0;strokeColor={color};strokeWidth={sw};" + ports + FONT +
              f"fontSize={size};labelBackgroundColor=#FFFFFF;" +
              ("edgeStyle=orthogonalEdgeStyle;" if orth else "edgeStyle=none;") + ("dashed=1;" if dashed else ""))
        i = self._id()
        self.cells.append(f'<mxCell id="{i}" value="{q(label)}" style="{st}" edge="1" parent="1" source="{a}" '
                          f'target="{b}"><mxGeometry relative="1" as="geometry"/></mxCell>')
        return i

    def bigarrow(self, x, y, w, h, fill):
        return self._v(f"shape=singleArrow;html=1;arrowWidth=0.45;arrowSize=0.35;fillColor={fill};strokeColor=none;",
                       x, y, w, h)

    def badge(self, x, y, text="NEW", fill=MAGENTA):
        return self.box(x, y, 46, 20, text, fill=fill, stroke="none", size=11, style="fontStyle=1;fontColor=#FFFFFF;arcSize=40;")

    def save(self, path):
        xml = ('<mxfile host="drawio"><diagram name="%s"><mxGraphModel dx="1200" dy="800" grid="0" gridSize="10" '
               'guides="1" tooltips="1" connect="1" arrows="1" fold="1" page="0" pageScale="1" math="0" shadow="0">'
               '<root><mxCell id="0"/><mxCell id="1" parent="0"/>%s</root></mxGraphModel></diagram></mxfile>'
               ) % (self.name, "".join(self.cells))
        open(path, "w").write(xml)


