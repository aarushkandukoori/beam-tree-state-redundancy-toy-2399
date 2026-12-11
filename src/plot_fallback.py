"""Standard library PNG renderer for the toy figure, used when matplotlib is absent.

Toy illustration on synthetic data. Inspired by Yang et al., OneLA: Scaling
Linear-Attention Decoding to Large Beams in Generative Recommendation
(arXiv:2609.12399). This module only draws. It writes an 8 bit grayscale PNG
with a 5 x 7 bitmap font, so the demo runs without any installed package.
"""

import math
import struct
import zlib

# 5 x 7 glyphs, one hex byte per row, bit 4 is the leftmost pixel.
_RAW = {
    " ": "00000000000000", "0": "0E11131519110E", "1": "040C040404040E",
    "2": "0E11010204081F", "3": "1F02040201110E", "4": "02060A121F0202",
    "5": "1F101E0101110E", "6": "0608101E11110E", "7": "1F010204080808",
    "8": "0E11110E11110E", "9": "0E11110F01020C", "A": "0E11111F111111",
    "B": "1E11111E11111E", "C": "0E11101010110E", "D": "1C12111111121C",
    "E": "1F10101E10101F", "F": "1F10101E101010", "G": "0E11101711110F",
    "H": "1111111F111111", "I": "0E04040404040E", "J": "0702020202120C",
    "K": "11121418141211", "L": "1010101010101F", "M": "111B1515111111",
    "N": "11111915131111", "O": "0E11111111110E", "P": "1E11111E101010",
    "Q": "0E11111115120D", "R": "1E11111E141211", "S": "0F10100E01011E",
    "T": "1F040404040404", "U": "1111111111110E", "V": "11111111110A04",
    "W": "1111111515150A", "X": "11110A040A1111", "Y": "1111110A040404",
    "Z": "1F01020408101F", ".": "00000000000C0C", ",": "000000000C0408",
    "-": "0000001F000000", "+": "0004041F040400", "(": "02040808080402",
    ")": "08040202020408", "/": "00010204081000", "=": "00001F001F0000",
}
GLYPHS = {ch: [int(h.ljust(14, "0")[i:i + 2], 16) for i in range(0, 14, 2)]
          for ch, h in _RAW.items()}


class Canvas:
    """White grayscale pixel buffer with dots, lines, markers and text."""

    def __init__(self, width, height):
        self.w = width
        self.h = height
        self.pix = bytearray([255]) * (width * height)

    def dot(self, x, y, val=0, size=1):
        x0 = int(round(x))
        y0 = int(round(y))
        for yy in range(y0, y0 + size):
            for xx in range(x0, x0 + size):
                if 0 <= xx < self.w and 0 <= yy < self.h:
                    self.pix[yy * self.w + xx] = val

    def line(self, x0, y0, x1, y1, val=0, size=1, dash=None):
        """Straight line, optionally dashed with (on, off) pixel counts."""
        n = int(max(abs(x1 - x0), abs(y1 - y0))) + 1
        for i in range(n + 1):
            if dash and i % (dash[0] + dash[1]) >= dash[0]:
                continue
            t = i / n
            self.dot(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t, val, size)

    def marker(self, x, y, kind, val=0):
        """7 x 7 marker: filled square, open square or filled triangle."""
        cx = int(round(x))
        cy = int(round(y))
        for dy in range(-3, 4):
            for dx in range(-3, 4):
                if kind == "square":
                    self.dot(cx + dx, cy + dy, val)
                elif kind == "open":
                    edge = abs(dx) == 3 or abs(dy) == 3
                    self.dot(cx + dx, cy + dy, val if edge else 255)
                elif kind == "tri":
                    if abs(dx) <= (dy + 3) // 2:
                        self.dot(cx + dx, cy + dy, val)

    def text(self, x, y, s, scale=1, align="left", val=0):
        """Upper case bitmap text with its top edge at y."""
        s = str(s).upper()
        width = len(s) * 6 * scale
        if align == "center":
            x -= width / 2.0
        elif align == "right":
            x -= width
        x = int(round(x))
        y = int(round(y))
        for ci, ch in enumerate(s):
            for r, bits in enumerate(GLYPHS.get(ch, GLYPHS[" "])):
                for c in range(5):
                    if bits & (1 << (4 - c)):
                        self.dot(x + (ci * 6 + c) * scale, y + r * scale, val, scale)

    def save_png(self, path, dpi=120):
        """Write the buffer as an 8 bit grayscale PNG."""
        raw = bytearray()
        for y in range(self.h):
            raw.append(0)  # filter type 0 for every row
            raw.extend(self.pix[y * self.w:(y + 1) * self.w])
        ppm = int(round(dpi / 0.0254))

        def chunk(tag, data):
            body = tag + data
            crc = zlib.crc32(body) & 0xFFFFFFFF
            return struct.pack(">I", len(data)) + body + struct.pack(">I", crc)

        png = b"\x89PNG\r\n\x1a\n"
        png += chunk(b"IHDR", struct.pack(">IIBBBBB", self.w, self.h, 8, 0, 0, 0, 0))
        png += chunk(b"pHYs", struct.pack(">IIB", ppm, ppm, 1))
        png += chunk(b"IDAT", zlib.compress(bytes(raw), 9))
        png += chunk(b"IEND", b"")
        with open(path, "wb") as f:
            f.write(png)


class Panel:
    """One axes box with linear or log scales."""

    def __init__(self, cv, box, xlim, ylim, xlog=False, ylog=False):
        self.cv = cv
        self.x0, self.y0, self.w, self.h = box
        self.xlim, self.ylim, self.xlog, self.ylog = xlim, ylim, xlog, ylog

    @staticmethod
    def _frac(v, lim, log):
        a, b = lim
        if log:
            v, a, b = math.log10(v), math.log10(a), math.log10(b)
        return (v - a) / (b - a)

    def px(self, x):
        return self.x0 + self._frac(x, self.xlim, self.xlog) * self.w

    def py(self, y):
        return self.y0 + self.h - self._frac(y, self.ylim, self.ylog) * self.h

    def frame(self, title, xlabel, ylabel, xticks, yticks):
        cv = self.cv
        x0, y0, w, h = self.x0, self.y0, self.w, self.h
        cv.line(x0, y0, x0 + w, y0)
        cv.line(x0, y0 + h, x0 + w, y0 + h)
        cv.line(x0, y0, x0, y0 + h)
        cv.line(x0 + w, y0, x0 + w, y0 + h)
        for v, lab in xticks:
            x = self.px(v)
            cv.line(x, y0 + h, x, y0 + h - 4)
            cv.text(x, y0 + h + 5, lab, align="center")
        for v, lab in yticks:
            y = self.py(v)
            cv.line(x0, y, x0 + 4, y)
            cv.text(x0 - 4, y - 3, lab, align="right")
        cv.text(x0 + w / 2.0, y0 + h + 18, xlabel, align="center")
        cv.text(x0, y0 - 12, ylabel)
        cv.text(x0 + w / 2.0, y0 - 28, title, align="center")

    def series(self, xs, ys, dash, marker):
        pts = [(self.px(x), self.py(y)) for x, y in zip(xs, ys)]
        for (a, b), (c, d) in zip(pts, pts[1:]):
            self.cv.line(a, b, c, d, size=2, dash=dash)
        for a, b in pts:
            self.cv.marker(a, b, marker)

    def legend(self, entries, y):
        for i, (label, dash, marker) in enumerate(entries):
            yy = y + i * 12
            self.cv.line(self.x0, yy + 3, self.x0 + 20, yy + 3, size=2, dash=dash)
            self.cv.marker(self.x0 + 10, yy + 3, marker)
            self.cv.text(self.x0 + 26, yy, label)


def log_ticks(lo_exp, hi_exp, step=1):
    out = []
    for e in range(lo_exp, hi_exp + 1, step):
        out.append((10.0 ** e, str(10 ** e) if 0 <= e <= 3 else "1E%d" % e))
    return out


def render(data, path):
    """Draw the three toy panels and save a 900 x 540 grayscale PNG."""
    cv = Canvas(900, 540)
    cv.text(450, 12, "TOY GATED DELTA RULE BEAM SEARCH (SYNTHETIC DATA)", scale=2, align="center")
    w = data["widths"]
    xlim = (w[0] / 1.4, w[-1] * 1.4)
    xt = [(x, str(x)) for x in w]
    styles = [(None, "square"), ((6, 4), "open"), ((2, 3), "tri")]

    vals = data["full_kb"] + data["shared_kb"]
    lo = int(math.floor(math.log10(min(vals))))
    hi = max(int(math.ceil(math.log10(max(vals)))), lo + 1)
    pa = Panel(cv, (70, 80, 200, 330), xlim, (10.0 ** lo, 10.0 ** hi), True, True)
    pa.frame("(A) STATE STORAGE", "BEAM WIDTH", "KB OF STATE, FP32, LOG SCALE", xt, log_ticks(lo, hi))
    pa.series(w, data["full_kb"], *styles[0])
    pa.series(w, data["shared_kb"], *styles[1])
    pa.legend([("ONE FULL STATE PER BEAM",) + styles[0],
               ("SHARED STATE + LIVE RECORDS",) + styles[1]], 448)

    pb = Panel(cv, (375, 80, 200, 330), xlim, (0.0, 1.05), True, False)
    yt = [(0.0, "0"), (0.25, "0.25"), (0.5, "0.5"), (0.75, "0.75"), (1.0, "1")]
    pb.frame("(B) EXTRA STATE COPIES", "BEAM WIDTH", "EXTRA COPIES PER BEAM", xt, yt)
    leg = []
    for (step, ys), sty in zip(data["extra"], styles):
        pb.series(w, ys, *sty)
        leg.append(("SELECTION STEP %d" % step,) + sty)
    pb.legend(leg, 448)

    pc = Panel(cv, (680, 80, 200, 330), (0.5, 10.5), (1e-18, 10.0), False, True)
    pc.frame("(C) BEAM MINUS SHARED STATE", "SINGULAR VALUE INDEX", "SINGULAR VALUE / LARGEST, LOG",
             [(i, str(i)) for i in range(1, 11)], log_ticks(-16, 0, 4))
    leg = []
    for (depth, sv), sty in zip(data["curves"], styles):
        pc.series(range(1, len(sv) + 1), sv, *sty)
        leg.append(("AFTER %d TRANSITION%s" % (depth, "S" if depth > 1 else ""),) + sty)
    pc.legend(leg, 448)

    cv.text(450, 520, "TOY ILLUSTRATION ON SYNTHETIC DATA. ALL SIZES ARE TOY CHOICES.", align="center")
    cv.save_png(path, dpi=120)
