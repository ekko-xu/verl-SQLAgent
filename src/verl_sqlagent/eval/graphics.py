"""Draw identical text and geometry in scalable SVG and a high-resolution RGB PNG."""

import json
from functools import lru_cache
from html import escape
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, PngImagePlugin

INK = "#152B41"
QUIET = "#4C6276"
LIGHT = "#D8E2EB"
SOFT = "#F2F6FA"
WHITE = "#FFFFFF"
TEAL = "#007D73"
VIOLET = "#7540B5"
ORANGE = "#BD551C"
ARM = {"0a": "#53677C", "0b": "#AD5219", "2": TEAL, "3": VIOLET, "v2": "#0E66AE"}
LABEL = {
    "0a": "0a  Single turn",
    "0b": "0b  Multi-turn",
    "2": "2  Trajectory GRPO",
    "3": "3  Turn credit",
    "v2": "Scaled-v2",
}


@lru_cache(maxsize=80)
def font(size, bold):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    try:
        return ImageFont.truetype(name, size)
    except OSError:
        return ImageFont.load_default(size=size)


class Canvas:
    W = 1480

    def __init__(self, idx, title, subtitle, height, meta, scale=2):
        self.H = height
        self.meta = meta
        self.scale = scale
        self.img = Image.new("RGB", (self.W * scale, self.H * scale), WHITE)
        self.draw = ImageDraw.Draw(self.img)
        self.svg = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.W}" height="{height}" viewBox="0 0 {self.W} {height}" role="img">',
            f"<title>{escape(title)}</title>",
            f"<desc>{escape(subtitle)}</desc>",
            "<metadata>" + escape(json.dumps(meta, sort_keys=True)) + "</metadata>",
            f'<rect width="100%" height="100%" fill="{WHITE}"/>',
        ]
        self.rect(48, 33, 38, 5, TEAL)
        self.text(99, 41, f"VERL-SQLAGENT    /    {meta['experiment'].upper()}", 15, TEAL, True)
        self.text(1430, 42, f"FIG.  {idx}", 16, QUIET, True, "end")
        self.text(48, 94, title, 37, INK, True, limit=1382)
        self.text(48, 132, subtitle, 19, QUIET, limit=1382)
        self.line(48, 158, 1432, 158, LIGHT, 2)
        self.line(48, height - 65, 1432, height - 65, LIGHT)
        self.text(48, height - 37, meta["footer"], 15, QUIET, limit=1382)

    def rect(self, x, y, w, h, fill):
        s = self.scale
        self.svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}"/>')
        self.draw.rectangle((x * s, y * s, (x + w) * s - 1, (y + h) * s - 1), fill=fill)

    def line(self, x, y, u, v, c=LIGHT, w=1):
        self.path([(x, y), (u, v)], c, w)

    def path(self, points, c, w=2):
        s = self.scale
        pts = " ".join(f"{a:.2f},{b:.2f}" for a, b in points)
        self.svg.append(
            f'<polyline points="{pts}" fill="none" stroke="{c}" stroke-width="{w}" stroke-linejoin="round" stroke-linecap="round"/>'
        )
        self.draw.line(
            [(a * s, b * s) for a, b in points], fill=c, width=round(w * s), joint="curve"
        )

    def dot(self, x, y, r, color):
        s = self.scale
        self.svg.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{color}"/>')
        self.draw.ellipse(((x - r) * s, (y - r) * s, (x + r) * s, (y + r) * s), fill=color)

    def text(self, x, y, message, size=18, color=INK, bold=False, anchor="start", limit=None):
        message = str(message)
        s = self.scale
        face = font(size * s, bold)
        pos = {"start": "ls", "middle": "ms", "end": "rs"}[anchor]
        bbox = self.draw.textbbox((x * s, y * s), message, font=face, anchor=pos)
        if (
            bbox[0] < 0
            or bbox[1] < 0
            or bbox[2] > self.W * s
            or bbox[3] > self.H * s
            or (limit and bbox[2] - bbox[0] > s * limit)
        ):
            raise ValueError(
                f"label outside allocated space: {message} ({(bbox[2] - bbox[0]) / s} px)"
            )
        self.draw.text((x * s, y * s), message, font=face, fill=color, anchor=pos)
        self.svg.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" fill="{color}" font-size="{size}" font-family="DejaVu Sans, sans-serif" font-weight="{700 if bold else 400}" xml:space="preserve">{escape(message)}</text>'
        )

    def legend(self, arms, y, x=53, dx=277):
        for i, a in enumerate(arms):
            left = x + i * dx
            self.dot(left, y - 6, 6, ARM[a])
            self.text(left + 16, y, LABEL[a], 17, ARM[a], True, limit=dx - 27)

    def whisker(self, low, mid, high, y, c):
        self.line(low, y, high, y, c, 2)
        for x in (low, high):
            self.line(x, y - 4, x, y + 4, c, 2)
        self.dot(mid, y, 5.5, c)

    def save(self, stem):
        path = Path(stem)
        path.with_suffix(".svg").write_text("\n".join([*self.svg, "</svg>", ""]))
        details = PngImagePlugin.PngInfo()
        details.add_text("provenance", json.dumps(self.meta, sort_keys=True))
        self.img.save(path.with_suffix(".png"), pnginfo=details, dpi=(192, 192))
        self.img.close()
