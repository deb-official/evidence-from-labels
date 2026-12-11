"""The README's figure, as SVG files for light and dark pages. Called by report.py; plain text, so a diff shows what
moved.

Colours: the first four slots of a categorical palette that passes the colour-vision checks in both themes (adjacent
pairs: worst CVD distance 11.8 light, 11.1 dark; normal-vision 23.8, 21.1). Its one weak pair, orange and yellow, goes
to the two arms expected furthest apart (human spans and shuffled labels). Three of the colours are below 3:1 against
white, so every line is named at its end as well as in the key, and the numbers are in a table under the figure.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from html import escape
from statistics import mean

FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
THEMES = {
    "light": {"paper": "#ffffff", "ink": "#191919", "soft": "#59636e", "grid": "#e6e8eb", "axis": "#c2c2c2"}
    | {"plant": "#257de0", "human": "#f47230", "codes": "#00b894", "permuted": "#f2a600"},
    "dark": {"paper": "#0d1117", "ink": "#efefef", "soft": "#9198a1", "grid": "#21262d", "axis": "#474747"}
    | {"plant": "#338ced", "human": "#e76624", "codes": "#00a888", "permuted": "#d28e05"},
}
GAP = 16  # least vertical distance between two names at the ends of lines


@dataclass
class Canvas:
    width: int
    height: int
    theme: dict[str, str]
    title: str
    parts: list[str] = field(default_factory=list)

    def text(self, x: float, y: float, s: str, *, size=13, color="soft", anchor="start", bold=False) -> None:
        look = f'font-size="{size}" fill="{self.theme[color]}" text-anchor="{anchor}"' + ' font-weight="600"' * bold
        self.parts.append(f'<text x="{x:.1f}" y="{y:.1f}" {look}>{escape(s)}</text>')

    def line(self, points: list[tuple[float, float]], color: str, width: float = 1, opacity: float = 1) -> None:
        d = "M" + "L".join(f"{x:.1f} {y:.1f}" for x, y in points)
        look = f'stroke="{self.theme[color]}" stroke-width="{width}" stroke-linejoin="round" stroke-linecap="round"'
        self.parts.append(f'<path d="{d}" fill="none" {look}' + (f' opacity="{opacity}"/>' if opacity < 1 else "/>"))

    def dot(self, x: float, y: float, color: str, r: float = 4.5, tip: str = "") -> None:
        look = f'fill="{self.theme[color]}" stroke="{self.theme["paper"]}" stroke-width="1.5"'
        circle = f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" {look}'
        self.parts.append(f"{circle}><title>{escape(tip)}</title></circle>" if tip else f"{circle}/>")

    def key(self, x: float, y: float, color: str, s: str) -> None:
        self.dot(x, y - 4.5, color, r=5)
        self.text(x + 11, y, s, color="ink")

    def svg(self) -> str:
        box = f'viewBox="0 0 {self.width} {self.height}" width="{self.width}" height="{self.height}"'
        head = f'<svg xmlns="http://www.w3.org/2000/svg" {box} role="img" font-family="{FONT}">'
        back = f'<rect width="{self.width}" height="{self.height}" fill="{self.theme["paper"]}"/>'
        return "\n".join([head, f"<title>{escape(self.title)}</title>", back, *self.parts, "</svg>"]) + "\n"


@dataclass
class Panel:
    """Maps data to the page and draws the frame."""

    c: Canvas
    left: float
    top: float
    width: float
    height: float
    x_max: float
    y_max: float

    def at(self, x: float, y: float) -> tuple[float, float]:
        return self.left + self.width * x / self.x_max, self.top + self.height * (1 - y / self.y_max)

    def frame(self, x_ticks: list[float], y_ticks: list[float]) -> None:
        for y in y_ticks:
            self.c.line([self.at(0, y), self.at(self.x_max, y)], "axis" if y == 0 else "grid")
            self.c.text(self.left - 10, self.at(0, y)[1] + 4.5, f"{y:.1f}", anchor="end")
        for x in x_ticks:
            self.c.text(self.at(x, 0)[0], self.top + self.height + 20, f"{x:g}", anchor="middle")


def spread(ys: list[float], gap: float, low: float, high: float) -> list[float]:
    """The same heights moved apart as little as needed so that neighbours are at least `gap` apart, within
    [low, high]."""
    order = sorted(range(len(ys)), key=ys.__getitem__)
    out = [ys[i] for i in order]
    for k in range(1, len(out)):
        out[k] = max(out[k], out[k - 1] + gap)
    if out and out[-1] > high:
        out[-1] = high
        for k in range(len(out) - 2, -1, -1):
            out[k] = min(out[k], out[k + 1] - gap)
    out = [max(y, low) for y in out]
    placed = [0.0] * len(ys)
    for k, i in enumerate(order):
        placed[i] = out[k]
    return placed


def curves(runs: dict[str, list[list[tuple[int, float]]]], names: dict[str, str], theme: str, items: int) -> str:
    """Quote F1 on the development items during training: one thin line per run, one thick line per arm (the mean of
    its runs), the arm's name at the end of its thick line. runs: arm -> its runs -> (update, quote F1)."""
    title = f"Quote F1 during training, on {items:,} development items whose code is right"
    c = Canvas(760, 430, THEMES[theme], title)
    top = max(f for rs in runs.values() for r in rs for _, f in r)
    x_max = max(s for rs in runs.values() for r in rs for s, _ in r)
    p = Panel(c, 52, 74, 520, 290, x_max, max(0.1, math.ceil(top * 10) / 10))
    p.frame(list(range(0, x_max + 1, 25)), [k / 10 for k in range(round(p.y_max * 10) + 1)])
    c.text(0, 18, title, color="ink", bold=True, size=14)
    x = 8
    for arm in runs:
        c.key(x, 44, arm, names[arm])
        x += 26 + 7.2 * len(names[arm])
    ends = {}
    for arm, rs in runs.items():
        for r in rs:
            c.line([p.at(s, f) for s, f in r], arm, 1, 0.35)
        steps = [s for s, _ in rs[0]]
        means = [mean(dict(r)[s] for r in rs) for s in steps]
        c.line([p.at(s, f) for s, f in zip(steps, means, strict=True)], arm, 2)
        for s, f in zip(steps, means, strict=True):
            c.dot(*p.at(s, f), arm, r=4, tip=f"{names[arm]}, update {s}: quote F1 {f:.3f} (mean of {len(rs)} runs)")
        ends[arm] = p.at(steps[-1], means[-1])[1]
    heights = spread(list(ends.values()), GAP, p.top, p.top + p.height)
    for arm, y in zip(ends, heights, strict=True):
        c.text(p.left + p.width + 12, y + 4.5, names[arm], color="ink")
    c.text(p.left + p.width / 2, c.height - 22, "Update (32 cases, 8 replies to each)", anchor="middle")
    return c.svg()
