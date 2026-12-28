"""Draws the two charts in the README from the JSON files in results/. Needs nothing but Python.

python -m benchmarks.charts
"""

from __future__ import annotations

import json
import math
from html import escape
from pathlib import Path

RESULTS, DOCS = Path("benchmarks/results"), Path("docs")
PAPER, SHEET, RULE, INK, QUIET = "#e6eedd", "#f0f5e9", "#a9c3a5", "#1d2b24", "#4a5c51"
READING, WRITING = "#33513f", "#5b8069"
LINES = ("#a86a1c", "#1f8a70", "#2458b8")  # one at a time, fixed batches, continuous
FONT = "ui-sans-serif, system-ui, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"
TITLE = "The same 32 requests with fixed and with continuous batching"


def text(x: float, y: float, words: str, size=14, color=INK, weight=400, anchor="start") -> str:
    style = f'font-size="{size}" fill="{color}" font-weight="{weight}" text-anchor="{anchor}"'
    return f'<text x="{x:.1f}" y="{y:.1f}" {style}>{escape(words)}</text>'


def rect(x: float, y: float, w: float, h: float, color: str, radius=0, border="none") -> str:
    box = f'x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{radius}"'
    return f'<rect {box} fill="{color}" stroke="{border}"/>'


def line(x1: float, y1: float, x2: float, y2: float) -> str:
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{RULE}"/>'


def picture(width: int, height: int, title: str, parts: list[str]) -> str:
    box = f'viewBox="0 0 {width} {height}" role="img" font-family="{FONT}"'
    head = f'<svg xmlns="http://www.w3.org/2000/svg" {box}><title>{escape(title)}</title>'
    return "\n".join([head, rect(0, 0, width, height, PAPER, 10), *parts, "</svg>"]) + "\n"


def seats() -> str:
    """Who sat where. Empty stretches are seats nobody could use."""
    results = json.loads((RESULTS / "8-seats" / "batching.json").read_text())["results"]
    _, fixed, continuous = results.values()
    width, left, right, row = 880, 74, 24, 24
    rides = fixed["rides"] + continuous["rides"]
    longest = max(r["off"] for r in rides)
    tick = 1 if longest <= 10 else 5
    end = tick * math.ceil(longest / tick)
    number = max(r["seat"] for r in rides) + 1
    scale = (width - left - right) / end
    panels = [
        ("Fixed batches of eight", fixed, "The next group waits until the slowest answer is done."),
        ("Continuous batching", continuous, "A free seat is taken in the next step."),
    ]
    out, y = [], 0
    for name, result, why in panels:
        seconds = max(r["off"] for r in result["rides"])
        out.append(text(24, y + 38, f"{name}: {seconds:.1f} seconds", 19, weight=700))
        out.append(text(24, y + 60, why, 14, QUIET))
        top = y + 74
        out.append(rect(24, top, width - 48, number * row, SHEET))
        for t in range(0, end + 1, tick):
            out.append(line(left + t * scale, top, left + t * scale, top + number * row))
        for i in range(number + 1):
            out.append(line(24, top + i * row, width - 24, top + i * row))
        for i in range(number):
            out.append(text(32, top + i * row + 16.5, f"Seat {i + 1}", 12, QUIET))
        for r in result["rides"]:
            x, at = left + r["on"] * scale, top + r["seat"] * row + 4
            out.append(rect(x, at, max(2, (r["off"] - r["on"]) * scale - 2), row - 8, WRITING, 2))
            out.append(rect(x, at, max(1.5, (r["first"] - r["on"]) * scale), row - 8, READING, 1))
        y = top + number * row + 8
    for t in range(0, end + 1, tick):
        words = f"{t} s" if t else "0"
        out.append(text(left + t * scale, y + 14, words, 12, QUIET, anchor="middle"))
    y += 42
    key = [
        (READING, "none", "Reading the prompt"),
        (WRITING, "none", "Writing the answer"),
        (SHEET, RULE, "Empty seat"),
    ]
    for i, (color, border, words) in enumerate(key):
        x = 24.5 + 160 * i
        out.append(rect(x, y - 10.5, 12, 12, color, 2, border))
        out.append(text(x + 20, y, words, 13, QUIET))
    return picture(width, y + 22, TITLE, out)


def load() -> str:
    """How long the unlucky ones wait: 95 of 100 requests get their first token sooner."""
    body = json.loads((RESULTS / "load_curve.json").read_text())
    waits = [[v["ttft_p95"] for v in r.values()] for r in body["results"].values()]
    rates = [float(r) for r in next(iter(body["results"].values()))]
    names = ["One at a time", f"Fixed batches of {body['load']['seats']}", "Continuous batching"]
    width, height, left, right, top, bottom = 880, 380, 58, 176, 84, 62
    # One at a time is far off the scale, so its line is allowed to leave at the top.
    highest = 1.2 * max(waits[1] + waits[2])
    tick = 1 if highest <= 6 else 2
    most = tick * math.ceil(highest / tick)

    def at(place: float, wait: float) -> tuple[float, float]:
        x = left + 30 + (width - left - right - 60) * place / (len(rates) - 1)
        return x, height - bottom - (height - top - bottom) * wait / most

    out = [
        text(24, 38, "Wait for the first token as traffic grows", 19, weight=700),
        text(24, 60, "Seconds that 95 of 100 requests stay under", 14, QUIET),
        rect(left, top, width - left - right, height - top - bottom, SHEET),
    ]
    for wait in range(0, most + 1, tick):
        _, y = at(0, wait)
        out.append(line(left, y, width - right, y))
        out.append(text(left - 10, y + 4, str(wait), 12, QUIET, anchor="end"))
    for i, rate in enumerate(rates):
        x, y = at(i, 0)
        out.append(text(x, y + 20, f"{rate:g}", 12, QUIET, anchor="middle"))
    middle = left + (width - left - right) / 2
    out.append(text(middle, height - 18, "Requests per second", 13, QUIET, anchor="middle"))
    for name, color, series in zip(names, LINES, waits):
        inside = [(i, w) for i, w in enumerate(series) if w <= most]
        points = [at(i, w) for i, w in inside]
        ends = points
        if len(inside) < len(series):
            i, w = inside[-1]
            ends = [*points, at(i + (most - w) / (series[i + 1] - w), most)]
        path = " ".join(f"{x:.1f},{y:.1f}" for x, y in ends)
        out.append(f'<polyline points="{path}" fill="none" stroke="{color}" stroke-width="2.5"/>')
        for x, y in points:
            dot = f'cx="{x:.1f}" cy="{y:.1f}" r="4.5" stroke="{SHEET}" stroke-width="2"'
            out.append(f'<circle {dot} fill="{color}"/>')
        x, y = ends[-1]
        if len(inside) < len(series):
            out.append(text(x + 14, y + 16, name, 14, color, 600))
            words = f"{series[i + 1]:.0f} s at {rates[i + 1]:g} a second, {series[-1]:.0f} s at 16"
            out.append(text(x + 14, y + 32, words, 13, QUIET))
        else:
            out.append(text(x + 40, y, name, 14, color, 600))
            words = f"{series[-1]:.1f} s" if series[-1] >= 1 else f"{series[-1]:.2f} s"
            out.append(text(x + 40, y + 18, words, 13, QUIET))
    return picture(width, height, "Wait for the first token as traffic grows", out)


if __name__ == "__main__":
    for name, draw in (("seats", seats), ("load", load)):
        (DOCS / f"{name}.svg").write_text(draw())
        print(DOCS / f"{name}.svg")
