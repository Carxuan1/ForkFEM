"""Portable, read-only impact reports. The final JSON publishes a complete run."""

from __future__ import annotations

import csv
from pathlib import Path
from uuid import uuid4

import numpy as np

from .impact import Impact, simulate
from .queue import encode


def plot(report):
    """A static SVG built solely from sampled numbers and fixed labels."""
    h = {k: np.array(v) for k, v in report["history"].items()}
    t = h["time_s"] * 1e6
    summary = report["summary"]
    elements = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 810" '
        'width="1120" height="810" font-family="Arial, sans-serif" fill="#19303e">',
        '<title>Rigid sphere on a clamped plate | sampled time histories</title>',
        '<rect width="1120" height="810" fill="#f6f8f9"/>',
    ]

    def label(x, y, body, size=14, color="#19303e", anchor="start", weight=400):
        elements.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
                        f'font-weight="{weight}" text-anchor="{anchor}">{body}</text>')

    label(40, 44, "ForkFEM   /   Normal impact", 27, weight=700)
    label(40, 73, "Clamped plate   ·   Rigid sphere   ·   Positive z upwards   ·   Time in µs")
    label(1080, 44, f'{summary["peak_force_n"]:.4g} N peak', 23, "#006b65", "end", 700)
    label(1080, 73, f'{len(t)} samples   /   {report["steps"]} steps', anchor="end")
    panels = [
        ("Normal contact force  /  N", [("Ball", h["force_n"])]),
        ("Top surface at center  /  µm", [("Plate", h["center_m"] * 1e6)]),
        ("Ball displacement  /  µm", [("Ball", h["ball_m"] * 1e6)]),
        ("Energy  /  µJ", [
            ("Plate", (h["strain_j"] + h["plate_kinetic_j"]) * 1e6),
            ("Ball", h["ball_kinetic_j"] * 1e6),
            ("Contact", h["contact_j"] * 1e6),
            ("Total", h["total_j"] * 1e6),
        ]),
    ]
    colors = {"Ball": "#006e68", "Plate": "#3656ac", "Contact": "#ac4b16", "Total": "#243341"}
    separation = summary["first_separation_s"]
    for i, (title, curves) in enumerate(panels):
        left, top = 32 + 536 * (i % 2), 100 + 324 * (i // 2)
        elements.append(f'<rect x="{left}" y="{top}" width="520" height="308" '
                        'rx="12" fill="white" stroke="#dce5e9"/>')
        label(left + 20, top + 33, title, 18, weight=700)
        if len(curves) > 1:
            for j, (name, _) in enumerate(curves):
                label(left + 210 + j * 75, top + 33, name, 13, colors[name], weight=700)
        x, y, w, height = left + 84, top + 60, 408, 202
        lo = min(0, *(v.min() for _, v in curves))
        hi = max(0, *(v.max() for _, v in curves))
        if hi == lo:
            hi = lo + 1
        for j in range(5):
            row = y + height * j / 4
            elements.append(f'<path d="M{x} {row}h{w}" stroke="#dfe7eb"/>')
            label(x - 10, row + 4, f"{hi - (hi - lo)*j/4:.3g}", 12, anchor="end")
            label(x + w*j/4, y + height + 25, f"{t[-1]*j/4:.4g}", 12, anchor="middle")
        if separation is not None:
            marker = x + w * separation * 1e6 / t[-1]
            elements.append(f'<path d="M{marker} {y}v{height}" stroke="#a34b25" '
                            'stroke-dasharray="4 4"/>')
        for name, values in curves:
            coords = zip(x + w*t/t[-1], y + height*(hi - values)/(hi - lo))
            points = " ".join(f"{a:.2f},{b:.2f}" for a, b in coords)
            elements.append(f'<polyline stroke="{colors[name]}" stroke-width="2.3" '
                            f'fill="none" stroke-linejoin="round" points="{points}"/>')
    note = ("No separation observed" if separation is None
            else f"Dashed line   /   first sampled separation at {separation*1e6:.4g} µs")
    label(40, 778, note, 14, "#994216")
    label(1080, 778, "Synthetic elastic model   ·   No experimental validation", anchor="end")
    return "\n".join([*elements, "</svg>"])


def run_impact(case=Impact(), *, root=".forkfem", backend="cpu", stride=None, pool=None):
    report = simulate(case, backend=backend, stride=stride, pool=pool)
    uid = uuid4().hex
    directory = Path(root).resolve() / "impacts" / uid
    if directory.resolve() != directory:
        raise ValueError("unexpected output location")
    directory.mkdir(parents=True, exist_ok=False)
    h = report["history"]
    with (directory / "history.csv").open("x", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(h)
        writer.writerows(zip(*h.values(), strict=True))
    (directory / "plot.svg").write_text(plot(report), encoding="utf-8")
    temp = directory / "impact.tmp"
    temp.write_text(encode(report) + "\n", encoding="utf-8")
    temp.rename(directory / "impact.json")
    return {
        "id": uid, "backend": backend, "steps": report["steps"], "dt_s": report["dt_s"],
        "stride": report["stride"], "summary": report["summary"], "physics": report["physics"],
        "directory": str(directory), "files": ["impact.json", "history.csv", "plot.svg"],
    }
