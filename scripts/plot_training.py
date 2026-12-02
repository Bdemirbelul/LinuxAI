"""Write an SVG of measured epoch losses from a training JSONL log."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def epochs(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        row = json.loads(line)
        if row.get("phase") == "epoch":
            rows.append(row)
    return rows


def polyline(points: list[tuple[float, float]]) -> str:
    return " ".join(f"{x:.2f},{y:.2f}" for x, y in points)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", type=Path, default=Path("metrics/sprint4_a.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("metrics/sprint4_a_curves.svg"))
    args = parser.parse_args()
    rows = epochs(args.log)
    if not rows:
        raise SystemExit(f"no epoch rows in {args.log}")
    width, height = 720, 420
    left, right, top, bottom = 64, 24, 28, 48
    plot_w = width - left - right
    plot_h = height - top - bottom
    xs = [int(row["epoch"]) for row in rows]
    series = {
        "train loss": [float(row["train_loss"]) for row in rows],
        "val loss": [float(row["val_loss"]) for row in rows],
    }
    ymin = 0.0
    ymax = max(max(values) for values in series.values()) * 1.05
    xmin, xmax = min(xs), max(xs)

    def px(epoch: int) -> float:
        if xmax == xmin:
            return left + plot_w / 2
        return left + (epoch - xmin) / (xmax - xmin) * plot_w

    def py(value: float) -> float:
        return top + (ymax - value) / (ymax - ymin) * plot_h

    colors = {"train loss": "#1f4e79", "val loss": "#b85c38"}
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{left}" y="18" font-family="Segoe UI, sans-serif" font-size="14">Experiment A epoch losses from {args.log.as_posix()}</text>',
    ]
    for tick in range(5):
        value = ymax * tick / 4
        y = py(value)
        lines.append(f'<line x1="{left}" y1="{y:.2f}" x2="{width - right}" y2="{y:.2f}" stroke="#e6e6e6"/>')
        lines.append(f'<text x="8" y="{y + 4:.2f}" font-family="Segoe UI, sans-serif" font-size="11">{value:.2f}</text>')
    for name, values in series.items():
        points = [(px(epoch), py(value)) for epoch, value in zip(xs, values)]
        lines.append(f'<polyline fill="none" stroke="{colors[name]}" stroke-width="2" points="{polyline(points)}"/>')
    lines.append(f'<text x="{left}" y="{height - 16}" font-family="Segoe UI, sans-serif" font-size="12">epoch {xmin} to {xmax}</text>')
    legend_x = width - 160
    for index, name in enumerate(series):
        y = 36 + index * 18
        lines.append(f'<line x1="{legend_x}" y1="{y}" x2="{legend_x + 18}" y2="{y}" stroke="{colors[name]}" stroke-width="2"/>')
        lines.append(f'<text x="{legend_x + 24}" y="{y + 4}" font-family="Segoe UI, sans-serif" font-size="12">{name}</text>')
    lines.append("</svg>")
    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {args.output} from {len(rows)} epoch rows")


if __name__ == "__main__":
    main()
