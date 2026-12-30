"""Render training logs to a six-panel PNG using the existing OpenCV dependency."""

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np


def read_jsonl(path):
    if not path.is_file():
        return []
    with path.open() as file:
        return [json.loads(line) for line in file if line.strip()]


def series(rows, key):
    points = []
    for row in rows:
        x, y = row.get("step"), row.get(key)
        if x is not None and y is not None and math.isfinite(x) and math.isfinite(y):
            points.append((x, y))
    return points


def evaluation_series(logdir):
    rows = []
    for path in (logdir / "evals").glob("log*.json"):
        data = json.loads(path.read_text())
        step = data.get("training_step")
        if step is None:
            # Older evaluation logs only contain the evaluation number.
            step = round(float(path.stem[3:]) * 50000)
        rows.append({"step": step, "score": data.get("mean reward")})
    return sorted(series(rows, "score"))


def step_label(value):
    if value >= 1_000_000:
        return f"{value / 1_000_000:.3g}M"
    if value >= 1000:
        return f"{value / 1000:.3g}k"
    return f"{value:.0f}"


def put_text(img, text, xy, scale=0.56, color=(65, 65, 65), thickness=1):
    cv2.putText(img, text, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color,
                thickness, cv2.LINE_AA)


def draw_panel(img, x, y, width, height, title, detail, points, max_step,
               color, scatter=False):
    cv2.rectangle(img, (x, y), (x + width, y + height), (255, 255, 255), -1)
    put_text(img, title, (x + 22, y + 31), 0.75, (35, 40, 45), 2)
    put_text(img, detail, (x + 22, y + 54), 0.48)
    left, right = x + 82, x + width - 25
    top, bottom = y + 78, y + height - 46

    if not points:
        put_text(img, "No samples yet", (left + 20, (top + bottom) // 2), 0.7)
        return

    values = np.asarray(points, dtype=np.float64)
    low, high = float(values[:, 1].min()), float(values[:, 1].max())
    padding = (high - low) * 0.07 if high > low else max(abs(low) * 0.08, 0.01)
    low, high = low - padding, high + padding
    for fraction in np.linspace(0, 1, 5):
        py = round(bottom - fraction * (bottom - top))
        px = round(left + fraction * (right - left))
        cv2.line(img, (left, py), (right, py), (230, 233, 236), 1)
        cv2.line(img, (px, top), (px, bottom), (230, 233, 236), 1)
        label = f"{low + fraction * (high - low):.3g}"
        size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)[0]
        put_text(img, label, (left - size[0] - 8, py + 4), 0.45)
        label = step_label(max_step * fraction)
        size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)[0]
        put_text(img, label, (px - size[0] // 2, bottom + 21), 0.45)
    cv2.line(img, (left, top), (left, bottom), (160, 165, 170), 1)
    cv2.line(img, (left, bottom), (right, bottom), (160, 165, 170), 1)

    # Keep rendering bounded even on very long runs; the JSONL retains all samples.
    if len(values) > 20000:
        values = values[np.linspace(0, len(values) - 1, 20000, dtype=int)]
    coords = np.column_stack((
        left + values[:, 0] / max_step * (right - left),
        bottom - (values[:, 1] - low) / (high - low) * (bottom - top),
    )).round().astype(np.int32)
    if scatter or len(coords) == 1:
        for px, py in coords:
            cv2.circle(img, (int(px), int(py)), 2, color, -1, cv2.LINE_AA)
    else:
        cv2.polylines(img, [coords], False, color, 2, cv2.LINE_AA)


def save_training_graphs(rundir):
    rundir = Path(rundir)
    logdir = rundir / "logs"
    training = read_jsonl(logdir / "training.jsonl")
    episodes = read_jsonl(logdir / "episodes.jsonl")
    evals = evaluation_series(logdir)
    # BGR colors (OpenCV).
    panels = [
        ("Reward", "Shaped return per completed episode", series(episodes, "reward"), (183, 104, 35), True),
        ("Mean reward", "Shaped return: rolling mean of 100 episodes", series(episodes, "mean_reward"), (183, 104, 35), False),
        ("Score", "Raw game points per completed episode", series(episodes, "score"), (92, 145, 44), True),
        ("Mean score", "Raw game points: rolling mean of 100 episodes",
         series(episodes, "mean_score") or series(training, "mean_episode_score"), (92, 145, 44), False),
        ("Loss", "Most recent minibatch Huber loss at each report", series(training, "loss"), (58, 95, 209), False),
        ("Evaluation scores", "Raw score from each evaluation episode", evals, (175, 70, 127), False),
    ]
    max_step = max([1] + [row["step"] for row in training]
                   + [x for _, _, points, _, _ in panels for x, _ in points])
    img = np.full((1200, 1600, 3), (244, 246, 248), dtype=np.uint8)
    put_text(img, f"Training metrics - {rundir.name}", (28, 43), 1.0, (35, 40, 45), 2)
    put_text(img, f"Training step: {max_step:,}  |  All horizontal axes show training steps", (28, 69), 0.56)
    for i, (title, detail, points, color, scatter) in enumerate(panels):
        draw_panel(img, 24 + (i % 2) * 784, 92 + (i // 2) * 365,
                   768, 349, title, detail, points, max_step, color, scatter)
    output = rundir / "training_graphs.png"
    temporary = rundir / "training_graphs.tmp.png"
    if not cv2.imwrite(str(temporary), img):
        raise OSError(f"Unable to write {temporary}")
    temporary.replace(output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rundir", type=Path, help="Run directory, e.g. output/runs/run5")
    print(save_training_graphs(parser.parse_args().rundir))
