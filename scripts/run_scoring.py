#!/usr/bin/env python3
"""
Command-line interface for auto-SR.

Usage
-----

Single participant (story and recall can be given as text or as paths to
.txt files):

    python scripts/run_scoring.py single \\
        --story examples/example_story.txt \\
        --recall examples/example_recall.txt \\
        --id P01 \\
        --outdir results/

Batch mode (score many participants against one story from a CSV):

    python scripts/run_scoring.py batch \\
        --story examples/example_story.txt \\
        --recall-csv examples/example_recalls.csv \\
        --outdir results/

The recall CSV must have an "id" column and a "recall_text" column, and
may optionally have a "group" column (e.g., "HA" / "PWA"), which adds group
means to the plot of segment-level correspondence values.
"""

from __future__ import annotations

import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from auto_sr import LaBSEEmbedder, score_retelling
from auto_sr.visualize import plot_segment_values


def _read_text_or_path(value: str) -> str:
    """Treat `value` as a file path if it exists on disk, else as raw text."""
    if os.path.isfile(value):
        with open(value, "r", encoding="utf-8-sig") as f:
            return f.read().strip()
    if value.lower().endswith(".txt"):
        raise FileNotFoundError(f"File not found: {value}")
    return value


def _score_and_save(pid, story_text, recall_text, args, embedder):
    """Score one recall and save its matrix, heatmap, and segment table."""
    result = score_retelling(
        story_text,
        recall_text,
        num_segments=args.num_segments,
        overlap_ratio=args.overlap_ratio,
        embedder=embedder,
        plot=True,
        plot_save_path=os.path.join(args.outdir, f"{pid}_similarity_matrix.png"),
        plot_title=f"Semantic Similarity Matrix: {pid}",
    )
    plt.close(result["fig"])

    n = len(result["segment_values"])
    numbers = range(1, n + 1)

    pd.DataFrame(
        result["z_matrix"],
        index=[f"story_{i}" for i in numbers],
        columns=[f"recall_{i}" for i in numbers],
    ).to_csv(os.path.join(args.outdir, f"{pid}_z_matrix.csv"))

    pd.DataFrame({
        "segment": numbers,
        "correspondence_value": result["segment_values"],
        "story_segment": result["story_segments"],
        "recall_segment": result["recall_segments"],
    }).to_csv(os.path.join(args.outdir, f"{pid}_segments.csv"), index=False, encoding="utf-8-sig")

    return result


def _score_row(pid, result, group=None):
    """One output row: id, (group), ORS, seg_1 ... seg_n."""
    row = {"id": pid}
    if group is not None:
        row["group"] = group
    row["ORS"] = result["ORS"]
    for i, value in enumerate(result["segment_values"], start=1):
        row[f"seg_{i}"] = value
    return row


def run_single(args):
    story_text = _read_text_or_path(args.story)
    recall_text = _read_text_or_path(args.recall)
    os.makedirs(args.outdir, exist_ok=True)

    result = _score_and_save(args.id, story_text, recall_text, args, LaBSEEmbedder())
    pd.DataFrame([_score_row(args.id, result)]).to_csv(
        os.path.join(args.outdir, f"{args.id}_scores.csv"), index=False
    )

    print(f"ID: {args.id}")
    print(f"  ORS = {result['ORS']:.3f}")
    print("  Segment-level correspondence values:")
    for i, value in enumerate(result["segment_values"], start=1):
        print(f"    segment {i:>2} = {value:.3f}")
    print(f"Saved outputs to: {args.outdir}")


def run_batch(args):
    story_text = _read_text_or_path(args.story)
    df = pd.read_csv(args.recall_csv, dtype={"id": str}, encoding="utf-8-sig")

    required_cols = {"id", "recall_text"}
    if not required_cols.issubset(df.columns):
        raise ValueError(f"--recall-csv must contain columns {sorted(required_cols)}, got {list(df.columns)}")
    if df["id"].isna().any() or df["id"].duplicated().any():
        raise ValueError("Every row of --recall-csv needs its own id.")
    empty = df.loc[df["recall_text"].isna(), "id"].tolist()
    if empty:
        raise ValueError(f"recall_text is empty for: {', '.join(empty)}")
    has_group = "group" in df.columns
    if has_group and df["group"].isna().any():
        raise ValueError("group is empty for some rows. Fill it in or remove the column.")

    os.makedirs(args.outdir, exist_ok=True)

    embedder = LaBSEEmbedder()
    records, values = [], {}
    groups = {} if has_group else None

    for _, row in df.iterrows():
        pid = row["id"]
        result = _score_and_save(pid, story_text, str(row["recall_text"]), args, embedder)
        group = str(row["group"]) if has_group else None
        if has_group:
            groups[pid] = group
        records.append(_score_row(pid, result, group))
        values[pid] = result["segment_values"]
        print(f"[{pid}] ORS = {result['ORS']:.3f}")

    pd.DataFrame(records).to_csv(os.path.join(args.outdir, "summary_scores.csv"), index=False)
    fig, _ax = plot_segment_values(
        values, groups=groups,
        save_path=os.path.join(args.outdir, "segment_values_plot.png"),
    )
    plt.close(fig)
    print(f"Saved outputs to: {args.outdir}")


def main():
    options = argparse.ArgumentParser(add_help=False)
    options.add_argument("--story", required=True,
                         help="Path to the original story (.txt), or the story text itself")
    options.add_argument("--outdir", default="results", help="Output directory (default: results)")
    options.add_argument("--num-segments", type=int, default=10,
                         help="Number of segments for story and recall (default: 10, as in the study)")
    options.add_argument("--overlap-ratio", type=float, default=0.2,
                         help="Overlap ratio between adjacent segments (default: 0.2, as in the study)")

    parser = argparse.ArgumentParser(description="auto-SR: Automated Scoring of Story Retelling")
    subparsers = parser.add_subparsers(dest="command", required=True)

    single_parser = subparsers.add_parser("single", parents=[options], help="Score one participant")
    single_parser.add_argument("--recall", required=True,
                               help="Path to the recall transcript (.txt), or the transcript text itself")
    single_parser.add_argument("--id", default="participant", help="Participant ID (used for output filenames)")
    single_parser.set_defaults(func=run_single)

    batch_parser = subparsers.add_parser("batch", parents=[options], help="Score many participants from a CSV")
    batch_parser.add_argument("--recall-csv", required=True,
                              help="CSV with columns: id, recall_text, [group]")
    batch_parser.set_defaults(func=run_batch)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
