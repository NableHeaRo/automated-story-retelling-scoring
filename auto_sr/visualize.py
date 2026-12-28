"""
Plotting utilities for the auto-SR pipeline.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import matplotlib
matplotlib.use("Agg")  # safe default for headless / batch use
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle


def plot_similarity_matrix(
    z_matrix: np.ndarray,
    title: str = "Semantic Similarity Matrix",
    save_path: Optional[str] = None,
    cmap: str = "GnBu",
):
    """Plot the story-by-recall semantic similarity (Fisher z) heatmap.

    Rows are story segments and columns are recall segments. Red dotted
    boxes mark the maximum value in each row (averaged into ORS), and
    orange boxes mark the diagonal (segment-level correspondence values).

    Parameters
    ----------
    z_matrix : np.ndarray, shape (n_segments, n_segments)
    title : str
    save_path : str, optional
        If given, the figure is also saved to this path.
    cmap : str

    Returns
    -------
    (fig, ax) : matplotlib Figure and Axes
    """
    n_story, n_recall = z_matrix.shape

    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(z_matrix, cmap=cmap, aspect="equal")

    ax.set_xticks(range(n_recall))
    ax.set_yticks(range(n_story))
    ax.set_xticklabels(range(1, n_recall + 1))
    ax.set_yticklabels(range(1, n_story + 1))

    for i in range(min(n_story, n_recall)):
        ax.add_patch(Rectangle((i - 0.46, i - 0.46), 0.92, 0.92, fill=False,
                               edgecolor="#F28E2B", linewidth=2))
    for i, j in enumerate(np.argmax(z_matrix, axis=1)):
        ax.add_patch(Rectangle((j - 0.36, i - 0.36), 0.72, 0.72, fill=False,
                               edgecolor="#D62728", linewidth=1.8, linestyle=":"))

    ax.set_title(title)
    ax.set_xlabel("Recall segments")
    ax.set_ylabel("Story segments")
    ax.legend(
        handles=[
            Line2D([], [], color="#D62728", linestyle=":", linewidth=1.8,
                   label="Row maximum (averaged into ORS)"),
            Line2D([], [], color="#F28E2B", linewidth=2,
                   label="Segment-level correspondence value"),
        ],
        loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, frameon=False,
    )

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Fisher's z")

    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300)

    return fig, ax


def plot_segment_values(
    segment_values: Dict[str, np.ndarray],
    groups: Optional[Dict[str, str]] = None,
    group_colors: Optional[Dict[str, str]] = None,
    title: str = "Segment-Level Correspondence Values",
    save_path: Optional[str] = None,
):
    """Plot segment-level correspondence values across story segments.

    Thin lines are individual participants. Thick lines are means, with
    error bars of +/-1 standard error.

    Parameters
    ----------
    segment_values : dict
        Mapping of participant ID -> 1D array of segment-level
        correspondence values (length = n_segments).
    groups : dict, optional
        Mapping of participant ID -> group label (e.g., "HA" / "PWA"). If
        omitted, all participants are treated as one group.
    group_colors : dict, optional
        Mapping of group label -> matplotlib color. By default, "HA" is
        green and "PWA" is blue.
    title : str
    save_path : str, optional

    Returns
    -------
    (fig, ax) : matplotlib Figure and Axes
    """
    if not segment_values:
        raise ValueError("`segment_values` is empty -- nothing to plot.")

    if groups is None:
        groups = {pid: "All participants" for pid in segment_values}
    labels = sorted(set(groups.values()))

    colors = {"HA": "#2E8B57", "PWA": "#1565C0"}
    spare = iter(["#6A1B9A", "#8D6E63", "#455A64", "#AD1457"])
    for label in labels:
        if label not in colors:
            colors[label] = next(spare, "gray")
    if group_colors:
        colors.update(group_colors)

    n_seg = len(next(iter(segment_values.values())))
    x = np.arange(1, n_seg + 1)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    for label in labels:
        arr = np.vstack([v for pid, v in segment_values.items() if groups[pid] == label])
        for row in arr:
            ax.plot(x, row, color=colors[label], alpha=0.2, linewidth=1)
        se = arr.std(axis=0, ddof=1) / np.sqrt(len(arr)) if len(arr) > 1 else None
        ax.errorbar(x, arr.mean(axis=0), yerr=se, color=colors[label], linewidth=2.5,
                    marker="o", capsize=3, elinewidth=1.2, label=f"{label} (n = {len(arr)})")

    ax.set_xlabel("Story segment")
    ax.set_ylabel("Segment-level correspondence value (Fisher's z)")
    ax.set_title(title)
    ax.set_xticks(x)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300)

    return fig, ax
