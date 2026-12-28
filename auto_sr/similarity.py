"""
Semantic similarity matrix and automated measures (Overall Recall Score and
segment-level correspondence values) for the auto-SR pipeline.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr


def build_similarity_matrix(story_embeddings: np.ndarray, recall_embeddings: np.ndarray) -> np.ndarray:
    """Build the Fisher-z-transformed semantic similarity matrix.

    For each pair of (story segment, recall segment) embeddings, a
    Spearman correlation is computed and then Fisher z-transformed.

    Parameters
    ----------
    story_embeddings : np.ndarray, shape (n_story_segments, dim)
    recall_embeddings : np.ndarray, shape (n_recall_segments, dim)

    Returns
    -------
    np.ndarray, shape (n_story_segments, n_recall_segments)
        Row i, column j is the Fisher-z semantic similarity between story
        segment i and recall segment j.
    """
    n_story = story_embeddings.shape[0]
    n_recall = recall_embeddings.shape[0]

    z = np.zeros((n_story, n_recall))
    for i in range(n_story):
        for j in range(n_recall):
            corr, _ = spearmanr(story_embeddings[i], recall_embeddings[j])
            z[i, j] = corr

    # Fisher z-transform; clip to avoid +/-inf at r = +/-1
    return np.arctanh(np.clip(z, -0.999999, 0.999999))


def compute_ors(z_matrix: np.ndarray) -> float:
    """Compute the Overall Recall Score (ORS).

    For each story segment (row), the maximum Fisher z value across all
    recall segments is taken, and ORS is the average of these maximum
    values. Each story segment is matched with its most similar recall
    segment wherever that segment occurs in the recall, so ORS does not
    depend on the order in which story content is recalled.

    Parameters
    ----------
    z_matrix : np.ndarray, shape (n_story_segments, n_recall_segments)
        Fisher z matrix from `build_similarity_matrix`.

    Returns
    -------
    float
    """
    return float(np.mean(np.max(z_matrix, axis=1)))


def compute_segment_correspondence(z_matrix: np.ndarray) -> np.ndarray:
    """Return the segment-level correspondence values.

    These are the diagonal elements of the similarity matrix: the Fisher z
    value between each story segment and the recall segment at the same
    relative position (e.g., story segment 1 and recall segment 1).

    A value can be lower when the content of a story segment appears at a
    different position in the recall, for example, when earlier content has
    been omitted or compressed, when content not in the story has been
    added, or when story events are recalled out of order. The values
    should therefore not be read as a measure of event order.

    Parameters
    ----------
    z_matrix : np.ndarray, shape (n_segments, n_segments)
        Fisher z matrix from `build_similarity_matrix`. Must be square
        (same number of story and recall segments).

    Returns
    -------
    np.ndarray, shape (n_segments,)
        Element i is the value for story segment i + 1.
    """
    if z_matrix.shape[0] != z_matrix.shape[1]:
        raise ValueError(
            "compute_segment_correspondence expects a square matrix (equal "
            f"number of story and recall segments); got shape {z_matrix.shape}."
        )
    return np.diag(z_matrix).copy()
