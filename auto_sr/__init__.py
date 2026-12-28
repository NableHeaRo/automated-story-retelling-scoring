"""
auto-SR: Automated Scoring of Story Retelling
using language model embeddings.

Measures
--------
- Overall Recall Score (ORS)
- Segment-level correspondence values

References
----------
This implementation accompanies:

    Yoo, Y. R., Lim, Y., & Sung, J. E. Automated scoring of semantic recall
    and segment-level correspondence in aphasic story retelling using
    language model embeddings. Manuscript submitted for publication.

The scoring approach is adapted from:

    Herrmann, B. (2025). Language-agnostic, automated assessment of
    listeners' speech recall using large language models. Trends in
    Hearing, 29, Article 23312165251347131.
    https://doi.org/10.1177/23312165251347131

Sentence embeddings are computed with the Language-agnostic BERT Sentence
Embedding (LaBSE) model:

    Feng, F., Yang, Y., Cer, D., Arivazhagan, N., & Wang, W. (2022).
    Language-agnostic BERT sentence embedding. In Proceedings of the 60th
    Annual Meeting of the Association for Computational Linguistics
    (Vol. 1, pp. 878-891). https://doi.org/10.18653/v1/2022.acl-long.62

If you use this code, please cite all three references above.
"""

from .segmentation import segment_text
from .embedding import LaBSEEmbedder
from .similarity import (
    build_similarity_matrix,
    compute_ors,
    compute_segment_correspondence,
)
from .pipeline import score_retelling

__all__ = [
    "segment_text",
    "LaBSEEmbedder",
    "build_similarity_matrix",
    "compute_ors",
    "compute_segment_correspondence",
    "score_retelling",
]

__version__ = "0.2.0"
