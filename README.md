# auto-SR: Automated Scoring of Story Retelling

Code for the automated measures of story retelling described in:

> Yoo, Y. R., Lim, Y., & Sung, J. E. *Automated scoring of semantic recall and segment-level correspondence in aphasic story retelling using language model embeddings*. Manuscript submitted for publication.

The approach is adapted from Herrmann (2025). Given the original story and a transcript of a person's retelling, the code returns two types of measures:

| Measure | What it shows | How it is calculated |
| --- | --- | --- |
| **Overall Recall Score (ORS)** | How much of the story is recalled, wherever it appears in the retelling | Average of the highest value in each row (story segment) of the similarity matrix |
| **Segment-level correspondence values** | Where along the story the correspondence between the story and the recall weakens | The diagonal values of the similarity matrix, one for each story segment |

This is a research tool, **not** a clinical diagnostic instrument.

## How it works

1. **Segmentation.** The story and the recall are each divided into 10 segments of approximately equal length, based on the number of space-delimited words, with a 20% overlap between adjacent segments.
2. **Sentence embedding.** Each segment is encoded into a 768-dimensional vector with LaBSE (Feng et al., 2022; Hugging Face model `sentence-transformers/LaBSE`).
3. **Similarity matrix.** Spearman correlations are calculated between all story and recall segments and transformed to Fisher's *z*, giving a 10 × 10 matrix (rows: story segments, columns: recall segments).
4. **Measures.** ORS and the 10 segment-level correspondence values are taken from this matrix.

## Installation

Requires Python 3.9 or later.

```bash
git clone https://github.com/NableHeaRo/automated-story-retelling-scoring.git
cd automated-story-retelling-scoring
pip install -r requirements.txt
```

The first run downloads the LaBSE model (about 1.8 GB) from Hugging Face.

## Usage

The files in `examples/` are placeholders that show the expected format. Replace their contents with your own story and transcripts first.

### Command line

One participant:

```bash
python scripts/run_scoring.py single \
    --story examples/example_story.txt \
    --recall examples/example_recall.txt \
    --id P01 \
    --outdir results/
```

Several participants, from a CSV file with the columns `id`, `recall_text`, and (optional) `group`:

```bash
python scripts/run_scoring.py batch \
    --story examples/example_story.txt \
    --recall-csv examples/example_recalls.csv \
    --outdir results/
```

To change the number of segments, add, for example, `--num-segments 8`.

### Python

```python
from auto_sr import LaBSEEmbedder, score_retelling

story_text = open("examples/example_story.txt", encoding="utf-8").read()
recall_text = open("examples/example_recall.txt", encoding="utf-8").read()

embedder = LaBSEEmbedder()  # reuse this when scoring many recalls
result = score_retelling(story_text, recall_text, embedder=embedder)

result["ORS"]             # Overall Recall Score
result["segment_values"]  # segment-level correspondence values (segments 1 to 10)
result["z_matrix"]        # 10 x 10 matrix of Fisher's z values
```

## Output files

| File | Contents |
| --- | --- |
| `P01_scores.csv` (single) or `summary_scores.csv` (batch) | One row per participant: `ORS` and `seg_1` to `seg_10` (segment-level correspondence values) |
| `P01_segments.csv` | The text of each story segment and recall segment, with its correspondence value |
| `P01_z_matrix.csv` | The full similarity matrix |
| `P01_similarity_matrix.png` | Heatmap of the matrix, with the cells used for each measure marked |
| `segment_values_plot.png` (batch) | Segment-level correspondence values across the story, with group means if `group` is given |

`P01_segments.csv` contains the participant's words. Check your ethics approval before sharing it.

## Interpreting the measures

- **ORS** does not depend on the order in which story content is recalled.
- **Segment-level correspondence values** compare segments at the same relative position. Because each recall is divided according to its own word count, a value can be lower when earlier content has been omitted or compressed, when content not in the story has been added, or when story events are recalled out of order. The values show *where* correspondence weakens, not *why*. Read them together with the transcript, using `P01_segments.csv`.

## Preparing transcripts

- The code does not perform speech-to-text. In the study, transcripts were generated automatically and then corrected manually before scoring.
- Use plain text (UTF-8) with words separated by spaces. Line breaks do not affect the scores.
- LaBSE supports more than 100 languages, but the study examined these measures only in Korean-speaking people with aphasia and healthy adults, with one story.

## Repository structure

```
auto_sr/
  segmentation.py   divide a text into overlapping segments
  embedding.py      LaBSE sentence embeddings
  similarity.py     similarity matrix, ORS, segment-level correspondence values
  pipeline.py       score_retelling(): all steps in one call
  visualize.py      plots
scripts/
  run_scoring.py    command-line interface
examples/           input templates
```

## Citation

If you use this code, please cite:

```bibtex
@unpublished{yoo_autosr,
  title  = {Automated Scoring of Semantic Recall and Segment-Level Correspondence in Aphasic Story Retelling Using Language Model Embeddings},
  author = {Yoo, Yae Rin and Lim, Yoonseob and Sung, Jee Eun},
  note   = {Manuscript submitted for publication}
}

@article{herrmann2025,
  title   = {Language-agnostic, automated assessment of listeners' speech recall using large language models},
  author  = {Herrmann, Bj{\"o}rn},
  journal = {Trends in Hearing},
  volume  = {29},
  pages   = {23312165251347131},
  year    = {2025},
  doi     = {10.1177/23312165251347131}
}

@inproceedings{feng2022labse,
  title     = {Language-agnostic {BERT} Sentence Embedding},
  author    = {Feng, Fangxiaoyu and Yang, Yinfei and Cer, Daniel and Arivazhagan, Naveen and Wang, Wei},
  booktitle = {Proceedings of the 60th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)},
  pages     = {878--891},
  year      = {2022},
  doi       = {10.18653/v1/2022.acl-long.62}
}
```

## License

[TBD]

## Authors

Yae Rin Yoo<sup>a,b</sup>, Yoonseob Lim<sup>b</sup>, Jee Eun Sung<sup>a,c,d,*</sup>

<sup>a</sup> Department of Communication Disorders, Ewha Womans University, Seoul, Republic of Korea<br>
<sup>b</sup> Intelligence and Interaction Research Center, Korea Institute of Science and Technology, Seoul, Republic of Korea<br>
<sup>c</sup> Department of Brain and Cognitive Sciences, Ewha Womans University, Seoul, Republic of Korea<br>
<sup>d</sup> Ewha Brain Institute, Ewha Womans University, Seoul, Republic of Korea

## Contact

Yae Rin Yoo (leader9390@ewhain.net)
