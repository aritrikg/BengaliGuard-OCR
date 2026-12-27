# BengaliGuard-OCR

BengaliGuard-OCR transcribes annotated Bengali handwritten word crops with a CNN–Transformer and dual code-point and grapheme CTC heads. It includes fitted error scoring, optional second-view decoding, and finite-sample selective transcription with a human-review outcome. The package supports training, evaluation, predictor ablations, and matched recognizer comparisons.

Author: **Aritrik Ghosh**

## Start in Kaggle

1. Import `BengaliGuard_OCR_Kaggle.ipynb`.
2. Attach the official [BanglaWriting v1 converted dataset](https://data.mendeley.com/datasets/r43wkvdk4w/1). Attach only one converted variant.
3. Select a GPU accelerator and run the cells in order. The default run uses preinstalled packages already available in the Kaggle environment and does not contact PyPI.
4. Check the dataset audit and training-only memorization diagnostic. Full-corpus training starts after the diagnostic passes.
5. Download `BengaliGuard_research_results.zip` from the final cell for private analysis. Exported predictions and manifests may include transcripts or writer identifiers. Review them before redistribution.

The notebook embeds the same source and core tests as the standalone package. It defaults to real BanglaWriting, seed 17, a 60-epoch budget, batch cap 16, patience 10, and the original writer-disjoint split. Optional comparative runs remain off by default.

## Run locally

Use Python 3.10 or newer. Install a PyTorch build compatible with your operating system and GPU if needed, then install the remaining dependencies.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

### Prepare data

Download and unpack the official `converted.zip` to `data/converted`. The manifest generator preserves each writer in a single split. The cache saves equivalent grayscale word crops after decoding each page once.

```sh
python -m bengaliguard.cli prepare-banglawriting \
  --root data/converted --manifest runs/bw/manifest.csv \
  --cache-dir runs/bw/word_crops --duplicate-audit --seed 17
```

Expected result for the original converted corpus and filtering rules: 20,523 eligible crops from 260 writers. The train/dev/score-fit/calibration/test writer counts are 143/26/26/39/26. The manifest records absolute paths for the current runtime. Regenerate it when moving the dataset or cache.

### Train, evaluate, and audit

```sh
python -m bengaliguard.cli train \
  --manifest runs/bw/manifest.csv --out runs/bw/main_train \
  --architecture transformer --aux-weight 0.3 --epochs 60 \
  --batch 16 --patience 10 --seed 17

python -m bengaliguard.cli evaluate \
  --manifest runs/bw/manifest.csv \
  --checkpoint runs/bw/main_train/best.pt --out runs/bw/main_eval --seed 17

python -m bengaliguard.review \
  --eval-dir runs/bw/main_eval --out runs/bw/review.json
```

Evaluation exports a metrics table, score-fit and test predictions, reliability and risk–coverage plots, and the release policy. The audit reports paired writer-bootstrap intervals for Brier score and ECE differences versus confidence-only logistic scoring, the score-fit-only constant baseline when its inputs are available, and refinement changes, corrections and regressions. The audit also reads historical exports, with the constant baseline omitted when no raw score-fit file was saved.

The paper's original GPU run reported 19.92% test CER and 55.29% exact match on 2,127 held-out crops. Its certified automatic coverage was zero. These values describe the single documented run and can vary with seed, environment, or dependencies.

### Matched comparison for the manuscript

Train both models on the same manifest, with the same training budget, and evaluate both with raw decoding. M0 uses code-point CTC. M1 adds the auxiliary grapheme objective.

```sh
python -m bengaliguard.cli suite \
  --manifest runs/bw/manifest.csv --out runs/bw/matched \
  --models M0 M1 --seeds 17 31 73 --epochs 60 \
  --batch 16 --patience 10 --no-refinement
```

The suite reports per-seed metrics and paired writer-bootstrap intervals for CER, GER, WER, and exact-match error differences. Run the review command on each model's `eval` directory to compare the confidence-only and full scores with its transcriptions fixed. The suite trains each model for each seed and can require significant GPU time. Full-scale comparator outcomes will be generated when you run it.

### Other supported modes

- `python -m bengaliguard.cli --help` lists the manifest, training, evaluation, suite, and prediction commands.
- `evaluate --stress` enables corruption tests. `evaluate --external-manifest PATH` evaluates the test partition of a manifest using the same recognition unit.
- `prepare-csv` adapts a custom or BN-HTRd CSV using verified writer identifiers. See `examples/bn_manifest_template.csv`.
- `python -m bengaliguard.trocr_baseline --help` exposes an optional comparator. Install `transformers` and `safetensors` separately and supply a compatible checkpoint.
- `smoke-data` produces synthetic inputs for functional checks. Synthetic scores are separate from handwriting evaluation.

The risk policy's default is human review unless its sampling assumptions are supported and explicitly enabled. A missing threshold yields zero automatic coverage and undefined accepted error risk. For page inference, supply crop boxes and reading order using the page interface.

## Repository layout

```text
bengaliguard/                   Python implementation
tests/                          Unit and integration tests
examples/                       Example manifest input
BengaliGuard_OCR_Kaggle.ipynb     Self-contained notebook
requirements.txt                Local dependencies
CITATION.cff                    Software citation metadata
```

## Upload to GitHub

Extract the ZIP and open the `BengaliGuard-OCR` folder. Create an empty GitHub repository and upload the folder contents so this README sits at the repository root. Git users can initialize a repository in that folder, commit the files, add their GitHub remote, and push. The ZIP contains source, configuration and an example CSV. Dataset images, trained weights, per-crop outputs and dataset-derived manifests are excluded. Dataset terms apply separately. A source-code license has not been selected in this release.
