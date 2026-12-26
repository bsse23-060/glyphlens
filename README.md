# GlyphLens ✳
**Handwriting recognition without the black box.** A browser-first machine vision notebook that lets you draw digits, compare two small ML models and investigate real held-out mistakes.

**[Live interactive demo](https://bsse23-060.github.io/glyphlens/)** · [GitHub repository](https://github.com/bsse23-060/glyphlens/)

![GlyphLens desktop studio](docs/studio.png)

## Explore
- Open a local PNG, JPEG or WebP (up to 2 MB) of a single digit. Choose dark-on-light or light-on-dark ink; images stay in the browser, are contrasted against the median perimeter shade, cropped and reduced to the same 8×8 representation. This is not validated camera OCR. Blank/invalid images do not replace the current input.
- Draw with mouse or touch; preview the 8-by-8 representation used by the classifiers. Expand the pixel editor to modify each input cell with mouse or keyboard (arrows to move; Space/Enter to cycle intensity).
- Toggle logistic regression versus a 32-unit neural network. Both produce ten class scores using compact, exported weights and transparent JavaScript inference.
- Inspect per-digit precision and recall derived from the selected classifier's confusion matrix, and compare the other classifier's top score.
- Filter a real held-out sample gallery by errors or model disagreement; select a confusion-matrix cell or sample to investigate.
- No cloud scoring API or user data collection. The static web app works on any static server.

## Genuine evaluation

Stratified, seeded 75/25 split of 1,797 8×8 images provided by scikit-learn, yielding 1,347 training and 450 held-out images. Both classifiers saw exactly the same training split; no test-driven hyperparameter search.

| Model | Accuracy | Macro F1 | Log loss | Errors / 450 |
|---|---:|---:|---:|---:|
| Logistic regression | 96.22% | .96199 | .16155 | 17 |
| 64→32→10 MLP (ReLU) | 97.11% | .97100 | .14948 | 13 |

These results describe the **internal split**, not accuracy on arbitrary browser handwriting or the original UCI writer-disjoint benchmark. The gallery includes all 450 held-out images (not just successes), and model probabilities are not calibrated or evidence of correctness.

## Run locally

Requires Python 3.11+ and Node 20+ for tests. Python dependencies are only required to regenerate trained assets / run browser tests.

```sh
python -m http.server 8000 --bind 127.0.0.1
# open http://localhost:8000
node --test tests/inference.test.mjs
python -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/train.py
python -m pip install playwright
python -m playwright install --with-deps chromium
python tests/browser.py
```

Windows: set the two thread-count environment variables in PowerShell before running the trainer if desired.

Browser tests run headless; set `PLAYWRIGHT_CHANNEL=chrome` to use an installed Chrome instead, or `CHROMIUM_PATH` for an explicit Chromium executable. Set `UPDATE_SCREENSHOTS=1` to regenerate the documentation screenshots; normal tests do not change them.

The GitHub Pages source can be set to the repository root. No compilation step.

## Architecture

```
UCI digits subset → stratified split → train models (Python)
                        │                       │
                        │                  exported JSON weights
                        └──── held-out labels & scores ───┐
                                                            ▼
Browser canvas → crop/resize to 64 values → dense layers → softmax
                                      │                     │
                                      └─ grayscale pixels  └─ comparison / error explorer
```

See [model card](docs/model-card.md), [dataset attribution](assets/DATA.md), and [evaluation and model assets](assets). Python-to-JavaScript parity tests compare both classifiers' probabilities on every held-out image and recompute the reported confusion/accuracy. Image import, blank image rejection, drawing and gallery actions are covered by headless Chromium tests.

## Design & provenance

Original paper-and-ink interface inspired by the tactile sketchpad workflow and interactive ML notebook conventions. Built with AI assistance, then executed and tested; numerical results come from the included training script, not estimated or fabricated. No proprietary visual assets.

## A 90-second investigation
1. Filter the gallery to *Models disagree* and choose a digit.
2. Switch classifiers. Check which score changed, then expand **Which pixels matter?** to view 64 single-pixel erasure experiments. An orange cell decreases the fixed original top score; a teal cell increases it. The diagram displays percentage-point differences rather than a confidence estimate.
3. Compare the same input using the keyboard pixel editor. The original sample label is removed as soon as you edit it. Use the confusion matrix to check how common a mistake actually is.

The occlusion demo adapts the perturbation idea in [Zeiler & Fergus (ECCV 2014)](https://arxiv.org/abs/1311.2901) to 8-by-8 dense classifiers. It is a local score sensitivity analysis, not their convolutional-network visualization method: erasing a pixel may create an unrealistic input, and effects need not combine additively. No model is retrained.
