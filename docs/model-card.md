# Model card: GlyphLens

**Intended use:** educational exploration of classic digit classifiers and model errors; not production OCR, handwriting evaluation, identity verification or consequential recognition.

**Dataset:** see assets/DATA.md. The UCI original dataset was curated from normalized handwriting bitmaps. load_digits contains its 1,797-image test subset. Therefore our random stratified 75/25 split of that subset (random_state=42) is independent at the image-row level, not necessarily writer-disjoint. Do not compare the numbers directly to published results on the full original split.

**Training:** scale each input feature by 16. LogisticRegression(C=1,max_iter=1000); MLPClassifier(hidden_layer_sizes=(32,), activation=relu, solver=lbfgs, alpha=.01,max_iter=800). Both use random_state=42. No test-based parameter tuning. The trained model JSON stores dense weight matrices (inputs × outputs) and biases; hidden layers apply ReLU, then numerically stable softmax. Rounded weights (10 decimal places) reproduce scikit-learn probabilities within 1e-7 and the same labels on all 450 held-out rows.

**Results:** logistic regression 433/450, MLP 437/450. Macro F1 and log loss are in the README and evaluation.json. The neural model misclassifies 13 examples, including two 0→4 and two 5→9; the linear baseline misclassifies 17, including four 8→1. The gallery preserves all errors. These counts do not imply a statistically significant improvement. Browser predictions for the raw held-out samples are verified against Python.

**Freehand domain shift:** the browser crops a high-resolution ink bounding box, preserves aspect ratio, fits within a centered 7×7 field and supersamples 64 pixels. This is different from NIST-based original preprocessing. Browser strokes, symbols, multiple digits, shapes, differing writing styles and noise are unvalidated; softmax values can be overconfident. Empty input avoids classification, but nonempty nonsense is not automatically rejected. No confidence threshold claims reliability.

**Privacy:** only fixed JSON assets are loaded; drawing is processed locally; no external inference, analytics, upload, storage or personalized training.

**Reproducibility:** dependencies pinned in requirements.txt; training procedure and evaluation are code-generated. Different BLAS/OS versions may produce minor numerical differences. Use node parity tests against regenerated assets. See README for reproducibility instructions.
