# Dataset attribution

Alpaydin, E. & Kaynak, C. (1998). Optical Recognition of Handwritten Digits [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C50P49.

Original dataset: https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits
License: [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).

This project uses scikit-learn's [load_digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html), a 1,797-image subset corresponding to the original UCI test data. Images have 64 integer features, 0–16, and 10 class labels. We split that subset for a standalone educational experiment. In evaluation.json, the original representation for 450 selected images is serialized with labels and newly computed model probabilities. This is an adapted data export; the underlying dataset portions remain subject to CC BY 4.0. Model weights and predictions were generated locally. The dataset license does not grant a separate license to the project source code.
