# Street View house number recognition

Browser version of `svhn_digit_recognition.py`, using TensorFlow.js and h5wasm (loaded from jsDelivr).

## Deploy to GitHub Pages
1. Unzip, then upload the files (not the zip) to the root of a repository.
2. Settings → Pages → Deploy from a branch → `main`, `/ (root)`.

## Use
Choose `SVHN_single_grey1_1.h5` (datasets `X_train`, `y_train`, `X_test`, `y_test`), train a model, then read digits.
No data or trained weights are included, and trained models are lost on reload.
Results differ somewhat from the Python notebook (different random initialization and shuffling).
