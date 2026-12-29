# Street View house number recognition

Browser version of `svhn_digit_recognition.py`, using TensorFlow.js and h5wasm (loaded from jsDelivr).

## Deploy to GitHub Pages
1. Unzip, then upload the files (not the zip) to the root of a repository.
2. Settings → Pages → Deploy from a branch → `main`, `/ (root)`.

## Use
The built-in data (42,000 training and 18,000 test images in `data/`) loads automatically.
You can also choose your own `.h5` file with `X_train`, `y_train`, `X_test`, `y_test`.
Keep the `data` folder next to `index.html`. To preview locally, run `python3 -m http.server`; opening the file directly will not load the data.

Built-in images: grayscale subset of SVHN (Netzer et al., 2011), http://ufldl.stanford.edu/housenumbers/, provided there for non-commercial use.
Pixels are rounded to whole numbers. Trained models are lost on reload, and results differ somewhat from the Python notebook.
