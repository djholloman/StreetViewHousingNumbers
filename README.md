# Street View House Number Recognition

Reading digits from Google Street View images with neural networks. The best model, a convolutional network, reaches **91% accuracy on 18,000 test images**.

**[Try the live demo](https://djholloman.github.io/StreetViewHousingNumbers/)**: train the models in your browser, then have one read a test image or your own photo.

<!-- Add a screenshot: save it as screenshot.png in the repository root, then remove the comment markers around the next line.
![The app after training a model](screenshot.png)
-->

## The problem
Street View captures enormous numbers of house numbers, too many to label by hand. This project compares fully connected networks (ANNs) with convolutional networks (CNNs) for classifying single digits (0–9) from 32×32 grayscale images.

## Results
Measured in the Python notebook (TensorFlow/Keras), with 42,000 training images (20% held out for validation).

| Model | Design | Parameters | Test accuracy |
|---|---|---|---|
| ANN 1 | 2 hidden dense layers | 68,010 | 67% |
| ANN 2 | 5 hidden dense layers, dropout, batch norm | 310,250 | 77% |
| CNN 1 | 2 convolution layers | 267,306 | 86% |
| CNN 2 | 4 convolution layers, dropout, batch norm | 164,362 | **91%** |

**Takeaways**
- Both CNNs beat both ANNs, since convolutions keep the spatial layout that flattening throws away.
- CNN 2 was the most accurate CNN while using about 40% fewer parameters than CNN 1.
- CNN 2 still scores higher in training (95%) than in validation (91%), so there is room to reduce overfitting.

## Read more
- [Project report (PDF)](svhn_project_report.pdf)
- [Notebook](svhn_digit_recognition.ipynb)

## Built with
Python, TensorFlow/Keras and scikit-learn for the analysis. JavaScript, TensorFlow.js and h5wasm for the web app.

## Run it locally
```bash
git clone https://github.com/djholloman/StreetViewHousingNumbers.git
cd StreetViewHousingNumbers
python3 -m http.server
```
Then open http://localhost:8000.

The app loads the built-in data from `data/`. You can also choose your own `.h5` file containing `X_train`, `y_train`, `X_test` and `y_test`. Browser results differ somewhat from the notebook, and trained models are lost on reload.

## Data
Grayscale subset of the [Street View House Numbers (SVHN) dataset](http://ufldl.stanford.edu/housenumbers/) (Netzer et al., 2011), provided there for non-commercial use. Pixel values are rounded to whole numbers.

## Project report

<details>
<summary><strong>View the full report</strong></summary>
<br>
<a href="svhn_project_report.pdf">
  <img src="svhn_project_report.png" alt="SVHN Digit Recognition project report by Daniel Holloman" width="800">
</a>
</details>

[Download the PDF](svhn_project_report.pdf)
