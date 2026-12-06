# FontLens

FontLens takes a cropped line of text and ranks the three closest matches from 21 fonts. It uses a small ResNet trained on text rendered with Pillow.

## Try it

The trained weights are included. From a terminal with Python 3.10 or newer, run the commands below. The second `fontlens` in `cd fontlens/fontlens` is the folder that contains the Python code.

```bash
git clone https://github.com/haneshaB/fontlens.git
cd fontlens/fontlens
python -m pip install -r requirements.txt
python -m src.predict --demo "The quick brown fox" --font Lora
```

For your own image, crop around one line of text in a single font and pass the file path.

```bash
python -m src.predict path/to/text-crop.png
```

## The experiment

The model takes a 64 × 192 grayscale image. The training data contains 126,000 renders with changes in text, size, rotation, blur, noise and background. The synthetic test split contains another 16,800 renders from the same generator, using a separate seed. [Sample renders](fontlens/assets/sample_grid.png)

| Metric | Bundled model |
| --- | ---: |
| Top-1 accuracy | 99.87% |
| Top-3 accuracy | 100% |
| Macro F1 | 0.9987 |

DM Sans and Poppins, and Carlito and Fira Sans, were among the most frequent mix-ups. Accuracy on real photos is unmeasured. For fonts outside the 21 classes, the model still returns its closest matches from that list. [Metrics](fontlens/results/metrics.json) · [Confusion matrix](fontlens/results/confusion_matrix.png) · [Misclassified crops](fontlens/results/misclassified_examples.png)

To generate the dataset and retrain the model, use the [training instructions](fontlens/README.md) or [notebook](fontlens/FontLens_training.ipynb).
