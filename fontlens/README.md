# FontLens: Typeface Recognition from Images with a ResNet

> **"What font is this?"** FontLens looks at an image of a line of text and predicts which of **21 typefaces** it was set in.
> It is a small-scale take on font-identification tools like WhatTheFont and on the **DeepFont** research paper.

![sample training images](assets/sample_grid.png)

*Synthetic training images: each row is one font, rendered with random text, noise, blur, rotation, gradients and JPEG artifacts.*

---

## 1. Problem

Designers often see a font they like in a poster, screenshot or photo and want to know what it is. Doing this by eye is slow and needs expert knowledge. We treat it as an **image classification** problem:

- **Input:** a grayscale image of a line of text (64 × 192 px)
- **Output:** a probability for each of 21 typefaces; we report the top-1 and top-3 guesses

## 2. Dataset: synthetic data generation (`src/generate_data.py`)

No labelled real-world dataset exists for this font set, so we **generate the data ourselves**, which is also how DeepFont got most of its training data. For each font we render random words, random letter strings and mixed-case text, then degrade the images so the model learns *letter shapes*, not rendering details.

**Rendering-time degradations (CPU, baked into the dataset):**

| Augmentation | Why |
|---|---|
| Random font size and position | Text appears at any scale and place |
| Small rotation (±4°) | Photos and scans are rarely perfectly straight |
| Gaussian blur | Out-of-focus or low-resolution sources |
| Gaussian noise | Camera sensor noise |
| JPEG compression (quality 30 to 85) | Screenshots and web images |
| Gradient backgrounds, random contrast, 15% inverted | Real backgrounds are not plain white |

**Training-time augmentation (on the GPU, new every epoch):** random scale (0.85 to 1.12), rotation, slight shear and translation, brightness and contrast jitter, extra noise, 10% inversion, and **cutout** (hiding a random patch so the model can't rely on a single letter). The affine transform is corrected for the 3:1 aspect ratio so rotations stay true angles and don't turn upright text into fake italics.

| Split | Images per font | Total |
|---|---|---|
| Train | 6,000 | 126,000 |
| Validation | 600 | 12,600 |
| Test | 800 | 16,800 |

Each split uses a different random seed, so test images (text and distortions) are never seen during training. Generation runs in parallel on all CPU cores.

**The 21 fonts** (all open-source, SIL OFL) were chosen to include **deliberately hard look-alike groups**:

| Group | Fonts |
|---|---|
| Neo-grotesque / humanist sans | Roboto, OpenSans, LiberationSans (Arial-like), Carlito (Calibri-like), SourceSans3, FiraSans |
| Geometric sans | Poppins, Montserrat, DMSans |
| Serif | LiberationSerif (Times-like), Caladea (Cambria-like), Lora, CrimsonText, Cardo, Gelasio, Bitter (slab) |
| Monospace | AnonymousPro, LiberationMono (Courier-like) |
| Display | Anton, ArchivoBlack, ComicRelief |

## 3. Model: FontResNet (`src/model.py`)

A ResNet-style CNN (**~7.8M parameters**) adapted to wide, short text images:

```
Input 1×64×192
 → Stem: Conv3×3 s2 (32) → Conv3×3 (64)                  32×96
 → Stage 1:  2 × BasicBlock(64)                          32×96
 → Stage 2:  2 × BasicBlock(128), first stride 2          16×48
 → Stage 3:  2 × BasicBlock(256), first stride 2           8×24
 → Stage 4:  2 × BasicBlock(384), first stride 2           4×12
 → Global Average Pooling → Dropout(0.3) → Linear(21)
```
- **Residual connections** let a deeper network train stably. The last BatchNorm in each block is zero-initialised, so every block starts as an identity mapping.
- **Global average pooling** makes predictions less sensitive to where the text sits in the image.
- A small plain CNN (`--model small`, ~0.5M params) is included as a **baseline** for comparison.

## 4. Training (`src/train.py`)

| Setting | Value |
|---|---|
| Optimiser | AdamW, weight decay 5e-4 (not applied to BatchNorm/bias) |
| LR schedule | OneCycle, max LR 3e-3, 15% warm-up, cosine decay |
| Loss | Cross-entropy with label smoothing 0.1 |
| Batch size / epochs | 256 / 40, early stopping with patience 12 |
| Precision | Mixed precision (bf16 autocast) on GPU, channels-last memory layout |
| Regularisation | Data augmentation, dropout 0.3, gradient clipping (5.0) |
| Checkpoint | Best validation accuracy, saved to `results/fontlens_best.pt` |

**Engineering note:** the full uint8 dataset (~1.9 GB) is loaded straight into GPU memory and augmented there in batches. That removes the CPU data-loading bottleneck, which is especially slow on Windows, and keeps the GPU fully used.

## 5. Results

<!-- RESULTS:START -->
Held-out test set: **16,800 images** (800 per font), generated with a different random seed and never seen in training.

| Metric | Score |
|---|---|
| **Top-1 accuracy** | **99.9%** (random guess = 4.8%) |
| **Top-3 accuracy** | **100.0%** |
| Macro F1 | 0.999 |
| Model | `resnet`, 7,768,437 parameters, best epoch 40 |

- Most fonts are recognised perfectly. The few remaining errors are all between look-alike sans-serifs (DMSans/Poppins, Carlito/FiraSans, Montserrat/SourceSans3, Roboto/OpenSans).

**Most common confusions** (share of that font's test images):

| True font | Predicted as | Rate |
|---|---|---|
| DMSans | Poppins | 0.4% |
| Carlito | FiraSans | 0.4% |
| Montserrat | SourceSans3 | 0.2% |
| SourceSans3 | Montserrat | 0.1% |
| Roboto | OpenSans | 0.1% |
| Roboto | DMSans | 0.1% |

**How to read these numbers.** The test images are new, but they come from the *same synthetic generator* as the training data, so 99.9% measures how well the model separates these 21 fonts under our simulated distortions. Accuracy on real-world photos (perspective, textures, busy backgrounds) would be lower; see Limitations.

**Training curves.** Validation loss ends *below* training loss because training uses label smoothing and heavy on-the-fly augmentation (cutout, inversion, noise), which makes the training batches harder than the clean validation images. Validation accuracy kept improving until the last epoch, as the learning rate decayed.

![training curves](results/training_curves.png)
![confusion matrix](results/confusion_matrix.png)
![misclassified examples](results/misclassified_examples.png)
<!-- RESULTS:END -->

## 6. How to run

### Requirements
- Python 3.10+
- An NVIDIA GPU is recommended (developed on an RTX 5070). It also runs on a CPU, just slowly.

```bash
git clone https://github.com/<your-username>/fontlens.git
cd fontlens

# PyTorch with CUDA. RTX 50-series (Blackwell) cards need the CUDA 12.8+ build:
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

### Pipeline
```bash
python -m src.generate_data     # ~155k images; a few minutes on a multi-core CPU
python -m src.train             # 40 epochs on the GPU
python -m src.evaluate          # test metrics + plots, updates README
python -m src.predict --demo "The quick brown fox" --font Lora
python -m src.predict path/to/your_text_crop.png
```
Or run **`FontLens_training.ipynb`**, which does the same steps and also works on Google Colab.

Useful flags: `--quick` (tiny smoke test on any machine), `--epochs N`, `--batch_size N`, `--model small`, and `--n_train N` for data generation.

## 7. Project structure
```
fontlens/
├── fonts/                    # 21 OFL font files, one per class
├── src/
│   ├── config.py             # paths and default hyperparameters
│   ├── generate_data.py      # parallel synthetic dataset generation
│   ├── model.py              # FontResNet + baseline FontNet
│   ├── train.py              # GPU-resident data, GPU augmentation, AMP training loop
│   ├── evaluate.py           # metrics, confusion matrix, error analysis, README update
│   └── predict.py            # inference on any image / demo text
├── FontLens_training.ipynb   # end-to-end notebook (local GPU or Colab)
├── results/                  # checkpoint, metrics, plots (after training)
└── assets/                   # sample images for this README
```

## 8. Limitations and future work
- **Domain gap:** trained only on synthetic images. Real photos with perspective, textures or busy backgrounds will be harder. Next steps: fine-tune on a small set of real crops, or add unsupervised domain adaptation as in DeepFont.
- **Scale:** 21 classes. Real font recognisers handle thousands. That calls for **metric learning** (embeddings + nearest neighbour), so new fonts can be added without retraining.
- **Weights and styles:** each family is rendered at one weight. Weight and style (bold, italic) could be a second prediction head.
- **Text detection:** the user must crop the text line. A text detector (e.g. CRAFT / EAST) would make this automatic.

## 9. References
- Wang, Z. et al. *DeepFont: Identify Your Font from An Image.* ACM Multimedia 2015.
- He, K. et al. *Deep Residual Learning for Image Recognition.* CVPR 2016.
- Smith, L. & Topin, N. *Super-Convergence: Very Fast Training of Neural Networks Using Large Learning Rates (OneCycle).* 2017.
- Fonts from Google Fonts and the Liberation / Crosextra projects, all under the SIL Open Font License.
