# Training FontLens

For a quick prediction using the saved model, see the [project README](../README.md).

## Reproduce the run

Run these commands from the folder containing `src/` and `requirements.txt`. For GPU training, install a [PyTorch build for your CUDA setup](https://pytorch.org/get-started/locally/) before installing the other dependencies.

```bash
python -m pip install -r requirements.txt
python -m src.generate_data
python -m src.train
python -m src.evaluate
```

The [training notebook](FontLens_training.ipynb) runs the same steps. Training replaces the local checkpoint and evaluation refreshes the report below. To check the pipeline on a CPU, add `--quick` to generation and use `--quick --model small --cpu` for training. For GPU runs that run out of memory, try training with `--batch_size 128`.

## Data and model

The generator renders 21 fonts, with 6,000 training images, 600 validation images and 800 test images per font. Each split uses its own seed. The renderer varies the wording and applies effects such as rotation, blur, noise and JPEG compression. During training, the model also sees random crops of the image masked out and small changes to geometry and contrast. [Generator](src/generate_data.py) · [Font files and sources](fonts/README.md)

The default model has eight residual blocks followed by global average pooling and a 21-class output layer. Training uses AdamW, a OneCycle learning-rate schedule and label smoothing. The saved checkpoint comes from the epoch with the best validation accuracy. [Model](src/model.py) · [Training settings](src/config.py)

## Evaluation output

These results measure synthetic images from the same renderer. The bundled checkpoint has only been scored on that data.

<!-- RESULTS:START -->
The synthetic test split contains 16,800 images.

| Metric | Score |
|---|---|
| Top-1 accuracy | 99.87% |
| Top-3 accuracy | 100.00% |
| Macro F1 | 0.9987 |
| Model | `resnet`, 7,768,437 parameters, best epoch 40 |

[Training curves](results/training_curves.png) · [Confusion matrix](results/confusion_matrix.png) · [Per-font metrics](results/classification_report.txt)

Most common mistakes by share of each true font's test images. [Misclassified crops](results/misclassified_examples.png)

| True font | Predicted as | Rate |
|---|---|---|
| DMSans | Poppins | 0.4% |
| Carlito | FiraSans | 0.4% |
| Montserrat | SourceSans3 | 0.2% |
| SourceSans3 | Montserrat | 0.1% |
| Roboto | OpenSans | 0.1% |
| Roboto | DMSans | 0.1% |
<!-- RESULTS:END -->

## References

- Wang et al., *DeepFont: Identify Your Font from An Image* (2015).
- He et al., *Deep Residual Learning for Image Recognition* (2016).
- Smith and Topin, *Super-Convergence: Very Fast Training of Neural Networks Using Large Learning Rates* (2017).
