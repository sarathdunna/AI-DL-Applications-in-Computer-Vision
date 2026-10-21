# AlexNet-style CNN on MNIST (PyTorch)

An AlexNet-style convolutional neural network built in **PyTorch**. It is trained and tested on a chosen pair of MNIST digits (for example, 1 vs 2).

## Model

| Stage | Layers |
|---|---|
| Features | Conv 1→32 → Conv 32→64 → MaxPool → Conv 64→96 → Conv 96→64 → Conv 64→32 → MaxPool (all 3×3, ReLU) |
| Classifier | Dropout → Linear 1568→2048 → Dropout → Linear 2048→1024 → Linear 1024→10 |

A 28×28 image becomes a 32×7×7 feature map after the two pooling layers, and is then flattened to 1,568 features for the classifier.

## Run it

```bash
pip install torch torchvision
python "DL Applications in Computer Vision.py" 1 2 4
```

Arguments: `<digit> <digit> <epochs>`. The two digits must be different and between 0 and 9. MNIST is downloaded automatically to `./data` on the first run. The script prints the test accuracy (%) after the last epoch.

Example result: digits 1 vs 2 with 4 epochs reach **97.11%** test accuracy on CPU in about 2 minutes. A single epoch is not enough; it stays near 52%.

Training uses the first 20,000 MNIST training images and tests on the first 1,000 test images, filtered to the two chosen digits. Settings: SGD with lr 0.01, batch size 16, seed 42; runs on a GPU if one is available.

## Files

| File | Description |
|---|---|
| `DL Applications in Computer Vision.py` | Model, data loading, training and evaluation |
| `DL Applications in Computer Vision.pdf` | Write-up |
| `data.zip` | Archived copy of the MNIST data |

**Tech:** Python, PyTorch, torchvision
