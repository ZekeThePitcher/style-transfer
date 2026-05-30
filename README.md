# Neural Style Transfer

PyTorch implementation of neural style transfer using a pretrained VGG-19 backbone. This project includes two approaches — an iterative optimization method and a faster feed-forward network — allowing direct comparison of quality vs. speed tradeoffs.

---

## Approaches

### Iterative Optimization (`code/`)
The classical approach. A content image is optimized over multiple passes (200–300 epochs) to minimize a combined content and style loss computed using Gram matrices from VGG-19 feature layers. Slower but requires no training.

### Feed-Forward Network (`code/`)
A transformation network trained to apply a style in a single forward pass. Significantly faster at inference time after the network is trained. Based on the Johnson et al. fast style transfer approach.

---

## Repository Structure

```
style-transfer/
├── code/
│   ├── iterative_style_transfer.ipynb   # Iterative optimization implementation
│   └── feed_forward_style_transfer.ipynb  # Feed-forward network implementation
└── utils/
    └── download_dataset.ipynb           # Script to download the dataset
```

---

## Requirements

```
torch
torchvision
PIL
matplotlib
numpy
```

Install with:

```bash
pip install torch torchvision pillow matplotlib numpy
```

---

## Usage

### 1. Download the dataset
Run the notebook in `utils/` to download the required dataset.

### 2. Run iterative style transfer
Open `code/iterative_style_transfer.ipynb` and set your content image and style image paths. Run all cells.

### 3. Run feed-forward style transfer
Open `code/feed_forward_style_transfer.ipynb`. Train the transformation network first, then run inference on your content image.

---

## Results

Both implementations produce visible style transfer. The iterative approach offers more control over the content/style balance. The feed-forward network trades some flexibility for significantly faster inference — reducing style transfer from hundreds of epochs to a single pass.

---

## Acknowledgements

- VGG-19 pretrained weights via `torchvision.models`
- Style transfer methodology based on Gatys et al. (2015) and Johnson et al. (2016)
