# CNN vs Transfer Learning for Butterfly Image Classification

Classifying 75 butterfly species from images, comparing a CNN trained from scratch against transfer learning with a pretrained ResNet18.

## Results

| Approach | Validation accuracy | Epochs |
|---|---|---|
| Custom CNN from scratch | ~63-64% | 40 |
| ResNet18, frozen backbone | ~84.5% | 40 |
| ResNet18, layer4 fine-tuned | ~91.6% | +15 |

Fine-tuning the last ResNet block beat the from-scratch CNN by a wide margin and the frozen backbone by about 7 points.

## Why this project

I wanted to understand not just how to build a CNN, but why transfer learning is usually the better choice on a small dataset. So instead of jumping straight to a pretrained model, I built three versions and compared them directly.

## Dataset

[Butterfly Image Classification](https://www.kaggle.com/datasets/phucthaiv02/butterfly-image-classification) from Kaggle. 6,499 labeled images across 75 species, split 75/25 into train and validation sets.

## Approach

**1. Custom CNN from scratch**
Three conv blocks (conv → pool → relu), a small classifier head, trained on 64x64 images. First version overfit badly (training accuracy near 99%, validation stuck around 50%). Fixed with data augmentation, normalization, and dropout.

**2. Transfer learning, frozen ResNet18 backbone**
Loaded a pretrained ResNet18, froze every layer except a new final classification layer sized for 75 classes, trained only that layer.

**3. Fine-tuning**
Unfroze the last ResNet block (`layer4`) and continued training at a much smaller learning rate, letting the model's highest-level features adapt specifically to butterfly patterns.

## What I learned

- A small CNN trained from scratch overfits fast on a dataset this size. Augmentation, normalization, and dropout closed most of the gap, but it still capped out well below transfer learning.
- Transfer learning gets a big head start because the pretrained features (edges, textures, general shapes) don't need to be relearned from a small dataset, only the classifier head does.
- Freezing/unfreezing order matters: freeze before replacing the final layer, or the new layer gets frozen too.
- When working with two models in the same notebook, double check the optimizer is actually pointed at the model you're training. I hit this bug myself, the training loop ran with no errors, but the model never updated because the optimizer was bound to the wrong one.
- Fine-tuning deeper layers after a frozen backbone plateaus is a reasonable way to push further, at the cost of more overfitting risk since more parameters become trainable.

## Running it

```bash
pip install -r requirements.txt
```

Open `butterfly_classifier.ipynb` and run top to bottom. Update the `image_dir` and CSV path at the top to point at wherever you've downloaded the dataset.

## Notes

Used AI assistance (Claude) while building this, mainly for debugging PyTorch shape errors and reviewing training loops for bugs. Every fix was verified by rerunning and checking the actual output, not just accepted as-is. A few real bugs came up along the way (an optimizer bound to the wrong model being the sneakiest one), which turned out to be a useful lesson in why you always want to look at the numbers, not just whether the code runs without errors.
