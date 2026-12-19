# Ingredient Detection from Photos

Finding salad ingredients in one photo: a linear probe on a frozen pretrained Vision Transformer (ViT).

CS 310 (Python for Data Science), Bellevue College, Fall 2026 · Vyany Pinzón

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Vyany-BC/CS310-Practical_Project/blob/main/Pinzon_Vyany_Practical_Project.ipynb)

## What it is

A photo of fruits and vegetables goes in; a list of which of 36 ingredients appear in it comes out. This is the first step of a tool that would suggest salad recipes from what you have at home (a small recipe demo is at the end of the notebook).

**Research question:** with only about 2,900 training images, can a linear probe on frozen ViT features find ingredients better than a linear model of the same size trained from scratch on raw pixels?

## Headline results

| Model | F1, test collages | F1, my 84 real photos (36 classes) |
|---|---|---|
| **Linear probe on ViT** | **0.752** | **0.565** |
| Raw-pixel baseline (same size, 27,684 parameters) | 0.166 | 0.128 |

- Probe ROC-AUC on test collages: 0.957 (the pixel baseline: 0.576, close to guessing).
- Training with added noise helps when images are noisy (F1 0.612 vs 0.520 at noise 0.20) at no cost on clean images.
- Most errors are between look-alike classes (bell pepper / capsicum / paprika, corn / sweetcorn). Merging them raises F1 from 0.752 to 0.800.
- Real photos are harder than collages (items touching, other backgrounds, items outside the 36 classes).

## Method

1. **Data:** public Food and Vegetables image dataset (Hugging Face, 36 classes): 3,465 images, deduplicated to 2,911.
2. **Multi-ingredient training images:** composed 2×2 collages of 2–4 different ingredients, split 70/15/15 (stratified, seed 42) with no image shared across splits.
3. **Model:** frozen ViT (`google/vit-base-patch16-224`) gives 768 features; a new layer outputs 36 sigmoid probabilities (27,684 trainable parameters).
4. **Tuning:** weight decay by 5-fold cross-validation, early stopping and decision threshold on validation, then one final evaluation on test.
5. **External test:** 84 photos I took and labeled by hand (in `photos/`, labels in `labels.csv`), recording background, touching items, and items outside the 36 classes. Never used for training.

## Files

| File | What it is |
|---|---|
| `Pinzon_Vyany_Practical_Project.ipynb` | Full notebook: EDA, splitting, model, evaluation, error analysis |
| `photos/` | My 84 real photos (external test set) |
| `labels.csv` | Ingredients, background, and notes for each photo |

## How to run

1. Click the **Open in Colab** badge above.
2. Choose **Runtime → Change runtime type → GPU** (feature extraction takes about 7 minutes on a GPU).
3. Run **Runtime → Restart and run all**. The training images load from a cached copy; the first full load of the original dataset takes about 30 minutes.

## Limitations

- My 84 photos cover only 16 of the 36 classes, so real-photo results speak only about those classes.
- With 84 photos, one image changes a score by a point or more.
- The model cannot say "something else" for items outside the 36 classes.
