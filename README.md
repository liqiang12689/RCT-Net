# RCT-Net
We developed RCT-Net, an ROI-guided CNN–Transformer network that uses an intracranial mask to define the region of interest (ROI), ResNet-18 to extract global appearance and spatial features, and a two-layer Transformer with four attention heads to model interactions among spatial regions.
# ResNet-18 + Transformer for Binary Image Classification

This project includes a ResNet-18 classifier with a spatial Transformer branch for binary image classification. The application also provides an auxiliary-supervision variant intended for controlled experiments.

> **Development status:** The complete implementation and supporting code are under active development and will continue to be updated. This document describes the current implementation in this repository.

## Model variants

The training model factory exposes three related variants:

| Model key | Classification path | Auxiliary branch |
| --- | --- | --- |
| `resnet18_transformer` | Concatenate pooled ResNet features and Transformer spatial features, then classify | No |
| `resnet18_transformer_only` | Classify from Transformer spatial features only | No |
| `resnet18_transformer_aux` | Concatenate pooled ResNet and Transformer features, then classify | Yes; supervised during training |

The auxiliary-supervision model is `ResNet18TransformerAuxiliary`. Its `aux_weight` is configurable; the project experiment discussed in this repository uses `0.7`.

## Architecture

For a 224 × 224 RGB input, the model follows these steps:

1. **ResNet-18 feature extraction.** The ImageNet classification head is removed. The CNN produces a 512-channel spatial feature map (7 × 7 at the default input size).
2. **Spatial token projection.** Each spatial feature vector is projected from 512 to 256 dimensions. A learnable 7 × 7 positional embedding is added.
3. **Transformer encoding.** Two Transformer encoder layers process the 49 spatial tokens. Each layer uses 4 attention heads, a 1,024-dimensional feed-forward layer, GELU activation, and dropout of 0.1.
4. **Feature fusion.** The spatial tokens are layer-normalized and mean-pooled to a 256-dimensional vector. This vector is concatenated with the 512-dimensional global average-pooled CNN feature.
5. **Main classifier.** The 768-dimensional fused feature passes through a dropout/linear/ReLU/dropout/linear head and produces two class logits.
6. **Auxiliary Transformer classifier (auxiliary variant only).** A separate linear head maps the 256-dimensional Transformer feature to two class logits. It is used as a training constraint; inference and checkpoint selection use the main fused classifier output.

The Transformer operates on spatial features produced by the ResNet-18 CNN. It is not a standalone image-patch Transformer.

## Training objective

For the auxiliary variant, the training loss is:

```text
total_loss = main_cross_entropy + lambda * transformer_branch_cross_entropy
```

The main cross-entropy is computed from the fused classifier logits. The branch cross-entropy is computed from the auxiliary Transformer classifier logits. With `lambda = 0.7`, the branch loss contributes a weighted training constraint. The two logits are **not averaged or ensembled** for prediction; evaluation uses the fused main head.

The other two model variants do not use this auxiliary loss.

## Input preprocessing

The current application training path uses the following defaults for this model:

- RGB input resized to 224 × 224.
- ImageNet normalization: mean `(0.485, 0.456, 0.406)` and standard deviation `(0.229, 0.224, 0.225)`.
- Optional ImageNet initialization for the ResNet-18 backbone.
- When random augmentation is enabled, training images are horizontally flipped with probability 0.5. Validation and final evaluation do not apply this random flip.
- Optional mask-based ROI cropping is available in the application data pipeline when paired masks are supplied.

Patient/object grouping and train/validation/test proportions are determined by the selected application training protocol. For the standard ultrasound protocol, dataset A is grouped and split into train, validation, and internal-test sets; dataset B can be supplied as independent external validation data. The external set must not be used for training or model selection.

## Using the model in the application

1. Open **Tools & Results → Custom Training**.
2. Select binary image classification.
3. Choose **ResNet18 + Transformer (fusion + auxiliary branch supervision)**, corresponding to `resnet18_transformer_aux`.
4. Set the auxiliary loss weight to `0.7` for the stated experiment, or choose another value for a separately recorded experiment.
5. Configure the image data, group definition, split protocol, input preprocessing, and execution device.
6. Start training. The application records the run artifacts and selects the checkpoint using the main fused classifier according to the active training protocol.

The `resnet18_transformer` and `resnet18_transformer_only` options can be used as architectural comparisons. Keep data splits, preprocessing, optimizer settings, and evaluation protocol consistent when comparing variants.

## Implementation locations

- Model definitions and model factory: `src/medpost/training_models.py`
- Training setup, normalization, and loss integration: `src/medpost/training.py`
- Dataset decoding and random training augmentation: `src/medpost/training_input.py`

## Scope and limitations

- The model is a project implementation for binary classification, not a claim of reproducing a paper's complete experimental pipeline.
- The auxiliary head adds a training loss. Deployment predictions are made by the fused main classifier.
- The default architecture expects RGB inputs and two output classes. Changing input size is supported by positional-embedding interpolation, but the default training recipe is 224 × 224.
- Results depend on data quality, patient-level grouping, class balance, preprocessing, and the chosen evaluation protocol.

## License and attribution

This README documents the implementation included in this project. Check the repository's dependency licenses and any upstream component notices before redistributing a software bundle or pretrained weights.
