---
license: mit
---

# Supervised hybrid ResNet-50 / ViT-S with an ImageNet-1k linear head

A hybrid of the first three stages of a ResNet-50 and 8 ViT-S blocks, trained supervised from scratch on ImageNet-1k, with a newly trained linear classification head for the 1000 ImageNet-1k classes, packaged for Brain-Score. The convolutional stem computes local features up to stride 16 and the transformer blocks integrate them across the image, with receptive fields that grow from block to block.

## Model Details

### Model Description

The backbone was trained supervised on ImageNet-1k for 300 epochs in the neuro-jepas project (experiment `hybrid_r50vits_supervised_in1k`), with the DeiT-S recipe but without repeated augmentation. It turns each 224 × 224 image into a 14 × 14 grid of 196 tokens with the stages `conv1`, `layer1`, `layer2` and `layer3` of a ResNet-50 and a 1 × 1 projection to 384 dimensions, which 8 transformer blocks (hidden size 384, 6 heads) process without a class token. Each attention head adds a Gaussian penalty on the distance between two tokens to its logits. The width of the Gaussian grows from block to block (median 1.5 tokens in the first block, 8 in the sixth), the 6 heads of a block span a factor of 2 in width, and the last two blocks attend globally. The backbone was then frozen and its classification head was replaced by a linear head on the average of the final tokens (384 dimensions), trained on ImageNet-1k (linear probe), so that all hybrid models of the project share one probe. The head provides the 1000 ImageNet logits that the behavioral benchmarks of Brain-Score require. For Brain-Score, the output of every transformer block is also exposed as a 384 × 14 × 14 grid, so that token activations can be treated like a convolutional feature map.

- **Developed by:** Niels Thiemann (architecture, backbone training, linear head, packaging); training recipe by Touvron et al. (2021), stem architecture by He et al. (2015)
- **Shared by:** [niels-c](https://huggingface.co/niels-c)
- **Model type:** Image classifier: supervised hybrid CNN-transformer backbone with a linear head (1000 ImageNet-1k classes)
- **License:** MIT

### Model Sources

- **Repository:** [neuro-jepas-submissions](https://github.com/niels-c/neuro-jepas-submissions) (Brain-Score plugin), [neuro-jepas](https://github.com/niels-c/neuro-jepas) (training code)
- **Paper:** https://arxiv.org/abs/2012.12877 (DeiT training recipe), https://arxiv.org/abs/1512.03385 (ResNet)

## Uses

### Direct Use

Classifying images into the 1000 ImageNet-1k classes, and extracting the activations of its layers as a supervised reference for comparison with neural and behavioral data of the primate visual system.

### Downstream Use

The model was built as a submission to [Brain-Score](https://www.brain-score.org/vision/), where it is scored as the plugin `hybrid_r50vits_supervised_linhead` on neural (V1, V2, V4, IT) and behavioral benchmarks.

### Out-of-Scope Use

- Production or safety-critical image classification. The head is a linear probe on a frozen backbone and was not tuned for robustness or calibration.
- Images far from the ImageNet-1k distribution (e.g., medical, satellite or synthetic images) and labels outside the 1000 ImageNet-1k classes.
- Any decision about people. ImageNet-1k classes are not designed to describe people.

## Bias, Risks, and Limitations

- The model inherits the biases of ImageNet-1k, e.g., its class selection, the geographic and demographic skew of its photos and its label noise.
- The architecture is a custom design of the project, not a published model, and its distance-dependent attention biases are fixed, not learned. The backbone is one training run (seed 0).
- The ResNet-50 stem is trained from scratch together with the transformer blocks. It does not use the weights of any pretrained ResNet-50, so its layers differ from those of [resnet50_supervised_linhead](https://huggingface.co/niels-c/resnet50_supervised_linhead).
- The head of the supervised training was discarded and replaced by the linear probe.
- The model expects 224 × 224 RGB images. The probe was evaluated with a resize to 256 pixels and a 224 center crop, whereas Brain-Score resizes the whole image to 224 × 224, which changes the aspect ratio.

### Recommendations

Users (both direct and downstream) should be made aware of the risks, biases and limitations of the model. Use the preprocessing of the code below. When comparing models on Brain-Score, also compare with the untrained baseline of the same architecture ([hybrid_r50vits_untrained_linhead](https://huggingface.co/niels-c/hybrid_r50vits_untrained_linhead)).

## How to Get Started with the Model

Requirements: `pip install torch torchvision "timm>=1.0.16" huggingface_hub safetensors`

```python
import functools
import math

import timm
import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from safetensors.torch import load_file
from timm.layers import HybridEmbed
from timm.models.vision_transformer import VisionTransformer
from torch import nn
from torchvision.transforms import v2

DEPTH, HEADS, GLOBAL_BLOCKS = 8, 6, 2


def rf_widths() -> torch.Tensor:
    """Gaussian widths of the attention heads, of shape (DEPTH, HEADS), infinite for the global blocks."""

    local = DEPTH - GLOBAL_BLOCKS
    blocks = 1.5 * (8.0 / 1.5) ** torch.linspace(0, 1, local)
    heads = 2.0 ** torch.linspace(-0.5, 0.5, HEADS)
    widths = torch.full((DEPTH, HEADS), math.inf)
    widths[:local] = blocks[:, None] * heads[None]
    return widths


class HybridViT(VisionTransformer):
    """
    ViT-S blocks without class token on the feature map of a ResNet-50 stem, with distance-dependent attention biases
    and a linear head (fc) on the average of the final tokens, returning logits.
    """

    def __init__(self):
        stem = timm.create_model("resnet50", features_only=True, out_indices=(3,))
        super().__init__(
            img_size=224,
            patch_size=1,
            embed_layer=functools.partial(HybridEmbed, backbone=stem),
            embed_dim=384,
            depth=DEPTH,
            num_heads=HEADS,
            num_classes=0,
            class_token=False,
            global_pool="avg",
            fc_norm=False,
        )
        self.fc = nn.Linear(self.embed_dim, 1000)
        rows, cols = self.patch_embed.grid_size
        positions = torch.cartesian_prod(torch.arange(rows), torch.arange(cols)).float()
        dist2 = torch.cdist(positions, positions).square()
        self.register_buffer(
            "rf_bias", -dist2 / (2 * rf_widths()[..., None, None] ** 2), persistent=False
        )

    def forward_features(self, images: torch.Tensor, **kwargs) -> torch.Tensor:
        tokens = self.norm_pre(self._pos_embed(self.patch_embed(images)))
        for block, bias in zip(self.blocks, self.rf_bias, strict=True):
            tokens = block(tokens, attn_mask=bias.expand(len(tokens), -1, -1, -1))
        return self.norm(tokens)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.fc(super().forward(images))


model = HybridViT()
model.load_state_dict(
    load_file(
        hf_hub_download(
            "niels-c/hybrid_r50vits_supervised_linhead",
            "hybrid_r50vits_supervised_linhead.safetensors",
        )
    )
)
model.eval()

# Evaluation transform of the linear probe
preprocess = v2.Compose(
    [
        v2.ToImage(),
        v2.Resize(256, antialias=True),
        v2.CenterCrop(224),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ]
)

image = preprocess(Image.open("image.jpg").convert("RGB")).unsqueeze(0)
with torch.no_grad():
    logits = model(image)  # (1, 1000) ImageNet-1k logits
print(logits.argmax(dim=1))
```

To score the model on Brain-Score, use the plugin `hybrid_r50vits_supervised_linhead` from [neuro-jepas-submissions](https://github.com/niels-c/neuro-jepas-submissions/tree/main/models/hybrid_r50vits_supervised_linhead), which loads this checkpoint:

```python
import brainscore_vision

model = brainscore_vision.load_model("hybrid_r50vits_supervised_linhead")
```

## Training Details

### Training Data

Backbone and linear head: the training split of ImageNet-1k (ILSVRC 2012; 1,281,167 images, 1000 classes) from [ILSVRC/imagenet-1k](https://huggingface.co/datasets/ILSVRC/imagenet-1k).

### Training Procedure

Both stages used the trainer of [neuro-jepas](https://github.com/niels-c/neuro-jepas).

**Backbone (experiment `hybrid_r50vits_supervised_in1k`):** supervised training from scratch with the DeiT-S recipe, without repeated augmentation.

- **Epochs:** 300
- **Batch size:** 1024
- **Optimizer:** AdamW, weight decay 0.05
- **Learning rate:** 1e-3 peak after a linear warmup of 5 epochs, cosine decay to 1e-5
- **Loss:** cross-entropy with label smoothing 0.1
- **Augmentation:** random resized crop (scale 0.08 to 1.0), RandAugment (2 operations, magnitude 9), random erasing (probability 0.25), Mixup (alpha 0.8), CutMix (alpha 1.0)
- **Regularization:** stochastic depth 0.1 in the transformer blocks only
- **Seed:** 0

**Linear head (experiment `hybrid_r50vits_supervised_linhead`):** the backbone was frozen and only the linear head was trained with the cross-entropy loss.

#### Preprocessing

Linear head:

- Random resized crop to 224 × 224 (scale 0.3 to 1.0) and random horizontal flip
- Normalization: ImageNet mean (0.485, 0.456, 0.406), std (0.229, 0.224, 0.225)

#### Training Hyperparameters

Linear head:

- **Training regime:** bf16 mixed precision
- **Epochs:** 10 (12,510 steps)
- **Batch size:** 1024
- **Optimizer:** AdamW (betas 0.9, 0.999), weight decay 0
- **Learning rate:** 1e-3 peak after a linear warmup of 1 epoch, cosine decay to 1e-6
- **Loss:** cross-entropy without label smoothing
- **Seed:** 0

#### Speeds, Sizes, Times

- **Parameters:** 23,593,640 (ResNet-50 stem 8,543,296, transformer blocks and norms 14,665,344, head 385,000)
- **Checkpoint:** 95 MB, float32 safetensors

## Evaluation

### Testing Data, Factors & Metrics

#### Testing Data

The validation split of ImageNet-1k (50,000 images) from [ILSVRC/imagenet-1k](https://huggingface.co/datasets/ILSVRC/imagenet-1k), resized to 256 pixels on the shorter side and center-cropped to 224 × 224, with normalization: ImageNet mean (0.485, 0.456, 0.406), std (0.229, 0.224, 0.225).

#### Metrics

Top-1 and top-5 accuracy and the cross-entropy loss, the standard metrics of linear probes on ImageNet-1k.

### Results

| Metric | ImageNet-1k validation |
|---|---|
| Top-1 accuracy | 82.04% |
| Top-5 accuracy | 95.61% |
| Cross-entropy | 0.769 |

#### Summary

The frozen supervised features reach 82.0% top-1 accuracy with a linear head on ImageNet-1k, the upper reference for the I-JEPA hybrid with the same architecture.

## Technical Specifications

### Model Architecture and Objective

Hybrid encoder as `timm.create_model("resnet50", features_only=True, out_indices=(3,))` (the stages `conv1`, `layer1`, `layer2` and `layer3`, stride 16, 1024 channels), a 1 × 1 projection to 384 dimensions, learned position embeddings, and 8 timm ViT blocks (hidden size 384, MLP size 1536, 6 attention heads) without a class token, i.e., 14 × 14 = 196 tokens for a 224 × 224 input. A Gaussian penalty `-d² / (2σ²)` on the squared distance `d²` between two tokens (in grid units) is added to the attention logits of every head, with σ geometrically spaced from 1.5 to 8 tokens over the first 6 blocks (median over the heads), a factor of 2 between the widest and the narrowest head of a block, and no penalty in the last 2 blocks. A final LayerNorm on the tokens is followed by a linear layer `fc` on their average.

Backbone: supervised classification on ImageNet-1k labels. Head: cross-entropy on ImageNet-1k labels.

Brain-Score commitments of the plugin `hybrid_r50vits_supervised_linhead`: the recorded layers are the stem stages (`backbone.patch_embed.backbone.{conv1,layer1,layer2,layer3}`), the outputs of the 8 transformer blocks, reshaped to 384 × 14 × 14 grids (`backbone.blocks.{0..7}.grid`), and the logits (`backbone.fc`), and `backbone.fc` is the behavioral readout. The regions are committed to these layers, selected on the public neural benchmarks of Brain-Score (FreemanZiemba2013 for V1 and V2, MajajHong2015 for V4 and IT):

| Region | Layer |
|---|---|
| V1 | `backbone.patch_embed.backbone.layer2` |
| V2 | `backbone.patch_embed.backbone.layer2` |
| V4 | `backbone.patch_embed.backbone.layer2` |
| IT | `backbone.patch_embed.backbone.layer3` |

### Compute Infrastructure

#### Software

PyTorch, `timm` >= 1.0.16, safetensors, huggingface_hub; backbone and head were trained with the neuro-jepas trainer.

## Citation

Please cite the papers of the training recipe and of the stem architecture:

**BibTeX:**

```bibtex
@inproceedings{touvron2021training,
  title={Training data-efficient image transformers \& distillation through attention},
  author={Touvron, Hugo and Cord, Matthieu and Douze, Matthijs and Massa, Francisco and Sablayrolles, Alexandre and J{\'e}gou, Herv{\'e}},
  booktitle={International Conference on Machine Learning},
  pages={10347--10357},
  year={2021},
  organization={PMLR},
}

@misc{he2015deepresiduallearningimage,
  title={Deep Residual Learning for Image Recognition},
  author={Kaiming He and Xiangyu Zhang and Shaoqing Ren and Jian Sun},
  year={2015},
  eprint={1512.03385},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/1512.03385},
}
```

**APA:**

Touvron, H., Cord, M., Douze, M., Massa, F., Sablayrolles, A., & Jégou, H. (2021). Training data-efficient image transformers & distillation through attention. In *International Conference on Machine Learning* (pp. 10347–10357). PMLR.

He, K., Zhang, X., Ren, S., & Sun, J. (2015). *Deep residual learning for image recognition*. arXiv. https://arxiv.org/abs/1512.03385

## Glossary

- **Linear probe:** a linear classifier trained on the features of a frozen network; it measures how linearly separable the classes are in these features.
- **Brain-Score:** a platform that scores models by the similarity of their activations and behavior to those of primates on visual tasks.
- **Region commitment:** the layer whose activations Brain-Score compares to the recordings from a brain region.

## Model Card Authors

Niels Thiemann

## Model Card Contact

[niels-c](https://huggingface.co/niels-c) on Hugging Face
