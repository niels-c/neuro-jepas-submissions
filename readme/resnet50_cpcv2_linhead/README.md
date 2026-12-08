---
license: mit
---

# ResNet-50 CPC v2 with an ImageNet-1k linear head

A ResNet-50 pretrained self-supervised with CPC v2 (Contrastive Predictive Coding) on ImageNet-1k for 200 epochs, with a linear classification head for the 1000 ImageNet-1k classes, packaged for Brain-Score. As in the evaluation of CPC v2, the network encodes overlapping patches of each image instead of the whole image.

## Model Details

### Model Description

The ResNet-50 backbone, with layer normalization in place of batch normalization, was pretrained with CPC v2 on ImageNet-1k: it encodes a grid of overlapping image patches, and context networks predict the encodings of patches further along the grid from those before them. The exported backbone is the Polyak average of the trained encoder. The backbone was then frozen and a linear head was trained on ImageNet-1k (linear probe). Each 224 × 224 image is cut into a 5 × 5 grid of 80 × 80 patches with a stride of 36 pixels, the patches are encoded separately, and the head classifies the average of their pooled features (2048 dimensions). The head provides the 1000 ImageNet logits that the behavioral benchmarks of Brain-Score require. For Brain-Score, the feature maps of all patches of an image are also exposed side by side, in the layout of the patches, as one mosaic per stage.

- **Developed by:** CPC v2 method by Hénaff et al. (2020); Niels Thiemann (linear head, packaging)
- **Shared by:** [niels-c](https://huggingface.co/niels-c)
- **Model type:** Image classifier: self-supervised convolutional ResNet-50 backbone, applied to image patches, with a linear head (1000 ImageNet-1k classes)
- **License:** MIT

### Model Sources

- **Repository:** [neuro-jepas-submissions](https://github.com/niels-c/neuro-jepas-submissions) (Brain-Score plugin)
- **Paper:** https://arxiv.org/abs/1905.09272 (CPC v2), https://arxiv.org/abs/1807.03748 (CPC)

## Uses

### Direct Use

Classifying images into the 1000 ImageNet-1k classes, and extracting the activations of its layers for comparison with neural and behavioral data of the primate visual system.

### Downstream Use

The model was built as a submission to [Brain-Score](https://www.brain-score.org/vision/), where it is scored as the plugin `resnet50_cpcv2_linhead` on neural (V1, V2, V4, IT) and behavioral benchmarks.

### Out-of-Scope Use

- Production or safety-critical use. The head is a linear probe on a frozen backbone and was not tuned for robustness or calibration.
- Images far from the ImageNet-1k distribution (e.g., medical, satellite or synthetic images) and labels outside the 1000 ImageNet-1k classes.
- Any decision about people. ImageNet-1k classes are not designed to describe people.

## Bias, Risks, and Limitations

- The model inherits the biases of ImageNet-1k, e.g., its class selection, the geographic and demographic skew of its photos and its label noise.
- The backbone is one training run (seed 0).
- The training does not reproduce the paper, and its results are not comparable with the published ones:
  - The encoder is a ResNet-50, which is smaller than the main network of the paper.
  - Only the encoding 3 rows away from each context is predicted.
  - The elastic, shear and color histogram augmentations, whose parameters the paper does not give, were replaced with torchvision transforms.
  - The linear probe uses the same schedule and augmentations as the other linear probes of the project, not the evaluation protocol of the paper.
- The network sees 80 × 80 patches one at a time. No unit before the final average has a receptive field over the whole image.
- The recorded layers are mosaics of overlapping patches. Image content in the overlaps appears several times, and the mosaics have several times as many features as the stage outputs of a ResNet-50 on the whole image.
- The model expects 224 × 224 RGB images. The probe was evaluated with a resize to 256 pixels and a 224 center crop, whereas Brain-Score resizes the whole image to 224 × 224, which changes the aspect ratio.


## How to Get Started with the Model

Requirements: `pip install torch torchvision "timm>=1.0.30" huggingface_hub safetensors`

```python
import timm
import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from safetensors.torch import load_file
from torch import nn
from torchvision.transforms import v2


class PatchedResNet(nn.Module):
    """
    ResNet-50 with layer norm applied to a 5x5 grid of 80x80 patches of each image, with a linear head (fc) on the
    average of the pooled patch features, returning logits.
    """

    def __init__(self):
        super().__init__()
        resnet = timm.create_model("resnet50", num_classes=0, norm_layer="groupnorm1")
        for name, module in resnet.named_children():
            self.add_module(name, module)
        self.fc = nn.Linear(resnet.head_hidden_size, 1000)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        patches = images.unfold(-2, 80, 36).unfold(-2, 80, 36)  # (B, 3, 5, 5, 80, 80)
        x = patches.movedim(1, 3).flatten(0, 2)  # (B * 25, 3, 80, 80)
        x = self.maxpool(self.act1(self.bn1(self.conv1(x))))
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        features = self.global_pool(x).view(len(images), 25, -1).mean(dim=1)
        return self.fc(features)


model = PatchedResNet()
model.load_state_dict(
    load_file(
        hf_hub_download(
            "niels-c/resnet50_cpcv2_linhead", "resnet50_cpcv2_linhead.safetensors"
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

To score the model on Brain-Score, use the plugin `resnet50_cpcv2_linhead` from [neuro-jepas-submissions](https://github.com/niels-c/neuro-jepas-submissions/tree/main/models/resnet50_cpcv2_linhead), which loads this checkpoint:

```python
import brainscore_vision

model = brainscore_vision.load_model("resnet50_cpcv2_linhead")
```

## Training Details

### Training Data

Backbone and linear head: the training split of ImageNet-1k (ILSVRC 2012; 1,281,167 images, 1000 classes) from [ILSVRC/imagenet-1k](https://huggingface.co/datasets/ILSVRC/imagenet-1k). The backbone used the images only, without labels.

### Training Procedure

**Backbone:** self-supervised CPC v2, following the implementation details in appendix A of the paper with the deviations listed above. Each training image is resized to 300 × 300, randomly cropped to 260 × 260 and cut into a 6 × 6 grid of 80 × 80 patches with a stride of 36 pixels, which are encoded separately. A masked convolutional context network summarizes the encodings in the row of each position and the rows above, and predicts the encoding 3 rows below. This is done in 4 directions by rotating the grid.

- **Epochs:** 200 (500,400 steps)
- **Batch size:** 512 (4 gradient-accumulation steps)
- **Optimizer:** Adam (betas 0.8, 0.999), no weight decay, gradient norm clipped to 0.01
- **Learning rate:** 4e-4, constant
- **Loss:** InfoNCE over the projected encodings (64 dimensions). The candidates are all patch positions of a group of 16 images, i.e., 575 negatives per prediction.
- **Context networks:** one per direction, 5 residual blocks with 256 hidden channels
- **Polyak average of the encoder:** decay 0.9999; it is the exported backbone
- **Augmentation:** independent for each patch: two RandAugment operations; elastic deformation and shearing (probability 0.2); histogram equalization (0.2); color jitter (0.8); grayscale (0.25)
- **Normalization:** ImageNet mean (0.485, 0.456, 0.406), std (0.229, 0.224, 0.225)
- **Training regime:** bf16 mixed precision
- **Seed:** 0

**Linear head:** the backbone was frozen and only the linear head was trained with the cross-entropy loss.

#### Preprocessing

Linear head:

- Random resized crop to 224 × 224 (scale 0.3 to 1.0) and random horizontal flip, then cut into the 5 × 5 grid of patches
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

- **Parameters:** 25,557,032 (backbone 23,508,032, head 2,049,000)
- **Checkpoint:** 102 MB, float32 safetensors

## Evaluation

### Testing Data, Factors & Metrics

#### Testing Data

The validation split of ImageNet-1k (50,000 images) from [ILSVRC/imagenet-1k](https://huggingface.co/datasets/ILSVRC/imagenet-1k), resized to 256 pixels on the shorter side and center-cropped to 224 × 224, with normalization: ImageNet mean (0.485, 0.456, 0.406), std (0.229, 0.224, 0.225).

#### Metrics

Top-1 and top-5 accuracy and the cross-entropy loss, the standard metrics of linear probes on ImageNet-1k.

### Results

| Metric | ImageNet-1k validation |
|---|---|
| Top-1 accuracy | 39.32% |
| Top-5 accuracy | 65.40% |
| Cross-entropy | 2.860 |

#### Summary

The frozen CPC v2 features reach 39.3% top-1 accuracy with a linear head on ImageNet-1k. At the end of pretraining, the backbone's contrastive task was solved with 60.6% accuracy on the validation images (the true patch ranked first among 576 candidates).

## Technical Specifications

### Model Architecture and Objective

ResNet-50 as in `timm.create_model("resnet50", num_classes=0, norm_layer="groupnorm1")` (bottleneck blocks in 4 stages of 3, 4, 6 and 3 blocks, with layer normalization over the channels and positions of each patch; the parameters keep their `bn` names), applied to the 25 patches of an image, followed by a linear layer `fc` on the average of the pooled patch features.

Backbone: CPC v2, contrastive prediction of patch encodings from context. Head: cross-entropy on ImageNet-1k labels.

Brain-Score commitments of the plugin `resnet50_cpcv2_linhead`: the recorded layers are the mosaics of the stage outputs (`backbone.grid.conv1`, `backbone.grid.layer1` to `backbone.grid.layer4`) and the logits (`backbone.fc`), and `backbone.fc` is the behavioral readout. The regions are committed to these layers:

| Region | Layer |
|---|---|
| V1 | `backbone.grid.layer1` |
| V2 | `backbone.grid.layer2` |
| V4 | `backbone.grid.layer3` |
| IT | `backbone.grid.layer4` |


## Citation

Please cite the CPC v2 paper:

**BibTeX:**

```bibtex
@inproceedings{henaff2020dataefficient,
  title={Data-Efficient Image Recognition with Contrastive Predictive Coding},
  author={Olivier J. H{\'e}naff and Aravind Srinivas and Jeffrey De Fauw and Ali Razavi and Carl Doersch and S. M. Ali Eslami and Aaron van den Oord},
  booktitle={Proceedings of the 37th International Conference on Machine Learning},
  pages={4182--4192},
  year={2020},
  publisher={PMLR},
}
```

**APA:**

Hénaff, O. J., Srinivas, A., De Fauw, J., Razavi, A., Doersch, C., Eslami, S. M. A., & van den Oord, A. (2020). Data-efficient image recognition with contrastive predictive coding. In *Proceedings of the 37th International Conference on Machine Learning* (pp. 4182–4192). PMLR.


## Model Card Authors

Niels Thiemann

## Model Card Contact

[niels-c](https://huggingface.co/niels-c) on Hugging Face
