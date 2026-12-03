# Parameter-Efficient Adaptation of Facial Expression Recognition Models for Driver Monitoring

Code for the MSc thesis of Ayush Tiwari, BTU Cottbus-Senftenberg, 2026.
Advisers: Dr.-Ing. Ibtissam Saadi and Prof. Dr. habil. Douglas W. Cunningham.

[Weights on Hugging Face](https://huggingface.co/headless-start/parameter-efficient-dfer) ·
[Results](#results) · [Installation](#installation) ·
[Training and evaluation](#training-and-evaluation) · [Citation](#citation)

## Overview

Expression recognition models are trained on large sets of web photos, while a
driver-monitoring camera records near-infrared images inside the car, and
labelled driver data is scarce. This work takes a ViT-B/16 fine-tuned on FER+
and adapts it to the KMU-FED driver dataset in four ways: full fine-tuning, a
linear probe (new head only), [AdaptFormer](https://arxiv.org/abs/2205.13535)
(small bottleneck branches) and [LoRA](https://arxiv.org/abs/2106.09685)
(low-rank weight updates). All four start from the same model, use the same
folds, training budget and selection rule, and are compared in accuracy and in
what the adaptation costs.

<p align="center">
  <img src="assets/pipeline.png" width="760" alt="Study pipeline">
</p>

## Results

Ten-fold cross-validation on KMU-FED. Each strategy is shown at the learning
rate and capacity its own search selected; accuracy is the mean ± standard
deviation over the ten folds.

| Strategy | Trainable parameters | Accuracy (%) | Stored per adapted model | Weights |
|---|---:|---:|---:|---|
| Full fine-tuning | 85,803,270 | 97.55 ± 4.11 | 343 MB | [10 folds](https://huggingface.co/headless-start/parameter-efficient-dfer/tree/main/stage2/full_ft) |
| Linear probe | 4,614 | 93.27 ± 6.83 | 0.02 MB | [10 folds](https://huggingface.co/headless-start/parameter-efficient-dfer/tree/main/stage2/linear_probe) |
| AdaptFormer, width 64 (ρ = 12) | 1,194,246 | 98.45 ± 2.43 | 4.8 MB | [10 folds](https://huggingface.co/headless-start/parameter-efficient-dfer/tree/main/stage2/adaptformer) |
| LoRA, rank 4 | 152,070 | **99.00 ± 2.59** | 0.6 MB | [10 folds](https://huggingface.co/headless-start/parameter-efficient-dfer/tree/main/stage2/lora) |

LoRA and AdaptFormer trained 564 and 72 times fewer parameters than full
fine-tuning and reached a higher mean accuracy. Peak training memory fell from
3.21 GiB under full fine-tuning to 2.11 GiB under LoRA. Storage counts the
trained parameters in FP32; the linear probe, AdaptFormer and LoRA share one
343 MB FER+ backbone.
The FER+ model behind all four reached 93.21 % on the official FER+ test split,
restricted to the six emotions KMU-FED shares.

<p align="center">
  <img src="assets/stage2_parameter_efficiency.png" width="620" alt="Accuracy against trainable parameters">
</p>

<details>
<summary>More figures: confusion matrices, learning curves, searches, cost</summary>

![Confusion matrices](assets/stage2_confusion_matrices.png)
![Learning curves](assets/stage2_training_curves.png)
![Learning-rate search](assets/stage2_learning_rate_sensitivity.png)
![Capacity search](assets/stage2_capacity_sensitivity.png)
![Training time and memory](assets/stage2_training_cost.png)
![Storage for many adapted models](assets/adaptation_storage.png)

</details>

### Limitations

- Every driver appears in every training fold, so the scores describe drivers
  seen during training, not new drivers, cameras or cars.
- KMU-FED has no per-frame lighting or occlusion labels, so accuracy under
  those conditions could not be measured separately.
- Time and memory were measured during training only; inference speed on
  in-vehicle hardware was not measured.

## Method

- **Stage 1.** Full fine-tuning of the timm checkpoint
  `vit_base_patch16_224.augreg_in21k_ft_in1k` on FER+ (official split, the six
  emotions shared with KMU-FED) for 120 epochs; the learning rate and epoch are
  chosen on the validation split.
- **Stage 2.** The Stage-1 encoder gets a new six-class head and is adapted to
  KMU-FED: 1,106 near-infrared frames of 12 drivers, faces cropped once with
  MTCNN. Ten folds of contiguous per-class blocks hold out 110 frames each.
  Every strategy trains for 60 epochs with AdamW, a cosine schedule and batch
  size 32, on greyscale inputs with random flips, affine transforms, blur and
  erasing.
- **Search.** Three learning rates per strategy, then LoRA ranks 4, 8, 16, 32
  and AdaptFormer widths 1, 16, 32, 64 (ρ = 768 / width) at the selected rate.
  The epoch and configuration with the highest held-out accuracy are kept:
  18 configurations × 10 folds = 180 Stage-2 models.

## Installation

Python 3.11 and PyTorch 2.2. Training uses a CUDA GPU when one is available;
`search.py`, `train.py` and `visualise.py` also accept `--device cpu`. The
original runs used one NVIDIA GeForce RTX 4060 Laptop GPU (8 GB): about 16 hours
of training for the Stage-1 search and 20 hours for the four Stage-2 searches.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Pretrained models

All 181 checkpoints are on
[Hugging Face](https://huggingface.co/headless-start/parameter-efficient-dfer):
the FER+ model and the ten folds of every configuration searched, each with its
`results.json` and per-image `predictions.json`. The standalone
`load_weights.py` there builds any of them:

```bash
python -c "from huggingface_hub import hf_hub_download; hf_hub_download('headless-start/parameter-efficient-dfer', 'load_weights.py', local_dir='runs/released')"
```

```python
import sys, torch
from PIL import Image

sys.path.insert(0, "runs/released")
from load_weights import CLASS_NAMES, build_transform, load_stage2

model = load_stage2("lora", fold=0)  # full_ft, linear_probe, adaptformer or lora; folds 0-9
# any other searched configuration: load_stage2("lora", fold=0, config="lora__lr1.0e-03__rank0016")
with Image.open("face_crop.jpg") as image:
    x = build_transform()(image.convert("RGB"))[None]
with torch.inference_mode():
    print(CLASS_NAMES[model(x).argmax(1).item()])
```

The input must already be a face crop, such as the MTCNN crops that
`preprocess_kmufed.py` writes. The fold-k checkpoint never saw the 110 frames
held out in fold k (its `predictions.json` lists them); no checkpoint was
trained on all of KMU-FED.

## Data preparation

Get the [FER2013 images](https://www.kaggle.com/competitions/challenges-in-representation-learning-facial-expression-recognition-challenge/data)
(`fer2013.csv`), the
[FER+ votes](https://github.com/microsoft/FERPlus) (`fer2013new.csv`) and
[KMU-FED](https://cvpr.kmu.ac.kr/KMU-FED.htm) from their providers; no images
are distributed here. Then build the FER+ split and the cropped KMU-FED faces:

```bash
python prepare_ferplus.py --fer2013 /path/to/fer2013.csv --ferplus /path/to/fer2013new.csv --out data/ferplus
python prepare_kmufed.py --src /path/to/kmufed.zip --out data/kmufed_prepared
python preprocess_kmufed.py --src data/kmufed_prepared --out data/kmufed_cropped
```

## Training and evaluation

Stage 1 searches the learning rate on FER+, then evaluates the selected model
once on the FER+ test split:

```bash
python search.py ferplus --data data/ferplus --out runs/ferplus_search
python train.py ferplus-test --data data/ferplus --checkpoint runs/ferplus_search/best.ckpt --out runs/ferplus_test.json
```

Stage 2 runs one strategy's whole search over the ten folds, scoring each fold's
held-out frames after every epoch. Repeat it for `full_ft`, `linear_probe`,
`adaptformer` and `lora` with `--out runs/<method>_search`; `plot_results.py`
and `visualise.py` expect these folder names:

```bash
python search.py kmufed --data data/kmufed_cropped --checkpoint runs/ferplus_search/best.ckpt --method lora --out runs/lora_search
```

Add `--resume` with the same output directory to continue an interrupted
search. `plot_results.py` redraws every figure above from your runs except
training time, memory and the loss curves, which need timing and loss records
this code does not write; `visualise.py` draws the attention rollout maps:

```bash
python plot_results.py --runs runs --out figures
python visualise.py --dataset kmufed --data data/kmufed_cropped --runs runs
```

## Repository structure

| Files | Purpose |
|---|---|
| `prepare_ferplus.py`, `prepare_kmufed.py`, `preprocess_kmufed.py` | Data preparation and face cropping |
| `data.py`, `experiment.py` | Datasets, labels, transforms, folds, search spaces |
| `methods.py`, `optim.py`, `metrics.py`, `checkpoint.py` | Strategies, optimisation, evaluation, resume |
| `train.py`, `search.py` | Training and searches |
| `plot_results.py`, `visualise.py` | Result figures, attention rollout |
| `assets/` | Figures shown in this README |

## Citation

```bibtex
@mastersthesis{tiwari2026peft_dfer,
  author = {Ayush Tiwari},
  title  = {Parameter-Efficient Adaptation of Facial Expression Recognition Models for Driver Monitoring},
  school = {Brandenburgische Technische Universit{\"a}t Cottbus-Senftenberg},
  year   = {2026},
  url    = {https://github.com/headless-start/parameter-efficient-dfer}
}
```

## Acknowledgements

Built on [timm](https://github.com/huggingface/pytorch-image-models),
[facenet-pytorch](https://github.com/timesler/facenet-pytorch) (MTCNN) and
[FERPlus](https://github.com/microsoft/FERPlus). The fold construction follows
[DFER-GCViT](https://github.com/SAADI-Ibtissam/DFER-GCViT) and the attention
rollout follows [PE-CLIP](https://github.com/SAADI-Ibtissam/PE-CLIP).

## License

The code is released under the MIT License (see [LICENSE](LICENSE), which
includes the FER+ notice). The weights on Hugging Face are CC BY-NC 4.0.
Dataset and pretrained-model terms remain with their providers.
