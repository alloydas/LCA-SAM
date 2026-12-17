# Lighting-aware Unified Model for Instance Segmentation

<p>
  <a href="https://alloydas.github.io/LCA-SAM/"><img alt="Project page" src="https://img.shields.io/badge/Project-Page-d97706"></a>
  <a href="https://arxiv.org/abs/2605.20436"><img alt="arXiv" src="https://img.shields.io/badge/arXiv-2605.20436-b31b1b"></a>
  <img alt="WACV 2027" src="https://img.shields.io/badge/WACV-2027-7c3aed">
  <img alt="Python 3.10" src="https://img.shields.io/badge/python-3.10-3776ab">
  <img alt="PyTorch 2.5" src="https://img.shields.io/badge/PyTorch-2.5-ee4c2c">
</p>

**[Project page](https://alloydas.github.io/LCA-SAM/) · [Paper](https://arxiv.org/abs/2605.20436) · [PDF](https://arxiv.org/pdf/2605.20436)**

Qisai Liu\*, Alloy Das\*, Zhanhong Jiang, Joshua R. Waite, Aditya Balu, Adarsh Krishnamurthy, Soumik Sarkar
Iowa State University · \*Equal contribution

Foundation models such as the Segment Anything Model (SAM) generalize well but degrade under real-world illumination changes. **Lighting Convolutional Attention (LCA)** is a lightweight adapter that equips a _frozen_ SAM, HQ-SAM or SAM 3 image encoder with illumination-aware feature adaptation. It combines a channel, a spatial and a fixed Laplacian contrast gate by multiplicative fusion, so a feature survives only where global, local and physical edge cues agree. LCA is trained on pairs of clean and re-lit images with a prediction consistency loss.

<p align="center">
  <img src="docs/assets/lca_pipeline.jpg" alt="PLAP-LCA pipeline: clean and lighting-variant images share a frozen SAM encoder with LCA modules" width="820">
</p>

## Contents

[Highlights](#highlights) · [Results](#results) · [Naming](#naming) · [Repository layout](#repository-layout) · [Setup](#setup) · [Data](#data) · [Training](#training) · [Evaluation](#evaluation) · [Citation](#citation)

## Highlights

- **Every backbone improves.** With HQ-SAM, lighting-variant mIoU rises from 0.471 to 0.782 on Cityscapes and from 0.602 to 0.872 on Unity. With SAM 3, it rises on all four benchmarks (Table 2 of the paper).
- **More robust, not only more accurate.** LCA+Dec degrades least at the most severe lighting on Cityscapes, COCO, VOC and Unity.
- **Transfers to real adverse weather.** Trained on re-lit COCO only, SAM 3 + LCA gains +0.081 to +0.099 mIoU on real ACDC fog, night, rain and snow.
- **Small.** +2.5 M parameters on SAM (2.8%) and +10.6 M on SAM 3 (2.3%).

## Results

mIoU of each frozen backbone and the same backbone with LCA and a tuned decoder (C = clean, V = lighting variant; LCA rows are the mean of three seeds).

| Backbone | Cityscapes C / V | COCO C / V | VOC C / V | Unity C / V |
|---|---|---|---|---|
| HQ-SAM | 0.474 / 0.471 | 0.659 / 0.654 | 0.613 / 0.608 | 0.605 / 0.602 |
| **HQ-SAM + LCA** | **0.785 / 0.782** | **0.818 / 0.815** | **0.756 / 0.750** | **0.882 / 0.872** |
| SAM 3 | 0.650 / 0.649 | 0.761 / 0.760 | 0.692 / 0.691 | 0.733 / 0.728 |
| **SAM 3 + LCA** | **0.766 / 0.763** | **0.821 / 0.820** | **0.787 / 0.784** | **0.868 / 0.859** |

Trained on re-lit COCO only and tested on real ACDC photographs with no ACDC training (SAM 3, mIoU):

| Condition | SAM 3 | SAM 3 + LCA | Gain |
|---|---|---|---|
| Fog | 0.739 | 0.821 | +0.082 |
| Night | 0.662 | 0.743 | +0.081 |
| Rain | 0.696 | 0.778 | +0.082 |
| Snow | 0.703 | 0.802 | +0.099 |

<p align="center">
  <img src="docs/assets/q0.jpg" alt="Re-lit Cityscapes road: the SAM baseline floods the road (IoU 0.060) while LCA recovers the target (IoU 0.821)" width="900">
  <br><em>Re-lit Cityscapes: the baseline floods the road (IoU 0.060); LCA recovers the target (IoU 0.821).</em>
</p>

## Naming

The code was written before the paper's final naming. **LSA** in file, class and argument names is the module called **LCA** in the paper.

| Paper | Code |
|---|---|
| LCA module | `create_lsa(...)` in `lsa_cbam.py` (`--lsa_version v3`) |
| LCA in SAM / HQ-SAM | `patch_sam_image_encoder_with_lsa(...)` in `sam_lsa_patch.py` |
| LCA in SAM 3 | `sam3_lsa_patch.py` |
| Frozen backbone · Dec · LCA · LCA+Dec | `--variant zero_shot` · `decoder_only` · `lsa_only` · `lsa_plus_decoder` |

## Repository layout

| Path | Purpose |
|---|---|
| `lsa_cbam.py` | The LCA module (channel, spatial and Laplacian contrast gates) and the `create_lsa(version, in_ch, **kwargs)` factory |
| `sam_lsa_patch.py` | Wraps selected ViT blocks of a SAM / HQ-SAM image encoder with a gated LCA branch |
| `sam_impl.py`, `sam_resolution.py` | SAM / HQ-SAM model builders and input-resolution helpers |
| `sam3_lsa_patch.py`, `sam23_adapter.py` | LCA for SAM 3 and adapters for the Hugging Face SAM 2.1 / SAM 3 models |
| `version_train_sam_lsa.py` | Training for SAM and HQ-SAM (single GPU or DDP) |
| `train_sam3_lsa.py` | Training for SAM 3 |
| `evaluation_sam.py`, `evaluation_sam23.py` | Evaluation: mIoU and prompted mAP for SAM / HQ-SAM and for SAM 2.1 / SAM 3 |
| `eval_map_breakdown.py` | AP at every IoU threshold, split by lighting tag and category |
| `bench_table3.py`, `count_params.py` | Parameters, GFLOPs, latency and memory |
| `visualize_gradcam.py`, `visualize_lsa.py` | GradCAM and qualitative figures |
| `dataset/` | Paired clean/variant datasets and loaders, plus builders for the re-lit COCO and VOC data |
| `docs/` | The project page |

## Setup

Python 3.10, CUDA 12.1 and PyTorch 2.5.1:

```bash
conda env create -f environment.yml
conda activate iclight
```

`segment-anything` is installed by the environment file. Pretrained SAM weights are downloaded on first run into the directory given by `--ckpt`. HQ-SAM needs `segment_anything_hq`, and SAM 2.1 / SAM 3 need a recent `transformers` with `Sam2Model` and `Sam3TrackerModel`.

## Data

Each scene has a clean image and lighting variants that share one annotation file:

```
out_root/
  train/
    images/<scene_id>/{clean.jpg, variant.jpg, ...}
    annotations/instances_train.json
  val/   (same structure)
  test/  (same structure)
```

COCO-style polygon / RLE annotations and mask-path annotations are detected automatically. To build re-lit datasets with the Pairwise Lighting Augmentation Pipeline (PLAP):

```bash
# COCO -> COCO with lighting variants
python dataset/build_dataset/build_coco_dataset.py \
    --images_dir <coco/images> --annotations <coco/instances.json> --output_root <out>

# VOC -> instance masks with lighting variants
python dataset/build_dataset/build_voc_dataset.py --voc_root <VOC2012> --output_root <out>
```

The lighting operations themselves (exposure, shadow, colour temperature, vignetting, contrast, gamma, grain, haze) are in `dataset/build_dataset/lighting_ops.py`.

## Training

Full method (LCA + mask decoder) on SAM or HQ-SAM, 4 GPUs:

```bash
torchrun --nproc_per_node=4 version_train_sam_lsa.py \
    --out_root /path/to/dataset \
    --ckpt ./pretrained_checkpoint/ \
    --model vit_b \
    --variant lsa_plus_decoder \
    --lsa_version v3 \
    --epochs 50 --batch_size 16 --size 512 --workers 16 \
    --dice_w 0.5 --cons_w 0.1 --sup_w 0.5 --grad_clip 1.0 \
    --amp --grad_ckpt \
    --outdir ./trained_model/lca_plus_decoder
```

Useful options:

- `--lsa_blocks` chooses which encoder blocks get LCA: `last:4`, `last:10`, or an explicit list. The default patches the last third.
- `--lsa_ablate` removes gates for ablations (`channel`, `spatial`, `laplacian`, or `cbam` for channel + spatial).
- `--cons_w` and `--sup_w` set the consistency weight and the clean/variant supervision blend.
- `--amp` and `--grad_ckpt` are on by default and keep ViT-B at 512 px within about 24 GB.

Training logs to Weights & Biases on rank 0 (project `iclight-sam-lsa`, change it with `--project`).

For SAM 3, use `train_sam3_lsa.py` with the same dataset layout; run `python train_sam3_lsa.py --help` for its options.

## Evaluation

```bash
python evaluation_sam.py \
    --checkpoint ./trained_model/lca_plus_decoder/sam_lsa_best.pth \
    --out_root /path/to/dataset --split val \
    --results_json ./eval_results.json
```

For prompted segmentation every mask is decoded from a ground-truth prompt, so AP is defined as the fraction of instances whose mask IoU reaches the threshold:

> AP@t = (number of instances with mask IoU ≥ t) / N

The header of `evaluation_sam.py` explains why confidence-ranked AP is not meaningful in this setting. For AP at every threshold, split by lighting tag and category, use `eval_map_breakdown.py`. Both scripts also run under `torchrun`.

## Citation

```bibtex
@inproceedings{liu2027lightingaware,
  title     = {Lighting-aware Unified Model for Instance Segmentation},
  author    = {Liu, Qisai and Das, Alloy and Jiang, Zhanhong and Waite, Joshua R. and
               Balu, Aditya and Krishnamurthy, Adarsh and Sarkar, Soumik},
  booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  year      = {2027},
  note      = {arXiv:2605.20436}
}
```

## Acknowledgements

This work was done at the [Self-aware Complex Systems Lab](https://self-aware-complex-systems-lab.github.io/), Iowa State University. It builds on [Segment Anything](https://github.com/facebookresearch/segment-anything), [HQ-SAM](https://github.com/SysCV/sam-hq) and SAM 3.
