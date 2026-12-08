<div align="center">

# CSFR-Net

**Coarse-to-Fine Multi-Scale Fabric Defect Detection & Gated Local Refinement Network**

[![Python 3.10](https://img.shields.io/badge/Python-3.10-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.7.1%20%7C%202.11.0-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![MMDetection](https://img.shields.io/badge/MMDetection-3.3.0%20DINO--R50-00629B?style=flat-square)](https://github.com/open-mmlab/mmdetection)
[![Ultralytics](https://img.shields.io/badge/Online%20Track-YOLO26%20(Ultralytics)-7B61FF?style=flat-square)](https://github.com/ultralytics/ultralytics)
[![Macro mAP50](https://img.shields.io/badge/17--Class%20Macro%20mAP%4050-0.6953-2EA44F?style=flat-square)](#3-results)

[Overview](#overview) · [Architecture](#architecture) · [Method](#1-method) · [Defect Taxonomy](#2-17-textile-defect-categories) · [Results](#3-results) · [Quick Start](#4-environment--reproduction) · [Checkpoints](#5-repository-layout--excluded-assets) · [中文摘要](#6-中文摘要)

</div>

---

## Overview

**CSFR-Net** is a **supervised 17-class textile and synthetic-leather surface defect detection system** engineered for ultra-high-resolution ($`2048 \times 2048`$) industrial inspection (2026 Zhejiang AI Competition — Textile Track).

Real-world fabric inspection poses three coupled challenges: **extreme small targets** (e.g., `bd` white dots have a median short side of $11.4$ px and `heidian` black dots $11.0$ px on $`2048 \times 2048`$ images), **severe long-tail class imbalance** (rare defects such as `yy` appear in $`\approx 0.7\%`$ of images), and **train/test bounding-box granularity shifts**. CSFR-Net addresses these through a **dual-track design**:

- **Offline Precision Track (CSFR-Net)**: a **6-model / 8-view multi-resolution 4-scale & 5-scale DINO-R50 ensemble** fused via intra-model NMS + inter-model **Weighted Box Fusion (WBF)**, followed by a lightweight **Stage-2 Gated High-Resolution Local Refinement CNN** (`Refine`, $1.1$ MB) that re-crops native $`2048 \times 2048`$ RoIs to recover sub-pixel localization accuracy.
- **Online Real-Time Track (YOLO26)**: a single-stage `YOLO26` deployment model exposing the **exact same CLI and JSON schema** (`scripts/infer.py` $`\equiv`$ `scripts/infer_dino.py`) for real-time production throughput ($`\ge 30`$ FPS at $`1024 \times 1024`$).

| Configuration (17-Class Official Test Set, 273 Images) | Deployment Role | Macro mAP@50 ↑ | Gain vs. Single DINO |
| :--- | :--- | :---: | :---: |
| **YOLO26** (`runs_clean/baseline/weights/best.pt`) | Online Real-Time Track ($`\ge 30`$ FPS `@1024`) | `0.5612` | — |
| **DINO-R50 Best Single** (`v25_coco1280 @1024`) | Single-Model Review Track | `0.6355` | baseline |
| **8-View Multi-Scale WBF Ensemble** (6 DINO Models) | Offline Precision Fusion | `0.6928` | **+0.0573** |
| **CSFR-Net Full** (8-View WBF + Stage-2 Gated Refinement) | **Final Offline Precision System** | **0.6953** | **+0.0598** |

---

## Architecture

```mermaid
flowchart TB
    Img["High-Res Fabric Image (2048x2048 RGB)"] --> Off["Offline Precision Track: 6 DINO-R50 Models (4-Scale & 5-Scale)"]
    Img --> On["Online Real-Time Track: YOLO26 Single-Stage Detector (@1024)"]

    Off --> Views["8 Multi-Scale Views (800 / 1024 / 1280 / 1792 / 2048)"]
    Views --> NMS["Intra-Model Class-Wise NMS (IoU <= 0.55)"]
    NMS --> WBF["Inter-Model Weighted Box Fusion (M=8 Consensus Scoring)"]
    WBF --> Gate{"Stage-2 Gate: class in {bd, bmss} & 2 <= max(w,h) <= 128 px?"}

    Gate -->|"Yes"| Crop["Crop Native 2048x2048 RoI (side = 2.5 * max(w,h) -> 96x96)"]
    Crop --> RefNet["Lightweight 4-Block Refinement CNN (1.1 MB)"]
    RefNet --> FinalOff["Refined High-Precision Detections (0.6953 Macro mAP@50)"]
    Gate -->|"No"| FinalOff

    On --> FinalOn["Real-Time Detections (0.5612 Macro mAP@50, >=30 FPS)"]
    FinalOff --> Eval["Unified JSON Output & Multi-Protocol Industrial Evaluation"]
    FinalOn --> Eval
```

---

## 1. Method

### 1.1 Long-Tail & Small-Target Training Strategies

Three targeted mechanisms counteract fabric-specific data bottlenecks without degrading large-defect localization:

- **RepeatFactorSampler (`repeat_factor_sampler.py`)**: mitigates extreme long-tail imbalance (e.g., `yy` $`\approx 0.7\%`$) by assigning each class $c$ with image fraction $`f_c`$ a repeat factor and expanding each image $I$ according to its rarest present class:

```math
\mathrm{rf}_c = \max\left(1,\; \sqrt{\frac{\tau_r}{\max(f_c, \varepsilon)}}\right), \qquad \mathrm{rf}_I = \max_{c \in \mathcal{C}_I} \mathrm{rf}_c, \qquad \tau_r = 0.01.
```

- **Class-Specific Box Scale Jittering (`class_box_scale.py`)**: compensates for systematic train/test annotation-granularity shifts observed on smudge/streak classes (`wy` $`1.54\times`$, `zmty` $`1.58\times`$) by randomly rescaling ground-truth boxes of selected classes around their centers by $`s \sim \mathcal{U}[s_{\min}, s_{\max}]`$ (clipped to image bounds) with probability $p = 0.7$.
- **5-Scale Stride-4 Pyramid + Small-Target Copy-Paste (`v27_allin`)**: on a standard 4-scale detector (finest stride $8$), an $11.4$ px defect at $`1024 \times 1024`$ spans only $`\approx 5.7`$ px ($`\approx 0.7`$ feature cells). Adding a **stride-4 level** (`num_feature_levels=5`) doubles spatial sampling density ($`\approx 1.4`$ cells), paired with targeted **Copy-Paste** augmentation (`1,264 → 2,212` images, `2,585 → 4,447` boxes, +72% small-target instances) rather than Mosaic, which would further shrink defects.

---

### 1.2 Multi-Resolution 6-Model / 8-View DINO-R50 Ensemble

Six complementary DINO-R50 checkpoints trained across distinct initialization chains, feature pyramids, and input resolutions generate **8 multi-scale prediction streams** (`fabric_dino/n1.sh`):

| Stream | Model Variant | Feature Pyramid | Train Scale | Test Scale | Key Diversity Role |
| :---: | :--- | :---: | :---: | :---: | :--- |
| **A** | `v20_official` | 4-Scale (R50) | `1024` | `800` | Compact global context baseline |
| **B** | `v23_highres` | 4-Scale (R50) | `1280` | `1024` | High-res fine-tuning branch |
| **C** | `v25_coco1280` | 4-Scale (R50) | `1280` | `1024` | **Independent COCO cold-start** (best single model: `0.6355`) |
| **D** | `v25_coco1280` | 4-Scale (R50) | `1280` | `1280` | High-scale inference view of `v25` |
| **F** | `v24_multiscale` | 4-Scale (R50) | `1280` | `1024` | Multi-scale jittered branch |
| **E** | `v26_2048` | 4-Scale (R50) | `2048` | `2048` | **Native-resolution** training (`11.4` px defects un-downsampled) |
| **L** | `v26_2048` | 4-Scale (R50) | `2048` | `1792` | Mid-high inference view of `v26` |
| **H** | `v27_allin` | **5-Scale (Stride-4)** | `1024` | `1024` | Stride-4 pyramid + Copy-Paste small-object augmentation |

---

### 1.3 Intra-Model NMS + Inter-Model Weighted Box Fusion (WBF)

Each prediction stream $`m \in \{1, \dots, M\}`$ ($M = 8$) first undergoes **intra-model class-wise NMS** ($`\mathrm{IoU} \le 0.55`$) so duplicate boxes from the same model cannot dilute confidence scores. Surviving boxes of the same class are then clustered greedily across streams whenever $`\mathrm{IoU}(b_i, b_{\mathrm{seed}}) > \tau_{\mathrm{wbf}}`$ ($`\tau_{\mathrm{wbf}} = 0.55`$) and fused (`scripts/wbf_eval.py`):

```math
\hat{b} = \frac{\sum_{i \in \mathcal{K}} s_i\, b_i}{\sum_{i \in \mathcal{K}} s_i}, \qquad \hat{s} = \left(\frac{1}{\lvert \mathcal{K} \rvert}\sum_{i \in \mathcal{K}} s_i\right) \cdot \frac{\min(\lvert \mathcal{K} \rvert,\, M)}{M},
```

where $`\mathcal{K}`$ indexes the matched boxes in a cluster and $`s_i`$ denotes each candidate's confidence score. Multi-view consensus boosts `macro mAP@50` from `0.6355` (best single stream) to **`0.6928`** (`+0.0573`).

---

### 1.4 Stage-2 Gated High-Resolution Local Refinement (`Refine`)

Error diagnosis revealed that on tiny defects (`bd` median short side $11.4$ px), full-image detectors often classify the defect correctly while missing the strict $`\mathrm{IoU} \ge 0.50`$ threshold by $`\approx 2.5`$ px due to downsampling.

Stage 2 (`scripts/refine_loc.py`) applies a lightweight 4-block CNN (`1.1 MB`, `refine_big.pth`) purely for **class-agnostic localization regression** on native $`2048 \times 2048`$ crops:

1. **Gate condition**: triggered only for candidate boxes belonging to target classes $`c \in \{\texttt{bd}, \texttt{bmss}\}`$ whose major side satisfies $`2 \le \max(w, h) \le 128`$ px.
2. **High-resolution RoI crop**: centered at $`(c_x, c_y)`$ with square side $`S = k_{\mathrm{roi}}\max(w, h)`$ ($`k_{\mathrm{roi}} = 2.5`$, edge-padded), resized to $`96 \times 96`$.
3. **Training objective**: synthetic jittering of ground-truth centers and scales ($`\delta_c \sim \mathcal{U}[-0.55, 0.55]`$, $`\log s \sim \mathcal{N}(0, 0.75^2)`$) trains the regressor $`f_\phi`$ under weighted Smooth-L1 loss ($`w_c = 4.0, w_s = 1.0`$):

```math
\begin{aligned}
t^* &= \left[\frac{c_x^* - c_x}{S},\; \frac{c_y^* - c_y}{S},\; \log\frac{w^*}{w},\; \log\frac{h^*}{h}\right], \\
\mathcal{L}_{\mathrm{ref}} &= \frac{1}{4}\sum_{j=1}^{4} w_j\,\mathrm{SmoothL1}\bigl(\hat{t}_j,\, t_j^*\bigr), \qquad w = (4,\, 4,\, 1,\, 1).
\end{aligned}
```

4. **Bounded damped box update** (with damping $`\alpha \in (0, 1]`$ and log-scale clamp $`\tau_{\log} = 0.7`$):

```math
\begin{aligned}
\tilde{c}_x &= (1 - \alpha)\,c_x + \alpha\,(c_x + \hat{t}_1 S), \qquad \tilde{c}_y = (1 - \alpha)\,c_y + \alpha\,(c_y + \hat{t}_2 S), \\
\tilde{w} &= \mathrm{clip}\Bigl((1 - \alpha)\,w + \alpha\,w\exp\bigl(\mathrm{clip}(\hat{t}_3, -\tau_{\log}, \tau_{\log})\bigr),\; 0.5\,w,\; 2.0\,w\Bigr), \\
\tilde{h} &= \mathrm{clip}\Bigl((1 - \alpha)\,h + \alpha\,h\exp\bigl(\mathrm{clip}(\hat{t}_4, -\tau_{\log}, \tau_{\log})\bigr),\; 0.5\,h,\; 2.0\,h\Bigr).
\end{aligned}
```

Gated Stage-2 refinement lifts final offline `macro mAP@50` from `0.6928` to **`0.6953`**.

---

### 1.5 Multi-Protocol Industrial Evaluation (`eval_all_metrics.py`)

In addition to standard COCO `macro mAP@50` (arithmetic mean across all 17 categories), `scripts/eval_all_metrics.py` reports industrial inspection metrics across IoU thresholds $`\{0.50, 0.75, 0.80\}`$ and 12 confidence thresholds $`[0.05, 0.70]`$:

```math
\mathrm{Recall} = \frac{\mathrm{TP}}{N_{\mathrm{GT}}}, \qquad \mathrm{Precision} = \frac{\mathrm{TP}}{\mathrm{TP} + \mathrm{Mis} + \mathrm{FP}}, \qquad \mathrm{OverDet} = \frac{\mathrm{Mis} + \mathrm{FP}}{\mathrm{TP} + \mathrm{Mis} + \mathrm{FP}}, \qquad \mathrm{MisRate} = \frac{\mathrm{Mis}}{\mathrm{TP} + \mathrm{Mis}},
```

where $`\mathrm{Mis}`$ counts localization hits assigned to the wrong defect category and $`\mathrm{FP}`$ counts background false alarms. Both **box-level** and **image-level** protocols are output simultaneously.

---

## 2. 17 Textile Defect Categories

Category IDs in COCO annotations are 1-indexed (`1–17`, matching `fabric_dino/classes.txt`):

| ID | Code | Defect Type (ZH) | ID | Code | Defect Type (ZH) | ID | Code | Defect Type (ZH) |
| :---: | :--- | :--- | :---: | :--- | :--- | :---: | :--- | :--- |
| 1 | `lj` | 垃圾 (Debris) | 7 | `cq` | 串气 (Air Channel) | 13 | `zy` | 皱印 (Wrinkle) |
| 2 | `bd` | 白点 (White Dot) | 8 | `zj` | 纸接 (Paper Splice) | 14 | `pd` | 破洞 (Hole) |
| 3 | `heidian` | 黑点 (Black Dot) | 9 | `bj` | 布接 (Cloth Splice) | 15 | `HD` | 横档 (Weft Bar) |
| 4 | `wy` | 污印 (Stain) | 10 | `jt` | 接头 (Joint) | 16 | `cy` | 重影 (Ghosting) |
| 5 | `zyc` | 纸异常 (Paper Anomaly) | 11 | `yy` | 压印 (Press Mark) | 17 | `jiaodai` | 胶带 (Tape) |
| 6 | `zmty` | 脏面条印 (Dirty Streak) | 12 | `bmss` | 表面损伤 (Surface Damage) | | | |

---

## 3. Results

### Progressive Milestone Summary (Official 17-Class Test Set, 273 Images)

| Stage / Track | Model Configuration | Macro mAP@50 ↑ | Notes |
| :--- | :--- | :---: | :--- |
| **Online Track** | `YOLO26` (`runs_clean/baseline/weights/best.pt`) | `0.5612` | End-to-end real-time deployment ($`\ge 30`$ FPS `@1024`) |
| **Single DINO** | `DINO-R50 v20` (`@832`) | `0.5900` | Initial official-split baseline |
| **Single DINO** | `DINO-R50 v23` (`@1280`) | `0.6070` | High-resolution fine-tuning |
| **Single DINO** | `DINO-R50 v25_coco1280` (`@1024`) | `0.6355` | Independent COCO cold-start (best single model) |
| **Multi-View Fusion** | **8-View WBF** (6 DINO-R50 Models, $`\tau_{\mathrm{wbf}} = 0.55`$) | `0.6928` | **+0.0573** over best single model |
| **Final CSFR-Net** | **8-View WBF + Gated Stage-2 Refinement** (`refine_big.pth`) | **0.6953** | Refines `bd` / `bmss` boxes in `[2, 128]` px on native `2048×2048` crops |

<details>
<summary><strong>Early v14–v18 validation iteration log (see <code>fabric_dino/ablation_table.xlsx</code> for full 18-version record)</strong></summary>

| Version | Key Modification | Val mAP@50 |
| :---: | :--- | :---: |
| `v14` | Initial 70/15/15 3-way split | `0.620` |
| `v15` | Supplemented 5 rare/weak defect classes | `0.641` |
| `v16` | Added generative AI augmentation (net gain $`\approx 0`$) | `0.634` |
| `v17` | 36 epochs + cosine LR + EMA (worse than 24 epochs) | `0.587` |
| `v18` | 24 epochs + MultiStepLR + `jt`/`bmss` supplementation (TTA + WBF) | `0.628` |

</details>

---

## 4. Environment & Reproduction

> [!IMPORTANT]
> **Separate Conda Environments Required**: The offline DINO-R50 track (`torch==2.7.1`, `mmdet==3.3.0`, `numpy==2.2.6`) and the online YOLO26 track (`torch==2.11.0`, `ultralytics==8.4.129`, `numpy==1.26.4`) have conflicting `torch`/`numpy` pins and **must be installed in two separate environments**. Lock `mmdet==3.3.0` strictly.

### 4.1 Environment Setup

```bash
# 1) Offline Precision Track (DINO-R50)
conda create -n csfr-dino python=3.10 -y && conda activate csfr-dino
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
pip install -U openmim
mim install mmengine==0.10.7 mmcv==2.2.0 mmdet==3.3.0
pip install -r requirements_dino.txt

# 2) Online Real-Time Track (YOLO26)
conda create -n csfr-yolo python=3.10 -y && conda activate csfr-yolo
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements_yolo.txt
```

Verify installation inside `fabric_dino/`:

```bash
python verify_install.py           # verifies torch / CUDA / mmcv / mmdet / CUDA NMS ops
PYTHONPATH=. python sanity_dino.py # verifies DINO model instantiation
python scripts/infer.py --help     # verifies YOLO26 inference entrypoint
```

### 4.2 Single-Model End-to-End Inference & Speed Benchmark

Both deployment tracks share identical JSON output format (`model`, `imgsz`, `conf_thr`, `class_names`, `images[].detections[]`, `summary`):

```bash
cd fabric_dino

# Online Real-Time Track (YOLO26) + Speed Benchmark
python scripts/infer.py \
  --weights runs_clean/baseline/weights/best.pt \
  --source /path/to/images --imgsz 1024 --conf 0.05 \
  --json out_yolo.json --save-vis --bench 100 --bench-warmup 20

# Offline Review Track (DINO-R50)
PYTHONPATH=. python scripts/infer_dino.py \
  --config mmdetection/configs/dino/custom_dino_r50_4scale_fabric_v25_coco1280.py \
  --checkpoint work_dirs/dino_fabric_v25_coco1280/best_coco_bbox_mAP_50_epoch_23.pth \
  --source /path/to/images --imgsz 1024 --fp16 --json out_dino.json
```

### 4.3 Full 8-View WBF + Stage-2 Gated Refinement Reproduction

Place COCO-format evaluation data under `fabric_dino/data/fabric_coco_official/` (1-indexed categories `1–17`):

```bash
cd fabric_dino
G=data/fabric_coco_official/annotations/instances_test.json

# Step 1: Export raw.pkl for each of the 8 views via _test_safe.py (template)
python _test_safe.py \
  mmdetection/configs/dino/custom_dino_r50_4scale_fabric_v25_coco1280.py \
  work_dirs/dino_fabric_v25_coco1280/best_coco_bbox_mAP_50_epoch_23.pth \
  --work-dir work_dirs/test_v25_s1024 --out work_dirs/test_v25_s1024/raw.pkl \
  --cfg-options test_dataloader.dataset.pipeline.1.scale="(1024,1024)"

# Step 2: 8-View Weighted Box Fusion (0.6928 macro mAP@50)
DUMP_PKL=work_dirs/fuse_best.pkl python scripts/wbf_eval.py $G \
  work_dirs/test_v20_ep21/raw.pkl  work_dirs/test_v23_s1024/raw.pkl \
  work_dirs/test_v25_s1024/raw.pkl work_dirs/test_v25/raw.pkl \
  work_dirs/test_v26_s2048/raw.pkl work_dirs/test_v24_s1024/raw.pkl \
  work_dirs/test_v27/raw.pkl       work_dirs/test_v26_s1792/raw.pkl

# Step 3: Stage-2 Gated Local Refinement (0.6928 -> 0.6953 macro mAP@50)
python scripts/refine_loc.py apply \
  --gt $G --pkl work_dirs/fuse_best.pkl \
  --imgdir data/fabric_coco_official/test \
  --model work_dirs/refine/refine_big.pth \
  --out work_dirs/fuse_best_refined.pkl \
  --classes bd bmss --min-hv 2 --max-hv 128

# Step 4: Multi-Protocol Industrial Metrics
python scripts/eval_all_metrics.py $G work_dirs/fuse_best_refined.pkl
```

---

## 5. Repository Layout & Excluded Assets

```text
CSFR-Net/
├── README.md                     # Project overview, methodology, and reproduction guide
├── 交付清单.md / 企业详细测试指南.md  # Enterprise delivery manifest & detailed QA test guide (ZH)
├── verify_delivery.py            # Pure-stdlib delivery integrity & MD5 self-check
├── requirements_dino.txt         # Offline DINO-R50 track pinned dependencies
├── requirements_yolo.txt         # Online YOLO26 track pinned dependencies
├── dataset_configs/              # Clean dataset split & distillation YAML configs
├── legacy_single_class_yolo26/   # Early per-class distributed YOLO26 training pipeline
└── fabric_dino/                  # Main training, fusion, refinement & evaluation codebase
    ├── _train_safe.py / _test_safe.py      # Portable MMDetection training & inference entrypoints
    ├── repeat_factor_sampler.py            # Long-tail RepeatFactorSampler (RFS)
    ├── class_box_scale.py                  # Granularity-aware ClassBoxScale transform
    ├── classes.txt / MD5SUMS.txt           # 17 defect classes & 8-checkpoint MD5 manifest
    ├── ablation_table.xlsx                 # Historical 18-version ablation ledger
    ├── mmdetection/configs/dino/           # Custom 4-scale & 5-scale DINO-R50 configs (v2–v31)
    └── scripts/
        ├── infer.py / infer_dino.py        # Unified YOLO26 & DINO-R50 deployment scripts
        ├── wbf_eval.py / wbf_lib.py        # Intra-model NMS + inter-model WBF engine
        ├── refine_loc.py                   # Stage-2 gated high-resolution RoI refinement CNN
        └── eval_all_metrics.py             # Box-level & image-level multi-protocol evaluator
```

### Excluded Large Binaries & Competition Data

> [!NOTE]
> The competition dataset (`fabric_coco_official`) is proprietary and non-redistributable. Model checkpoints exceed GitHub's 100 MB single-file limit and are excluded from Git tracking; their exact paths and MD5 digests are recorded in `fabric_dino/MD5SUMS.txt` and verified by `python verify_delivery.py` once staged:

| # | Checkpoint Path (Relative to `fabric_dino/`) | Size | MD5 Checksum |
| :---: | :--- | :---: | :--- |
| 1 | `work_dirs/dino_fabric_v20_official/best_coco_bbox_mAP_50_epoch_21.pth` | 203.0 MB | `c3d7763bbe2f9ce11dd3d57ee84eb216` |
| 2 | `work_dirs/dino_fabric_v23_highres/best_coco_bbox_mAP_50_epoch_12.pth` | 194.0 MB | `c9e199baedca9a28a4ae0107a62f396e` |
| 3 | `work_dirs/dino_fabric_v24_multiscale/best_coco_bbox_mAP_50_epoch_12.pth` | 194.0 MB | `22d7d0db0d266b3a47dda7209becac33` |
| 4 | `work_dirs/dino_fabric_v25_coco1280/best_coco_bbox_mAP_50_epoch_23.pth` | 205.0 MB | `6744a8a9a1e6419103d18357c2a07ddc` |
| 5 | `work_dirs/dino_fabric_v26_2048/best_coco_bbox_mAP_50_epoch_9.pth` | 191.0 MB | `ca4fb4458e5975b51812a8035feceaa7` |
| 6 | `work_dirs/dino_fabric_v27_allin/best_coco_bbox_mAP_50_epoch_16.pth` | 197.1 MB | `29f798591e997bcf4ab8e49c447e1d5a` |
| 7 | `work_dirs/refine/refine_big.pth` | 1.1 MB | `2f8ec333718bdc87cb825a6a45613247` |
| 8 | `runs_clean/baseline/weights/best.pt` | 42.2 MB | `fb5bb3ea5fb8a615a7df2f7fa38a7ef1` |

---

## 6. 中文摘要

- **任务背景**：面向 $`2048 \times 2048`$ 高分辨率纺织/人造革表面质检场景，完成 **17 类有监督布匹瑕疵检测**，重点攻克极小目标（如白点 `bd` 短边中位数 $11.4$ px、黑点 `heidian` $11.0$ px）、长尾类别不均衡与跨分布框粒度差异三大难点。
- **双轨方案**：
  1. **离线高精度轨（CSFR-Net）**：结合长尾过采样（`RepeatFactorSampler`）、类别级框缩放（`ClassBoxScale`）、5-Scale Stride-4 特征金字塔与小目标 Copy-Paste 增强，构建 **6 模型 / 8 尺度视角 DINO-R50 集成**；通过模型内去重 NMS + 跨模型加权框融合（WBF）将 17 类 `macro mAP@50` 从最优单模型 `0.6355` 提升至 **`0.6928`**（**+0.0573**）；随后接入轻量化 **二阶段门控局部精修网络**（`Refine`，仅 $1.1$ MB），在 $`2048 \times 2048`$ 原图上针对 `bd`/`bmss` 类的 $`[2, 128]`$ px 候选框重裁 RoI 做二次定位回归，进一步将精度推进至 **`0.6953`**。
  2. **在线实时轨（YOLO26）**：与 DINO 侧共享完全一致的端到端推理接口与 JSON 输出协议，在 $`1024 \times 1024`$ 输入下达到 `0.5612` `macro mAP@50` 及实时吞吐（$`\ge 30`$ FPS）。
- **工程与评测**：配套 `eval_all_metrics.py` 一键输出框级/图像级多 IoU 阈值下的检出率、精确率、F1、过检率与误检率，并提供纯标准库交付自检脚本 `verify_delivery.py` 与完整企业测试指南（详见 [企业详细测试指南.md](企业详细测试指南.md)）。
- **未包含资产**：赛题私有图像数据与 8 份训练权重（因单文件超 GitHub 100 MB 限制未纳入版本库，路径与 MD5 清单见 §5 与 `fabric_dino/MD5SUMS.txt`）。
