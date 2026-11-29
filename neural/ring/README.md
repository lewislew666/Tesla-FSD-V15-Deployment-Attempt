# Seven real cameras, two virtual views

Each column in the top strip is a recorded AV2 camera. Below it, each virtual pose has a projection target and a one-step prediction from the published head. The animation uses the front-center camera timestamps. This held-out excerpt lasts 0.20 s including the last frame’s display interval. Black areas in the comparison mark pixels outside the projection support.

![Four-frame synchronized validation clip with all seven camera inputs, forward and rearward targets and DINOv3-conditioned predictions](result/comparison.webp)

The experiment adopts the seven-camera input, two elevated views and four-frame generation unit of QiangSir1976’s **SanBengZi Reality View**. That project describes a frozen DINOv2 encoder and a 31.6M-parameter video MeanFlow. Here we use the repository’s frozen DINOv3 ViT-S/16 encoder and independently train a 105,641-parameter RGB rendering head. The two projects use different targets, resolutions and evaluation protocols. [Reference project](https://github.com/QiangSir1976/SanBengZi-Reality-View)

## How an image is produced

```mermaid
flowchart LR
    A["7 synchronized RGB cameras × 4 frames"] --> R["160 × 96 per input"]
    R --> D["Frozen DINOv3 patch encoder"]
    D --> F["Fuse camera slots and accumulate past features within chunk"]
    F --> G["Two view-specific RGB guides"]
    N["Gaussian noise"] --> M["One MeanFlow velocity evaluation"]
    G --> M
    M --> O["40 × 40 RGB per view, upsample to 160 × 160"]
    A --> P["Full-resolution RGB + AV2 calibration"]
    P --> T["Ground / far-plane projection + visibility mask"]
    T -. training and evaluation .-> M
```

The camera behind the vehicle looks forward. The camera ahead looks rearward. Both sit 4.5 m above the ego origin at a longitudinal offset of 8 m and pitch down 23°. Both poses are rendered at every timestamp. The projection assumes a level road and a far surface at up to 75 m. Upright objects can stretch and occluded surfaces can be missing. This branch has no occupancy or depth input. The repository’s stereo occupancy reconstruction and Model Y composite belong to the [KITTI demo](../../README.md#chase-renderer-pipeline).

The encoder sees seven resized images per timestamp. The head mixes their patch features and uses a cumulative mean over the current and earlier frames in each chunk. The loss combines a MeanFlow derivative target with a masked one-step RGB endpoint loss. At inference, the model reads ring RGB and samples Gaussian noise. Only the evaluation overlay reads the target and its mask.

## Held-out result

Two official AV2 training logs supplied eight timestamps in total. A separate official validation log supplied four. Each timestamp contains seven real exposures. Both learned variants ran for 300 updates on an NVIDIA A100 PCIe 40 GB, with the same seed, clips, loss and output resolution. The DINOv3 features were cached on the GPU machine before training. The score is mean absolute RGB error on a 0–1 scale over supported pixels, where lower is better.

| Method | Forward MAE | Rearward MAE |
| --- | ---: | ---: |
| Training-set mean image for each view | 0.1510 | 0.1547 |
| Learned RGB encoder + one-step head | 0.1505 | 0.1896 |
| Frozen DINOv3 + one-step head | 0.1437 | 0.1546 |
| Calibrated warp of the seven **resized inputs** | **0.0290** | **0.0277** |

DINOv3 improved both views over the learned RGB encoder on this clip. The forward prediction retains coarse color and layout. The rearward prediction barely improves on the static mean. Both blur lane markings and traffic. Evaluation covers 86.2% of forward pixels and 71.7% of rearward pixels. The calibrated warp preserves more detail because it uses the same projection geometry that defines the targets. These errors measure agreement with synthetic camera projections. There is no overhead recording or vehicle-control evaluation. [DINOv3 metrics and log IDs](result/dinov3.json) · [RGB metrics](result/rgb.json) · [Warp metrics](result/geometry.json)

![Full-resolution projection targets next to direct warps from the reduced-resolution camera inputs](result/geometry.jpg)

**A100 inference timing.** On one four-frame chunk, the median was **16.9 ms** and p95 was **21.8 ms** over 50 synchronized calls after 10 warmups. Timing begins with resized RGB in CPU memory and includes upload, all 28 DINOv3 encodings, the one-step head and upsampling for both views. It ends with the outputs on the GPU. The first and last input exposures are 150 ms apart. Acquisition, image decoding and display add latency. [Timing record](result/latency.json)

## Reproduce

Run from the repository root with a CUDA-enabled PyTorch installation, Python, curl and Git. Obtain the Meta ViT-S/16 checkpoint under its original filename. [Meta DINOv3](https://github.com/facebookresearch/dinov3)

```sh
python -m pip install -r neural/requirements.txt -r requirements.txt pyarrow scipy
git clone https://github.com/facebookresearch/dinov3.git vendor/dinov3
git -C vendor/dinov3 checkout 6876159a11b4df116f30f667f8c9888617df0751
checkpoint=/path/to/dinov3_vits16_pretrain_lvd1689m-08c60483.pth
python neural/ring/prepare.py --cache data/av2-raw --out data/ring \
  --train-logs 2 --val-logs 1 --frames 4
```

**Render with the published head.** The input pack only needs the seven RGB images in preparation order and their nanosecond timestamps. The output shows the unmasked forward and rearward predictions side by side.

```sh
python neural/ring/infer.py --clip data/ring/val/02678d04-cc9f-3148-9f95-1ba66347dff9.npz \
  --checkpoint "$checkpoint" --meta-repo vendor/dinov3 --head neural/ring/result/ring-flow.pt \
  --out run-ring-infer --device cuda --benchmark
```

**Train both heads and score the geometry baseline.**

```sh
python neural/ring/encode.py --data data/ring --out data/ring-features \
  --checkpoint "$checkpoint" --meta-repo vendor/dinov3 --device cuda
python neural/ring/train.py --data data/ring --features data/ring-features \
  --out run-ring-dino --device cuda --steps 300
python neural/ring/train.py --data data/ring --out run-ring-rgb --device cuda --steps 300
python neural/ring/compare_geometry.py --data data/ring --cache data/av2-raw --out run-ring-warp
```

Preparation takes a contiguous block around each selected log’s midpoint. Each non-front exposure must be within 25 ms of the front-center timestamp, and each camera’s timestamps must advance. To try more scenes or longer clips, use fresh data and feature output directories and increase the preparation counts. Prepared clips and feature caches are held in host RAM during training.

## Data and credits

Argoverse 2 imagery © 2021 Argo AI, LLC. The comparison media are resized, reprojected, generated and annotated adaptations shared under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Dataset citation: Wilson et al., *Argoverse 2: Next Generation Datasets for Self-driving Perception and Forecasting*, NeurIPS Datasets and Benchmarks, 2021. [Dataset and paper](https://www.argoverse.org/av2.html) · [Argoverse terms](https://www.argoverse.org/about.html#terms-of-use)
