# Seven real cameras, two virtual views

## Occupancy and Model Y

[![Five seconds of real AV2 ring cameras and two reconstructed Model Y views](result/model-y-occupancy.webp)](result/model-y-occupancy.mp4)

```mermaid
flowchart LR
    S["AV2 front stereo pair"] --> D["Rectify + original StereoSGBM matcher"]
    D --> V["Original KITTI 20 cm occupancy grid"]
    V --> P["Pose-aligned road and side planes + locally supported inverse depth"]
    R["Current and past calibrated ring RGB"] --> W["Bilinear camera texture at each virtual pixel"]
    P --> W
    W --> C["Visibility-weighted image composite at 384 × 384"]
    R --> N["Current four-frame DINOv3 / MeanFlow chunk"]
    N --> H["Fill pixels without a usable source"]
    H --> C
    C --> M["Project metric Model Y and export at camera timestamps"]
```

This sequence spans 50 frames at 10 Hz from AV2 validation log `02678d04-cc9f-3148-9f95-1ba66347dff9`. Stereo depth comes from the two dedicated, synchronized front cameras. The seven ring cameras supply surround appearance. We rectify the stereo pair using its AV2 calibration, run the repository’s left/right-consistent matcher, and call the same voxel projection and occupancy functions as the KITTI baseline. Each frame exports a metric grid distinguishing unknown, free and occupied cells, plus the transform from grid coordinates to AV2 city coordinates. [Stereo matcher](../../baselines/stereo/demo.py) · [Original voxel reconstruction](../../baselines/stereo/kitti.py) · [AV2 camera model](https://github.com/argoverse/av2-api/blob/main/src/av2/geometry/camera/pinhole_camera.py)

### From occupied cells to camera texture

Both virtual views render at **384 × 384**. Each occupied cell contributes a 3D position. The renderer fits a road plane to low stereo returns and vertical planes to elevated returns along each side of the road. Consistent neighboring returns refine inverse depth on a 96 × 96 grid. The correction is bounded to keep isolated disparity errors from bending a whole lane or facade. Unsupported rays use the fitted planes or a distant surface.

For each virtual pixel, the renderer projects its estimated 3D position into the original color images, tests source visibility against occupied points and samples the image bilinearly. It weights cameras by viewing angle, distance to the virtual eye and distance from the sensor border. It also samples exposures about 0.8 and 1.6 seconds earlier when available. Up to two seconds of preceding footage initialize the geometry and texture history before the clip starts. The trained one-step head fills the remaining pixels. The procedural Model Y is drawn last. [Surface and texture implementation](surfaces.py)

[![At 2.70 seconds the old and updated renderers show the same two views. The road markings and bridge texture can be compared at the same instant.](result/texture-comparison.jpg)](result/texture-comparison.mp4)

**Same-clip check.** In the comparison above, the original color-splat renderer is on top and the updated renderer is below. Both use the same 50 output timestamps. The new renderer also reads the preceding two seconds to initialize its history. To check flicker on the road, we resize both runs to 160 × 160 per view, project a ground patch into the next frame using recorded ego motion, and compare RGB on a 0–255 scale. The patch extends 3–12 m ahead or behind the ego origin and 3 m to either side. The mean over 49 adjacent pairs is **8.32 → 4.21** in the forward view and **8.28 → 4.76** in the rearward view. This measures local temporal consistency on an assumed ground plane. There is no overhead ground truth for 3D accuracy. [Measurements](result/road-stability.json) · [Evaluation code](road_stability.py)

The right-hand panels show camera texture where neighboring stereo measurements supported the depth estimate. Averaged before the Model Y overlay, these regions account for **73.2%** of the forward view and **54.8%** of the rearward view. Thin objects, bridge edges and moving traffic can still warp or double across source views. [Example occupancy grid](result/occupancy-frame000.npz) · [Per-frame support](result/occupancy-metrics.json) · [Video timestamps and source fractions](result/occupancy-demo.json)

From the repository root, use the DINOv3 checkout and checkpoint in the setup section below. Install `imageio-ffmpeg` for timestamped MP4 export. The example runs on CPU. CUDA can be selected for neural inference.

```sh
python -m pip install imageio-ffmpeg
python neural/ring/occupancy.py --cache data/av2-raw --out run-ring-occ --frames 50 --stride 2
python neural/ring/infer.py --clip run-ring-occ/clip.npz --occupancy run-ring-occ/occupancy.npz \
  --checkpoint "$checkpoint" --meta-repo vendor/dinov3 --head neural/ring/result/ring-flow.pt \
  --out run-ring-occ/video --demo --device cpu
```

The first command-line program writes the source clip, synchronized guides, and per-frame grids in `grids/`. Cell centers in grid coordinates are `origin + (index + 0.5) * voxel_m`. Apply the saved `city_from_grid` transform to compare cells across frames. The second program writes an MP4, an animated WebP, and the video timing record. It verifies MP4 presentation timestamps against the front-center camera and decodes the video before returning. The A100 timing further below measures the neural-only path.

## Four-frame neural baseline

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

The camera behind the vehicle looks forward. The camera ahead looks rearward. Both sit 4.5 m above the ego origin at a longitudinal offset of 8 m and pitch down 23°. Both poses are rendered at every timestamp. The projection assumes a level road and a far surface at up to 75 m. Upright objects can stretch and occluded surfaces can be missing. The neural-only baseline reads ring RGB. The five-second demo above adds measured occupancy in the compositor.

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
