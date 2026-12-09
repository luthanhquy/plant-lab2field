## Table 1: EfficientNetV2-S (mean ± std over seeds; [mean 95% bootstrap half-width])

| Recipe | n | PV acc | PD-crop acc | PD-crop F1 | PD-image acc | PD-image F1 |
|---|---|---|---|---|---|---|
| Weak | 3 | 0.997 ± 0.001 | 0.299 ± 0.018 | 0.273 ± 0.004 [0.038] | 0.321 ± 0.028 | 0.289 ± 0.026 [0.051] |
| Strong | 3 | 0.997 ± 0.000 | 0.374 ± 0.021 | 0.339 ± 0.020 [0.044] | 0.326 ± 0.017 | 0.297 ± 0.016 [0.053] |
| Strong + CutMix | 3 | 0.997 ± 0.001 | 0.392 ± 0.010 | 0.325 ± 0.018 [0.040] | 0.343 ± 0.004 | 0.303 ± 0.013 [0.053] |
| AugMix | 3 | 0.997 ± 0.000 | 0.351 ± 0.003 | 0.297 ± 0.005 [0.041] | 0.287 ± 0.006 | 0.241 ± 0.012 [0.046] |
| Strong + swap | 3 | 0.997 ± 0.001 | 0.388 ± 0.021 | 0.334 ± 0.021 [0.043] | 0.342 ± 0.013 | 0.306 ± 0.017 [0.055] |
| Strong + swap + consistency | 3 | 0.997 ± 0.000 | 0.391 ± 0.010 | 0.330 ± 0.007 [0.042] | 0.326 ± 0.004 | 0.292 ± 0.004 [0.055] |

## Table 2: backbones, PD-crop macro-F1 strong vs strong+swap+consistency

| Backbone | Params (M) | FPS bs1 fp16 | VRAM GB (strong/swapcons) | Strong | + swap + cons | Δ (rounded means) |
|---|---|---|---|---|---|---|
| MobileNetV3-L | 4.2 | 230 | 0.9/1.5 | 0.292 ± 0.016 | 0.332 ± 0.010 | +0.040 |
| EfficientNetV2-S | 20.2 | 86 | 2.7/5.0 | 0.339 ± 0.020 | 0.330 ± 0.007 | -0.009 |
| ConvNeXt-T | 27.8 | 226 | 2.4/4.3 | 0.334 ± 0.022 | 0.354 ± 0.007 | +0.020 |
| DINOv2 ViT-S/14 | 21.6 | 233 | 1.8/3.3 | 0.200 ± 0.023 | 0.256 ± 0.006 | +0.056 |

Paired (backbone, seed): 10/12 improve, mean +0.027, Wilcoxon p = 0.0161

## Table 3: references (PD-crop / PD-image)

| Model | PV acc | PD-crop acc | PD-crop F1 | PD-image acc | PD-image F1 |
|---|---|---|---|---|---|
| probe_dinov2_s | 0.983 | 0.416 | 0.383 | 0.449 | 0.437 |
| probe_clip_b16 | 0.983 | 0.274 | 0.242 | 0.343 | 0.314 |
| EfficientNetV2-S Strong + swap | 0.997 ± 0.001 | 0.388 ± 0.021 | 0.334 ± 0.021 | 0.342 ± 0.013 | 0.306 ± 0.017 |
| EfficientNetV2-S Strong + swap + consistency | 0.997 ± 0.000 | 0.391 ± 0.010 | 0.330 ± 0.007 | 0.326 ± 0.004 | 0.292 ± 0.004 |
| DINOv2 ViT-S/14 Strong | 0.992 ± 0.000 | 0.232 ± 0.017 | 0.200 ± 0.023 | 0.205 ± 0.009 | 0.174 ± 0.006 |
| + fine-tune 5/class (n=137), 3 seeds | – | 0.459 ± 0.013 | 0.428 ± 0.022 | 0.492 ± 0.015 (before 0.326 ± 0.004) | 0.473 ± 0.012 |
| + fine-tune 10/class (n=272), 3 seeds | – | 0.496 ± 0.005 | 0.477 ± 0.005 | 0.559 ± 0.013 (before 0.326 ± 0.004) | 0.549 ± 0.013 |

## Table 4: diagnostics EfficientNetV2-S (mean over seeds)

| Recipe | BG-only acc | PV EBPG | PD-image EBPG |
|---|---|---|---|
| Weak | 0.220 ± 0.064 | 0.767 ± 0.015 | 0.777 ± 0.018 |
| Strong | 0.652 ± 0.018 | 0.728 ± 0.005 | 0.780 ± 0.015 |
| Strong + CutMix | 0.669 ± 0.043 | 0.638 ± 0.006 | 0.775 ± 0.012 |
| AugMix | 0.529 ± 0.031 | 0.756 ± 0.012 | 0.778 ± 0.013 |
| Strong + swap | 0.673 ± 0.038 | 0.802 ± 0.016 | 0.794 ± 0.021 |
| Strong + swap + consistency | 0.660 ± 0.030 | 0.799 ± 0.008 | 0.800 ± 0.014 |

Chance: BG-only 1/28 = 0.036, PV EBPG 0.463, PD EBPG 0.658

## Table 5: diagnostics per backbone, strong → swap+cons

| Backbone | BG-only acc | PD-image EBPG |
|---|---|---|
| MobileNetV3-L | 0.562 → 0.538 | 0.735 → 0.739 |
| EfficientNetV2-S | 0.652 → 0.660 | 0.780 → 0.800 |
| ConvNeXt-T | 0.570 → 0.589 | 0.771 → 0.780 |
| DINOv2 ViT-S/14 | 0.231 → 0.241 | 0.705 → 0.695 |

## Table 6: ablations EfficientNetV2-S (3 seeds); paired Δ vs reference

| Variant | n | PV acc | PD-crop F1 | PD-image F1 | Δ PD-crop F1 vs ref (paired) |
|---|---|---|---|---|---|
| Swap + cons., λ=0.5 | 3 | 0.9972 ± 0.0008 | 0.337 ± 0.020 | 0.319 ± 0.021 | +0.007 (range -0.003…+0.027) |
| Swap + cons., λ=1 (reference) | 3 | 0.9973 ± 0.0004 | 0.330 ± 0.007 | 0.292 ± 0.004 |  |
| Swap + cons., λ=2 | 3 | 0.9970 ± 0.0001 | 0.318 ± 0.010 | 0.307 ± 0.022 | -0.012 (range -0.024…+0.005) |
| Swap + cons., heuristic masks | 3 | 0.9946 ± 0.0025 | 0.331 ± 0.012 | 0.285 ± 0.016 | +0.001 (range -0.005…+0.004) |
| Strong, leaf-grouped split (reference) | 3 | 0.9972 ± 0.0003 | 0.339 ± 0.020 | 0.297 ± 0.016 |  |
| Strong, random image-level split | 3 | 0.9985 ± 0.0005 | 0.322 ± 0.023 | 0.297 ± 0.008 | -0.017 (range -0.034…+0.004) |
| Swap + cons., 22 classes, fully leaf-grouped | 3 | 0.9981 ± 0.0004 | 0.349 ± 0.007 | 0.299 ± 0.047 |  |

22-class variant: 369 crops

## Table 7: DINOv2 ViT-S/14 fine-tuning settings (strong augmentation)

| Setting | n | PV acc | PD-crop F1 | PD-image F1 |
|---|---|---|---|---|
| lr 3e-4, one-cycle (CNN setting) | 3 | 0.992 ± 0.000 | 0.200 ± 0.023 | 0.174 ± 0.006 |
| lr 1e-5, warm-up+cosine | 3 | 0.996 ± 0.000 | 0.388 ± 0.016 | 0.370 ± 0.011 |
| lr 3e-5, warm-up+cosine | 3 | 0.996 ± 0.001 | 0.358 ± 0.020 | 0.318 ± 0.019 |
| lr 5e-5, warm-up+cosine | 3 | 0.996 ± 0.000 | 0.327 ± 0.013 | 0.277 ± 0.005 |
| LP-FT (2 ep. probe, then lr 1e-5) | 3 | 0.997 ± 0.000 | 0.434 ± 0.004 | 0.420 ± 0.019 |

## Table 8: MixStyle baseline, EfficientNetV2-S (mean ± std over seeds); paired Δ PD-crop F1

| Variant | n | PV acc | PD-crop acc | PD-crop F1 [hw] | PD-image acc | PD-image F1 | leaf-masked acc | PD EBPG | Δ vs ref (paired, range) |
|---|---|---|---|---|---|---|---|---|---|
| Strong (reference) | 3 | 0.997 ± 0.000 | 0.374 ± 0.021 | 0.339 ± 0.020 [0.044] | 0.326 ± 0.017 | 0.297 ± 0.016 | 0.652 ± 0.018 | 0.780 ± 0.015 |  |
| Strong + MixStyle | 3 | 0.997 ± 0.000 | 0.364 ± 0.007 | 0.329 ± 0.006 [0.042] | 0.302 ± 0.024 | 0.273 ± 0.038 | 0.628 ± 0.029 | 0.781 ± 0.020 | vs Strong: -0.010 (-0.039…+0.004) |
| Swap + cons. (reference) | 3 | 0.997 ± 0.000 | 0.391 ± 0.010 | 0.330 ± 0.007 [0.042] | 0.326 ± 0.004 | 0.292 ± 0.004 | 0.660 ± 0.030 | 0.800 ± 0.014 |  |
| Swap + cons. + MixStyle | 3 | 0.996 ± 0.001 | 0.395 ± 0.017 | 0.365 ± 0.020 [0.043] | 0.342 ± 0.012 | 0.315 ± 0.016 | 0.621 ± 0.025 | 0.803 ± 0.012 | vs Swap + cons.: +0.034 (+0.007…+0.050) |
| Swap + cons. + MixStyle  | 3 | 0.996 ± 0.001 | 0.395 ± 0.017 | 0.365 ± 0.020 [0.043] | 0.342 ± 0.012 | 0.315 ± 0.016 | 0.621 ± 0.025 | 0.803 ± 0.012 | vs Strong + MixStyle: +0.036 (+0.020…+0.053) |
MixStyle runs: train minutes 12.5, peak VRAM 2.7 GB

Mask report: {  "iou_by_tol": {   "0.08": 0.7377939216114703,   "0.12": 0.6757381702611425,   "0.16": 0.5697126018314638  },  "official_area": 0.46005274963378906,  "heuristic_area": 0.4075086822509766 }

PlantVillage: 38542 images, leaf map 28247 (73.3%); image-level split 10295 (26.7%); train 30810, val 3871, test 3861
