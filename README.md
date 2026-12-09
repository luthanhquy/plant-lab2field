# How Much of the Lab-to-Field Gap in Plant Disease Recognition Is Background?

Code and per-run results for the paper

> Tran Nguyen Tieu Phung, Tran Nguyen Thuy Linh, Lu Thanh Quy.
> *How Much of the Lab-to-Field Gap in Plant Disease Recognition Is Background? A Leakage-Aware PlantVillage-to-PlantDoc Study of Background Replacement, Consistency Training and Foundation-Model Fine-Tuning.* Submitted to TAIMMA 2027.

Models are trained on 28 PlantVillage classes with leaf-grouped splits and evaluated zero-shot on PlantDoc leaf crops (452) and whole images (236). The code covers strong augmentation, CutMix, AugMix, MixStyle, background replacement with and without a consistency term, four backbones, frozen DINOv2/CLIP probes, ViT fine-tuning settings (incl. LP-FT) and few-shot fine-tuning, all with three seeds.

## Setup
```bash
conda env create -f environment.yml       # creates env "taimma_p2"
conda activate taimma_p2
bash download_data.sh /path/to/DATA_ROOT  # PlantVillage + PlantDoc (about 3 GB)
```

## Reproduce
```bash
bash run_all.sh /path/to/DATA_ROOT        # stages 1-3, about 14 h on one RTX 3080
bash run_mixstyle.sh                      # MixStyle runs (stage 4), about 1.4 h
```
Runs are resumable: finished runs (`results/*.json`) are skipped. `make_tables.py` writes all tables to `results/tables.md`.

| Script | Purpose |
|---|---|
| `prep.py` | index PlantVillage/PlantDoc, leaf-grouped split, class map, leaf masks |
| `train.py` | one training run and its evaluation (PlantVillage, PlantDoc crops/images, leaf-masked accuracy, EBPG) |
| `probe.py`, `fewshot.py` | frozen-feature probes; few-shot fine-tuning on PlantDoc |
| `run_queue.py` | the full list of runs, by stage |
| `make_tables.py` | paper tables, paired tests and bootstrap intervals |

`results/` holds the JSON result of every run reported in the paper.

## Splits and class map
`splits/` fixes the data used in the paper (paths are relative to `DATA_ROOT`):

| File | Content |
|---|---|
| `class_map.json` | the 28 PlantVillage classes and their PlantDoc counterparts |
| `pv_split.csv.gz` | every PlantVillage image with its leaf id and its split (leaf-grouped, random, leaf-grouped at 22 classes) |
| `pd_image.json` | the 236 PlantDoc test images with labels and leaf boxes (the 452 leaf crops are cut from these boxes by `prep.py`) |
| `pd_fewshot_pool.json` | the PlantDoc training images from which the few-shot samples are drawn |
| `mask_report.json` | agreement of the heuristic leaf masks with the official segmentation |

## Trained weights
Checkpoints are not stored in the repository. They are attached to the GitHub release of this repository
(`effv2s_swapcons_s{0,1,2}.pt`, EfficientNetV2-S, strong augmentation + background swap + consistency, seeds 0-2).

## License
MIT for the code. The datasets keep their own licenses.
