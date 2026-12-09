"""Run all p2 experiments in priority order (resumable: finished runs are skipped).

stage 1  main tables: EfficientNetV2-S x 6 recipes, 3 other backbones x {strong, swapcons}, 3 seeds,
         frozen probes, few-shot k=5/10 x 3 seeds                       (~9-10 h on an RTX 3080)
stage 2  ablations x 3 seeds: lambda 0.5/2, heuristic masks, random split, 22-class leaf split (~3.5 h)
stage 3  DINOv2 fine-tuning: lr 1e-5/3e-5/5e-5 with warm-up, and LP-FT, x 3 seeds          (~2.5 h)
stage 4  MixStyle baseline on EfficientNetV2-S: strong + MixStyle, swap+cons + MixStyle, x 3 seeds (~1.3 h)
"""
import argparse, os, subprocess, sys

SEEDS = [0, 1, 2]


def jobs(stage):
    J = []
    if stage == 1:
        for s in SEEDS:
            J.append(["train.py", "--backbone", "effv2s", "--recipe", "swapcons", "--seed", s, "--save_ckpt"])
            for r in ["strong", "weak", "cutmix", "augmix", "swap"]:
                J.append(["train.py", "--backbone", "effv2s", "--recipe", r, "--seed", s])
            for b in ["mnv3l", "convnext_t", "dinov2_s"]:
                for r in ["strong", "swapcons"]:
                    J.append(["train.py", "--backbone", b, "--recipe", r, "--seed", s])
        J += [["probe.py", "--model", "dinov2_s"], ["probe.py", "--model", "clip_b16"]]
        for s in SEEDS:
            for k in (5, 10):
                J.append(["fewshot.py", "--k", k, "--seed", s])
    if stage == 2:
        for s in SEEDS:
            J += [["train.py", "--recipe", "swapcons", "--lam", 0.5, "--seed", s],
                  ["train.py", "--recipe", "swapcons", "--lam", 2.0, "--seed", s],
                  ["train.py", "--recipe", "swapcons", "--mask", "heuristic", "--seed", s],
                  ["train.py", "--recipe", "strong", "--split", "random", "--seed", s],
                  ["train.py", "--recipe", "swapcons", "--split", "leaf22", "--seed", s]]
    if stage == 3:
        for s in SEEDS:
            for lr in (1e-5, 3e-5, 5e-5):
                J.append(["train.py", "--backbone", "dinov2_s", "--recipe", "strong", "--lr", lr, "--warmup", 1, "--seed", s])
            J.append(["train.py", "--backbone", "dinov2_s", "--recipe", "strong", "--lr", 1e-5, "--warmup", 1, "--lpft", 2, "--seed", s])
    if stage == 4:
        for s in SEEDS:   # strong + MixStyle first (the baseline asked for), then the combination
            J.append(["train.py", "--backbone", "effv2s", "--recipe", "strong", "--mixstyle", "--seed", s])
        for s in SEEDS:
            J.append(["train.py", "--backbone", "effv2s", "--recipe", "swapcons", "--mixstyle", "--seed", s])
    return J


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", type=int, nargs="+", default=[1, 2, 3, 4])
    ap.add_argument("--cache", default="cache"); ap.add_argument("--out", default="results")
    ap.add_argument("--workers", default="8")
    a = ap.parse_args()
    for st in a.stages:
        for j in jobs(st):
            cmd = [sys.executable] + [str(x) for x in j] + ["--cache", a.cache, "--out", a.out, "--workers", a.workers]
            print(">>>", " ".join(cmd), flush=True)
            r = subprocess.run(cmd)
            if r.returncode != 0:
                print("!!! failed (continuing):", " ".join(cmd), flush=True)


if __name__ == "__main__":
    main()
