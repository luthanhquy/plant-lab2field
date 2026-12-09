"""Few-shot fine-tuning on k labelled PlantDoc images per class, starting from a saved
EfficientNetV2-S swap+consistency checkpoint. One run per (k, seed): the seed selects both the
checkpoint (trained with that seed) and the k images per class."""
import argparse, json, os, random, time
import numpy as np
import torch
from common import DEV, make_model, seed_all, PVTrain, EvalSet, loader, predict, cls_metrics, load_json
from train import soft_ce


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="cache"); ap.add_argument("--out", default="results")
    ap.add_argument("--k", type=int, required=True); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--base", default="effv2s_swapcons"); ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    name = f"fewshot_k{a.k}_s{a.seed}"; out_json = os.path.join(a.out, name + ".json")
    if os.path.exists(out_json):
        print("exists:", out_json); return
    seed_all(a.seed)
    pool = load_json(a.cache, "pd_train.json")
    rng = random.Random(a.seed); by = {}
    for it in pool: by.setdefault(it["y"], []).append(it)
    shots = [x for y in sorted(by) for x in rng.sample(by[y], min(a.k, len(by[y])))]
    model = make_model("effv2s", pretrained=False).to(DEV)
    model.load_state_dict(torch.load(os.path.join(a.out, "ckpt", f"{a.base}_s{a.seed}.pt"), map_location=DEV))
    base = dict(pd_crop=cls_metrics(*predict(model, EvalSet(load_json(a.cache, "pd_crop.json")), workers=a.workers)),
                pd_image=cls_metrics(*predict(model, EvalSet(load_json(a.cache, "pd_image.json")), workers=a.workers)))
    ds = PVTrain(shots, "strong")
    dl = loader(ds, a.bs, True, a.workers, drop_last=len(shots) > a.bs)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.05)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * len(dl))
    scaler = torch.amp.GradScaler(enabled=DEV == "cuda")
    for ep in range(a.epochs):
        model.train()
        for b in dl:
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=DEV == "cuda"):
                loss = soft_ce(model(b["x"].to(DEV)), b["y"].to(DEV))
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sch.step()
    res = dict(run=name, k=a.k, seed=a.seed, n_shots=len(shots), before=base,
               pd_crop=cls_metrics(*predict(model, EvalSet(load_json(a.cache, "pd_crop.json")), workers=a.workers)),
               pd_image=cls_metrics(*predict(model, EvalSet(load_json(a.cache, "pd_image.json")), workers=a.workers)))
    json.dump(res, open(out_json, "w"), indent=1); print(name, res["pd_image"])


if __name__ == "__main__":
    main()
