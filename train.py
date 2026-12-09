"""Train one PlantVillage model and evaluate it on PlantVillage, PlantDoc crops and whole images.

Recipes: weak | strong | cutmix | augmix | swap | swapcons  (swapcons = Eq. 2 with weight --lam)
Ablations: --mask heuristic, --split random|leaf22, --lam.  ViT options: --lr, --warmup, --lpft.
Baseline: --mixstyle adds MixStyle (Zhou et al., ICLR 2021) after the early CNN stages (p=0.5, alpha=0.1).
Writes <out>/<run>.json (and <out>/ckpt/<run>.pt with --save_ckpt).
"""
import argparse, json, math, os, random, time
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.transforms import v2 as T
from common import (DEV, make_model, seed_all, PVTrain, EvalSet, loader, predict, cls_metrics, gradcam_ebpg, load_json)


def run_name(a):
    n = f"{a.backbone}_{a.recipe}_s{a.seed}"
    if a.recipe == "swapcons" and a.lam != 1.0: n += f"_lam{a.lam:g}"
    if a.mask != "official": n += f"_{a.mask}mask"
    if a.split != "leaf": n += f"_split{a.split}"
    if a.lr != 3e-4: n += f"_lr{a.lr:g}"
    if a.warmup > 0: n += f"_wu{a.warmup:g}"
    if a.lpft > 0: n += f"_lpft{a.lpft}"
    if a.mixstyle: n += "_mixstyle"
    return n


class MixStyle:
    """Forward hook: with probability p, mix channel-wise feature mean/std between samples of the batch
    (MixStyle, Zhou et al., ICLR 2021, 'random' mixing). Active only in training mode."""
    def __init__(self, p=0.5, alpha=0.1, eps=1e-6):
        self.p, self.eps = p, eps
        self.beta = torch.distributions.Beta(alpha, alpha)

    def __call__(self, module, inp, out):
        if not module.training or random.random() > self.p:
            return out
        x = out.float(); B = x.size(0)
        mu = x.mean(dim=(2, 3), keepdim=True); sig = (x.var(dim=(2, 3), keepdim=True) + self.eps).sqrt()
        mu, sig = mu.detach(), sig.detach()
        lmda = self.beta.sample((B, 1, 1, 1)).to(x.device)
        perm = torch.randperm(B, device=x.device)
        mu_mix = mu * lmda + mu[perm] * (1 - lmda); sig_mix = sig * lmda + sig[perm] * (1 - lmda)
        return (((x - mu) / sig) * sig_mix + mu_mix).to(out.dtype)


def add_mixstyle(model, backbone):
    """Insert MixStyle after the first three stages, as after res1-res3 of ResNet in the original paper."""
    if hasattr(model, "stages"):            # ConvNeXt
        mods = list(model.stages)[:3]
    elif hasattr(model, "blocks"):          # EfficientNetV2 / MobileNetV3: blocks = list of stages
        mods = list(model.blocks)[1:4]
    else:
        raise ValueError(f"MixStyle is defined for CNN backbones only, not {backbone}")
    hook = MixStyle()
    for m in mods: m.register_forward_hook(hook)
    return len(mods)


def soft_ce(logits, target, smooth=0.1):
    K = logits.shape[1]
    if target.dim() == 1:
        target = F.one_hot(target, K).float()
    target = target * (1 - smooth) + smooth / K
    return -(target * logits.log_softmax(1)).sum(1).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="cache"); ap.add_argument("--out", default="results")
    ap.add_argument("--backbone", default="effv2s"); ap.add_argument("--recipe", default="strong")
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--mask", default="official", choices=["official", "heuristic"])
    ap.add_argument("--split", default="leaf", choices=["leaf", "random", "leaf22"])
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup", type=float, default=0.0, help="epochs of linear warm-up, then cosine (default: one-cycle)")
    ap.add_argument("--lpft", type=int, default=0, help="epochs of linear probing (frozen backbone) before fine-tuning")
    ap.add_argument("--epochs", type=int, default=10); ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--workers", type=int, default=8); ap.add_argument("--save_ckpt", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="debug: limit training images")
    ap.add_argument("--mixstyle", action="store_true", help="MixStyle after the first three CNN stages")
    a = ap.parse_args()
    name = run_name(a); os.makedirs(a.out, exist_ok=True)
    out_json = os.path.join(a.out, name + ".json")
    if os.path.exists(out_json):
        print("exists:", out_json); return
    seed_all(a.seed)
    items = load_json(a.cache, "pv_index.json")
    key = {"leaf": "split_leaf", "random": "split_random", "leaf22": "split_leaf22"}[a.split]
    tr = [it for it in items if it[key] == "train"]; te = [it for it in items if it[key] == "test"]
    if a.limit: tr = tr[:a.limit]; te = te[:max(64, a.limit // 4)]
    classes = sorted({it["y"] for it in tr})
    swap = a.recipe in ("swap", "swapcons")
    mkey = "mask" if a.mask == "official" else "hmask"
    ds = PVTrain(tr, "strong" if a.recipe in ("swap", "swapcons", "cutmix") else a.recipe, mask_key=mkey, swap=swap)
    dl = loader(ds, a.bs, True, a.workers, drop_last=True)
    model = make_model(a.backbone).to(DEV)
    n_params = sum(p.numel() for p in model.parameters())
    if a.mixstyle:
        print(f"[{name}] MixStyle after {add_mixstyle(model, a.backbone)} stages", flush=True)
    cutmix = T.CutMix(num_classes=28) if a.recipe == "cutmix" else None

    def make_opt(params, lr, epochs):
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=a.wd)
        steps = epochs * len(dl)
        if a.warmup > 0:
            w = int(a.warmup * len(dl))
            f = lambda s: (s + 1) / max(1, w) if s < w else 0.5 * (1 + math.cos(math.pi * (s - w) / max(1, steps - w)))
            sch = torch.optim.lr_scheduler.LambdaLR(opt, f)
        else:
            sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
        return opt, sch

    scaler = torch.amp.GradScaler(enabled=DEV == "cuda")
    if DEV == "cuda": torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    phases = []
    if a.lpft > 0:
        head = list(model.get_classifier().parameters())
        phases.append(("lp", head, 1e-3, a.lpft))
    phases.append(("ft", list(model.parameters()), a.lr, a.epochs))
    for phase, params, lr, epochs in phases:
        for p in model.parameters(): p.requires_grad_(phase == "ft")
        for p in params: p.requires_grad_(True)
        opt, sch = make_opt(params, lr, epochs)
        for ep in range(epochs):
            model.train(); tot, nb = 0.0, 0
            for b in dl:
                x, y = b["x"].to(DEV, non_blocking=True), b["y"].to(DEV)
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=DEV == "cuda"):
                    if cutmix is not None:
                        x, yt = cutmix(x, y); loss = soft_ce(model(x), yt)
                    elif swap:
                        xs = b["xs"].to(DEV, non_blocking=True)
                        lo = model(torch.cat([x, xs])); lc, ls = lo[:len(x)], lo[len(x):]
                        loss = soft_ce(lc, y) + soft_ce(ls, y)
                        if a.recipe == "swapcons" and a.lam > 0:     # lambda * KL(sg[p_clean] || p_swap)
                            pc = lc.float().softmax(1).detach()
                            loss = loss + a.lam * (pc * (pc.clamp_min(1e-8).log() - ls.float().log_softmax(1))).sum(1).mean()
                    else:
                        loss = soft_ce(model(x), y)
                opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sch.step()
                tot += float(loss); nb += 1
            print(f"[{name}] {phase} epoch {ep+1}/{epochs} loss {tot/max(1,nb):.4f} ({time.time()-t0:.0f}s)", flush=True)
    train_min = (time.time() - t0) / 60
    vram = torch.cuda.max_memory_allocated() / 2 ** 30 if DEV == "cuda" else None

    # ---------------- evaluation
    cidx = np.array(classes)

    def metrics(dsx):
        p, y = predict(model, dsx, workers=a.workers)
        keep = np.isin(y, cidx); p, y = p[keep], y[keep]
        p2 = np.full_like(p, -1); p2[:, cidx] = p[:, cidx]   # restrict to trained classes (22-class variant)
        return cls_metrics(p2, y)
    pd_crop = [c for c in load_json(a.cache, "pd_crop.json") if c["y"] in classes]
    pd_img = [c for c in load_json(a.cache, "pd_image.json") if c["y"] in classes]
    res = dict(run=name, args=vars(a), n_params=n_params, train_minutes=train_min, peak_train_vram_gb=vram, n_train=len(tr),
               pv=metrics(EvalSet(te)), pd_crop=metrics(EvalSet(pd_crop)), pd_image=metrics(EvalSet(pd_img)))
    # diagnostics on the leaf-grouped PV test set (up to 2000 images) and PD-image boxes
    rng = np.random.default_rng(0)
    sub = [te[i] for i in sorted(rng.choice(len(te), min(2000, len(te)), replace=False))]
    if a.split == "leaf":
        mean_rgb = np.mean([np.asarray(__import__("PIL.Image", fromlist=["Image"]).open(it["img"]).convert("RGB")).reshape(-1, 3).mean(0)
                            for it in tr[:500]], 0).round().astype(int).tolist()
        p, y = predict(model, EvalSet(te, bg_only=True, mean_rgb=mean_rgb), workers=a.workers)
        res["bg_only_acc"] = float((p.argmax(1) == y).mean())
        res["ebpg_pv"], res["ebpg_pv_chance"] = gradcam_ebpg(model, a.backbone, EvalSet(sub, with_mask=True), workers=a.workers)
        res["ebpg_pd"], res["ebpg_pd_chance"] = gradcam_ebpg(model, a.backbone, EvalSet(pd_img, with_boxes=True), workers=a.workers)
    # batch-1 fp16 throughput
    model.eval(); x = torch.randn(1, 3, 224, 224, device=DEV)
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=DEV == "cuda"):
        for _ in range(10): model(x)
        if DEV == "cuda": torch.cuda.synchronize()
        t1 = time.time(); n = 100 if DEV == "cuda" else 5
        for _ in range(n): model(x)
        if DEV == "cuda": torch.cuda.synchronize()
    res["fps_bs1_fp16"] = n / (time.time() - t1)
    if a.save_ckpt:
        os.makedirs(os.path.join(a.out, "ckpt"), exist_ok=True)
        torch.save(model.state_dict(), os.path.join(a.out, "ckpt", name + ".pt"))
    json.dump(res, open(out_json, "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("run", "pv", "pd_crop", "pd_image")}, indent=0))


if __name__ == "__main__":
    main()
