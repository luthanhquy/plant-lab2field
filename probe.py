"""Frozen-feature linear probes (DINOv2 ViT-S/14, CLIP ViT-B/16) trained on PlantVillage only."""
import argparse, json, os
import numpy as np
import timm, torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from common import DEV, PRETRAINED, EvalSet, loader, cls_metrics, load_json

MODELS = {"dinov2_s": ("vit_small_patch14_dinov2.lvd142m", dict(img_size=224)),
          "clip_b16": ("vit_base_patch16_clip_224.openai", {})}


@torch.no_grad()
def feats(m, items, workers):
    out, ys = [], []
    for b in loader(EvalSet(items), 128, False, workers):
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=DEV == "cuda"):
            out.append(m(b["x"].to(DEV)).float().cpu())
        ys.append(b["y"])
    return torch.cat(out).numpy(), torch.cat(ys).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="cache"); ap.add_argument("--out", default="results")
    ap.add_argument("--model", required=True, choices=list(MODELS)); ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    out_json = os.path.join(a.out, f"probe_{a.model}.json")
    if os.path.exists(out_json):
        print("exists"); return
    tid, kw = MODELS[a.model]
    # NOTE: EvalSet uses ImageNet normalisation; CLIP was trained with slightly different constants (minor effect).
    m = timm.create_model(tid, pretrained=PRETRAINED, num_classes=0, **kw).to(DEV).eval()
    items = load_json(a.cache, "pv_index.json")
    Xtr, ytr = feats(m, [i for i in items if i["split_leaf"] == "train"], a.workers)
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=3000, C=1.0).fit(sc.transform(Xtr), ytr)
    res = dict(run=f"probe_{a.model}")
    for k, its in [("pv", [i for i in items if i["split_leaf"] == "test"]), ("pd_crop", load_json(a.cache, "pd_crop.json")),
                   ("pd_image", load_json(a.cache, "pd_image.json"))]:
        X, y = feats(m, its, a.workers)
        res[k] = cls_metrics(clf.predict_proba(sc.transform(X)) @ np.eye(28)[clf.classes_], y)
    json.dump(res, open(out_json, "w"), indent=1); print(res)


if __name__ == "__main__":
    main()
