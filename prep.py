"""Build the leakage-aware PlantVillage -> PlantDoc protocol.

Outputs in --cache:
  class_map.json        28 PlantVillage folders <-> PlantDoc class names
  pv_index.json         images, labels, leaf groups and the three split variants
  masks/official/...    binary leaf masks from the official segmented release (PNG)
  masks/heuristic/...   border-colour heuristic masks (ablation) + IoU report
  pd_crop/ + pd_crop.json   PlantDoc test leaf crops (5% margin, boxes >= 16 px)
  pd_image.json         PlantDoc test images with a single mapped class (+ boxes)
  pd_train.json         PlantDoc classification-train images per class (few-shot pool)
"""
import argparse, csv, json, os, random, urllib.parse
from collections import defaultdict
import numpy as np
from PIL import Image
from scipy import ndimage

CLASS_MAP = {  # PlantVillage folder -> PlantDoc class
    "Apple___Apple_scab": "Apple Scab Leaf", "Apple___healthy": "Apple leaf", "Apple___Cedar_apple_rust": "Apple rust leaf",
    "Pepper,_bell___healthy": "Bell_pepper leaf", "Pepper,_bell___Bacterial_spot": "Bell_pepper leaf spot",
    "Blueberry___healthy": "Blueberry leaf", "Cherry_(including_sour)___healthy": "Cherry leaf",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": "Corn Gray leaf spot",
    "Corn_(maize)___Northern_Leaf_Blight": "Corn leaf blight", "Corn_(maize)___Common_rust_": "Corn rust leaf",
    "Peach___healthy": "Peach leaf", "Potato___Early_blight": "Potato leaf early blight",
    "Potato___Late_blight": "Potato leaf late blight", "Raspberry___healthy": "Raspberry leaf",
    "Soybean___healthy": "Soyabean leaf", "Squash___Powdery_mildew": "Squash Powdery mildew leaf",
    "Strawberry___healthy": "Strawberry leaf", "Tomato___Early_blight": "Tomato Early blight leaf",
    "Tomato___Septoria_leaf_spot": "Tomato Septoria leaf spot", "Tomato___healthy": "Tomato leaf",
    "Tomato___Bacterial_spot": "Tomato leaf bacterial spot", "Tomato___Late_blight": "Tomato leaf late blight",
    "Tomato___Tomato_mosaic_virus": "Tomato leaf mosaic virus",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": "Tomato leaf yellow virus", "Tomato___Leaf_Mold": "Tomato mold leaf",
    "Tomato___Spider_mites Two-spotted_spider_mite": "Tomato two spotted spider mites leaf",
    "Grape___healthy": "grape leaf", "Grape___Black_rot": "grape leaf black rot",
}
PV_CLASSES = sorted(CLASS_MAP)
PD2IDX = {CLASS_MAP[c]: i for i, c in enumerate(PV_CLASSES)}


def official_mask(seg_path):
    a = np.asarray(Image.open(seg_path).convert("RGB")).astype(np.int16)
    m = a.max(2) > 20                       # segmented release: background set to (near) black
    m = ndimage.binary_opening(m, iterations=1)
    lab, n = ndimage.label(m)
    if n > 1:
        sizes = ndimage.sum(m, lab, range(1, n + 1)); m = lab == (1 + int(np.argmax(sizes)))
    return ndimage.binary_fill_holes(m)


def heuristic_mask(img_path, tol=0.12):
    a = np.asarray(Image.open(img_path).convert("RGB")).astype(np.float32) / 255
    border = np.concatenate([a[:4].reshape(-1, 3), a[-4:].reshape(-1, 3), a[:, :4].reshape(-1, 3), a[:, -4:].reshape(-1, 3)])
    bg = np.median(border, 0)
    m = np.linalg.norm(a - bg, axis=2) > tol * np.sqrt(3)
    m = ndimage.binary_opening(m, iterations=2)
    lab, n = ndimage.label(m)
    if n > 1:
        sizes = ndimage.sum(m, lab, range(1, n + 1)); m = lab == (1 + int(np.argmax(sizes)))
    return ndimage.binary_fill_holes(m)


def split_groups(items, rng, frac=(0.8, 0.1, 0.1)):
    """Split a class's images by group (leaf). Returns dict idx -> split."""
    groups = defaultdict(list)
    for i, g in items:
        groups[g].append(i)
    keys = sorted(groups); rng.shuffle(keys)
    n = len(keys); a = int(round(frac[0] * n)); b = a + int(round(frac[1] * n))
    out = {}
    for j, k in enumerate(keys):
        s = "train" if j < a else ("val" if j < b else "test")
        for i in groups[k]:
            out[i] = s
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    pv = os.path.join(a.data_root, "plantvillage")
    os.makedirs(a.cache, exist_ok=True)
    json.dump(dict(pv_classes=PV_CLASSES, map=CLASS_MAP), open(os.path.join(a.cache, "class_map.json"), "w"), indent=1)
    lm = {k.lower(): v[0].split(":::")[1] for k, v in json.load(open(os.path.join(pv, "leaf-map.json"))).items()}

    # ---------------- PlantVillage index + splits
    items = []
    for ci, c in enumerate(PV_CLASSES):
        d = os.path.join(pv, "raw", "color", c)
        for fn in sorted(os.listdir(d)):
            stem = os.path.splitext(fn)[0]
            cid = stem.split("___", 1)[1] if "___" in stem else stem
            leaf = lm.get(cid.lower())
            seg = os.path.join(pv, "raw", "segmented", c, stem + "_final_masked.jpg")
            items.append(dict(img=os.path.join(d, fn), seg=seg, y=ci, cls=c, leaf=f"{c}|{leaf}" if leaf else None))
    rng = random.Random(0)
    by_cls = defaultdict(list)
    for i, it in enumerate(items):
        by_cls[it["y"]].append(i)
    for ci, idx in by_cls.items():
        lg = split_groups([(i, items[i]["leaf"] or f"single{i}") for i in idx], rng)
        rd = split_groups([(i, f"img{i}") for i in idx], rng)
        covered = [i for i in idx if items[i]["leaf"]]
        l22 = split_groups([(i, items[i]["leaf"]) for i in covered], rng) if covered else {}  # drop unmatched images
        for i in idx:
            items[i]["split_leaf"] = lg[i]; items[i]["split_random"] = rd[i]; items[i]["split_leaf22"] = l22.get(i)
    n_cov = sum(it["leaf"] is not None for it in items)
    print(f"PlantVillage: {len(items)} images in 28 classes, leaf map covers {n_cov} ({n_cov/len(items):.1%})")
    for s in ("train", "val", "test"):
        print(f"  leaf split {s}: {sum(it['split_leaf']==s for it in items)}")

    # ---------------- masks
    from concurrent.futures import ProcessPoolExecutor
    om_dir = os.path.join(a.cache, "masks", "official"); hm_dir = os.path.join(a.cache, "masks", "heuristic")
    jobs = []
    for i, it in enumerate(items):
        it["mask"] = os.path.join(om_dir, f"{i}.png"); it["hmask"] = os.path.join(hm_dir, f"{i}.png")
        jobs.append((it["seg"], it["img"], it["mask"], it["hmask"]))
    os.makedirs(om_dir, exist_ok=True); os.makedirs(hm_dir, exist_ok=True)
    with ProcessPoolExecutor(a.workers) as ex:
        list(ex.map(_mask_job, jobs, chunksize=64))
    # IoU of heuristic vs official on 2000 random images, several tolerances
    sub = random.Random(1).sample(range(len(items)), min(2000, len(items)))
    rep = {}
    for tol in (0.08, 0.12, 0.16):
        ious = []
        for i in sub:
            o = np.asarray(Image.open(items[i]["mask"])) > 0; h = heuristic_mask(items[i]["img"], tol)
            ious.append((o & h).sum() / max(1, (o | h).sum()))
        rep[str(tol)] = float(np.mean(ious))
    area = float(np.mean([(np.asarray(Image.open(items[i]["mask"])) > 0).mean() for i in sub]))
    harea = float(np.mean([(np.asarray(Image.open(items[i]["hmask"])) > 0).mean() for i in sub]))
    json.dump(dict(iou_by_tol=rep, official_area=area, heuristic_area=harea), open(os.path.join(a.cache, "mask_report.json"), "w"), indent=1)
    print("heuristic mask IoU:", rep, "area official/heuristic", area, harea)
    json.dump(items, open(os.path.join(a.cache, "pv_index.json"), "w"))

    # ---------------- PlantDoc test crops and whole images
    det = os.path.join(a.data_root, "plantdoc_det")
    rows = [r for r in csv.DictReader(open(os.path.join(det, "test_labels.csv"))) if r.get("class") in PD2IDX]
    files = {f: f for f in os.listdir(os.path.join(det, "TEST"))}
    files.update({urllib.parse.unquote(f): f for f in os.listdir(os.path.join(det, "TEST"))})
    crops, per_img = [], defaultdict(list)
    cdir = os.path.join(a.cache, "pd_crop"); os.makedirs(cdir, exist_ok=True)
    for j, r in enumerate(rows):
        fn = files.get(r["filename"]) or files.get(urllib.parse.unquote(r["filename"]))
        if fn is None:
            continue
        path = os.path.join(det, "TEST", fn)
        try:
            im = Image.open(path).convert("RGB")
        except Exception:
            continue
        W, H = im.size; sx, sy = W / float(r["width"]), H / float(r["height"])
        x0, y0, x1, y1 = [float(r[k]) for k in ("xmin", "ymin", "xmax", "ymax")]
        x0, x1, y0, y1 = x0 * sx, x1 * sx, y0 * sy, y1 * sy
        per_img[path].append(dict(y=PD2IDX[r["class"]], box=[x0, y0, x1, y1]))
        if min(x1 - x0, y1 - y0) < 16:
            continue
        mx, my = 0.05 * (x1 - x0), 0.05 * (y1 - y0)
        c = im.crop((max(0, x0 - mx), max(0, y0 - my), min(W, x1 + mx), min(H, y1 + my)))
        out = os.path.join(cdir, f"{j}.png"); c.save(out)
        crops.append(dict(img=out, y=PD2IDX[r["class"]]))
    json.dump(crops, open(os.path.join(a.cache, "pd_crop.json"), "w"))
    pdimg = [dict(img=p, y=b[0]["y"], boxes=[x["box"] for x in b]) for p, b in sorted(per_img.items())
             if len({x["y"] for x in b}) == 1]
    json.dump(pdimg, open(os.path.join(a.cache, "pd_image.json"), "w"))
    print(f"PlantDoc: {len(crops)} crops in {len({c['y'] for c in crops})} classes, {len(pdimg)} single-class images")

    # ---------------- PlantDoc classification train (few-shot pool)
    cls = os.path.join(a.data_root, "plantdoc_cls", "train")
    pool = []
    for c, i in PD2IDX.items():
        d = os.path.join(cls, c)
        if os.path.isdir(d):
            pool += [dict(img=os.path.join(d, f), y=i) for f in sorted(os.listdir(d))]
    json.dump(pool, open(os.path.join(a.cache, "pd_train.json"), "w"))
    print(f"PlantDoc train pool: {len(pool)} images")


def _mask_job(job):
    seg, img, mo, mh = job
    if not os.path.exists(mo):
        m = official_mask(seg) if os.path.exists(seg) else heuristic_mask(img)
        Image.fromarray((m * 255).astype(np.uint8)).save(mo)
    if not os.path.exists(mh):
        Image.fromarray((heuristic_mask(img) * 255).astype(np.uint8)).save(mh)


if __name__ == "__main__":
    main()
