"""Datasets, augmentation recipes, models, evaluation and diagnostics."""
import json, math, os, random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from PIL import Image
from torchvision import tv_tensors
from torchvision.transforms import v2 as T
from sklearn.metrics import f1_score

DEV = "cuda" if torch.cuda.is_available() else "cpu"
PRETRAINED = os.environ.get("TAIMMA_NO_PRETRAINED") is None
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
BACKBONES = {
    "effv2s": "tf_efficientnetv2_s.in1k",
    "convnext_t": "convnext_tiny.fb_in1k",
    "mnv3l": "mobilenetv3_large_100.ra_in1k",
    "dinov2_s": "vit_small_patch14_dinov2.lvd142m",
}
NUM_CLASSES = 28


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def make_model(name, pretrained=PRETRAINED):
    kw = dict(img_size=224) if name.startswith("dinov2") else {}
    return timm.create_model(BACKBONES[name], pretrained=pretrained, num_classes=NUM_CLASSES, **kw)


# ----------------------------------------------------------------------------- transforms
class JointTrivialAugmentWide(T.TrivialAugmentWide):
    """TrivialAugmentWide on (image, mask): geometric ops are applied to both with the same
    magnitude (mask with nearest interpolation), photometric ops to the image only."""
    GEOM = {"ShearX", "ShearY", "TranslateX", "TranslateY", "Rotate"}

    def forward(self, img, mask=None):
        h, w = img.shape[-2:]
        tid, (mfn, signed) = self._get_random_item(self._AUGMENTATION_SPACE)
        mags = mfn(self.num_magnitude_bins, h, w)
        mag = 0.0
        if mags is not None:
            mag = float(mags[int(torch.randint(self.num_magnitude_bins, ()))])
            if signed and torch.rand(()) <= 0.5: mag *= -1
        img = tv_tensors.wrap(self._apply_image_or_video_transform(img, tid, mag, interpolation=self.interpolation, fill=self._fill), like=img)
        if mask is None:
            return img
        if tid in self.GEOM:
            from torchvision.transforms import InterpolationMode
            mask = tv_tensors.wrap(self._apply_image_or_video_transform(mask.as_subclass(torch.Tensor), tid, mag,
                                   interpolation=InterpolationMode.NEAREST, fill=self._fill), like=mask)
        return img, mask


def geometric_strong():
    return [T.RandomResizedCrop(224, scale=(0.35, 1.0), antialias=True), T.RandomHorizontalFlip(), T.RandomVerticalFlip()]


def recipe_transform(recipe):
    """(joint transform for image+mask, image-only transform or None)."""
    if recipe == "weak":
        return T.Compose([T.Resize((224, 224), antialias=True), T.RandomHorizontalFlip()]), None
    if recipe == "augmix":   # AugMix is photometric-only in torchvision -> applied to the image after the geometry
        return T.Compose(geometric_strong()), T.AugMix()
    return T.Compose(geometric_strong() + [JointTrivialAugmentWide()]), None


EVAL_TF = T.Compose([T.Resize(224, antialias=True), T.CenterCrop(224)])
ERASE = T.RandomErasing(p=0.25)


def to_norm(x_uint8):
    return (x_uint8.float() / 255.0 - MEAN) / STD


def synthetic_background(h, w, g):
    """Smooth noise, a colour gradient or a solid colour, in [0,1]."""
    kind = int(torch.randint(3, (1,), generator=g))
    if kind == 0:
        s = int(torch.randint(4, 17, (1,), generator=g))
        n = torch.rand(1, 3, s, s, generator=g)
        return F.interpolate(n, size=(h, w), mode="bicubic", align_corners=False).clamp(0, 1)[0]
    if kind == 1:
        c0, c1 = torch.rand(3, 1, 1, generator=g), torch.rand(3, 1, 1, generator=g)
        ang = float(torch.rand(1, generator=g)) * 2 * math.pi
        yy, xx = torch.meshgrid(torch.linspace(0, 1, h), torch.linspace(0, 1, w), indexing="ij")
        t = (math.cos(ang) * xx + math.sin(ang) * yy); t = (t - t.min()) / (t.max() - t.min() + 1e-6)
        return c0 * (1 - t) + c1 * t
    return torch.rand(3, 1, 1, generator=g).expand(3, h, w).clone()


# ----------------------------------------------------------------------------- datasets
class PVTrain(torch.utils.data.Dataset):
    def __init__(self, items, recipe, mask_key="mask", swap=False):
        (self.tf, self.tf_img), self.items, self.mask_key, self.swap = recipe_transform(recipe), items, mask_key, swap
        self.erase = recipe != "weak"
        self.g = torch.Generator()

    def _aug(self, *x):
        out = self.tf(*x)
        if self.tf_img is not None:
            out = (self.tf_img(out[0]),) + tuple(out[1:]) if isinstance(out, tuple) else self.tf_img(out)
        return out

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]
        img = tv_tensors.Image(T.functional.pil_to_tensor(Image.open(it["img"]).convert("RGB")))
        out = dict(y=it["y"])
        if self.swap:
            m = tv_tensors.Mask(torch.from_numpy(np.asarray(Image.open(it[self.mask_key])) > 0)[None].to(torch.uint8))
            img, m = self._aug(img, m)
            x = to_norm(img)
            self.g.manual_seed(int(torch.randint(2 ** 31, (1,))))
            bg = (synthetic_background(x.shape[1], x.shape[2], self.g) - MEAN) / STD
            mf = m.float()
            out["x"] = ERASE(x); out["xs"] = ERASE(mf * x + (1 - mf) * bg)
        else:
            x = to_norm(self._aug(img))
            out["x"] = ERASE(x) if self.erase else x
        return out


class EvalSet(torch.utils.data.Dataset):
    """Evaluation images; optional mask (PV), boxes (PD-image) or background-only mode."""

    def __init__(self, items, bg_only=False, mean_rgb=None, with_mask=False, with_boxes=False):
        self.items, self.bg_only, self.mean_rgb, self.with_mask, self.with_boxes = items, bg_only, mean_rgb, with_mask, with_boxes

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]
        pil = Image.open(it["img"]).convert("RGB")
        W, H = pil.size
        img = tv_tensors.Image(T.functional.pil_to_tensor(pil))
        out = dict(y=it["y"])
        if self.with_mask or self.bg_only:
            m = tv_tensors.Mask(torch.from_numpy(np.asarray(Image.open(it["mask"])) > 0)[None].to(torch.uint8))
            img, m = EVAL_TF(img, m)
            if self.bg_only:   # leaf pixels -> dataset mean colour (silhouette stays visible)
                fill = torch.tensor(self.mean_rgb).view(3, 1, 1)
                img = torch.where(m.bool(), fill.to(img.dtype), img)
            out["mask"] = m[0].bool()
        else:
            img = EVAL_TF(img)
        if self.with_boxes:   # rasterise boxes through the same resize + centre crop
            s = 224 / min(W, H); ox, oy = (W * s - 224) / 2, (H * s - 224) / 2
            r = torch.zeros(224, 224, dtype=torch.bool)
            for x0, y0, x1, y1 in it["boxes"]:
                a0, a1 = int(max(0, x0 * s - ox)), int(min(224, math.ceil(x1 * s - ox)))
                b0, b1 = int(max(0, y0 * s - oy)), int(min(224, math.ceil(y1 * s - oy)))
                if a1 > a0 and b1 > b0: r[b0:b1, a0:a1] = True
            out["mask"] = r
        out["x"] = to_norm(img)
        return out


def loader(ds, bs, shuffle, workers=8, drop_last=False):
    return torch.utils.data.DataLoader(ds, batch_size=bs, shuffle=shuffle, num_workers=workers, pin_memory=DEV == "cuda",
                                       drop_last=drop_last, persistent_workers=workers > 0)


# ----------------------------------------------------------------------------- evaluation
@torch.no_grad()
def predict(model, ds, bs=64, workers=8):
    model.eval(); ps, ys = [], []
    for b in loader(ds, bs, False, workers):
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=DEV == "cuda"):
            ps.append(model(b["x"].to(DEV)).float().softmax(1).cpu())
        ys.append(b["y"])
    return torch.cat(ps).numpy(), torch.cat(ys).numpy()


def cls_metrics(p, y, n_boot=1000, seed=0):
    pred = p.argmax(1); labels = np.unique(y)
    acc = float((pred == y).mean()); f1 = float(f1_score(y, pred, labels=labels, average="macro", zero_division=0))
    rng = np.random.default_rng(seed); bs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        bs.append(f1_score(y[i], pred[i], labels=np.unique(y[i]), average="macro", zero_division=0))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return dict(acc=acc, f1=f1, f1_lo=float(lo), f1_hi=float(hi), f1_halfwidth=float((hi - lo) / 2), n=int(len(y)))


# ----------------------------------------------------------------------------- Grad-CAM / EBPG
def cam_target_module(model, name):
    if name.startswith("dinov2"):
        return model.blocks[-1], True          # tokens entering the last block
    return model, False                        # last feature map via forward_features


def gradcam_ebpg(model, name, ds, bs=32, workers=8):
    """Energy-based pointing game: share of Grad-CAM energy (ground-truth class) inside the region."""
    model.eval(); vals, chance = [], []
    feats = {}
    is_vit = name.startswith("dinov2")
    if is_vit:
        h = model.blocks[-1].register_forward_pre_hook(lambda m, inp: feats.__setitem__("a", inp[0]))
    for b in loader(ds, bs, False, workers):
        x = b["x"].to(DEV); y = b["y"].to(DEV); region = b["mask"].to(DEV)
        model.zero_grad(set_to_none=True)
        if is_vit:
            logits = model(x); A = feats["a"]
        else:
            A = model.forward_features(x); logits = model.forward_head(A)
        A.retain_grad()
        logits.gather(1, y[:, None]).sum().backward()
        G = A.grad
        if is_vit:
            npre = model.num_prefix_tokens; A_, G_ = A[:, npre:], G[:, npre:]
            g = int(math.isqrt(A_.shape[1]))
            cam = F.relu((G_.mean(1, keepdim=True) * A_).sum(-1)).view(-1, 1, g, g)
        else:
            cam = F.relu((G.mean((2, 3), keepdim=True) * A).sum(1, keepdim=True))
        cam = F.interpolate(cam.float(), size=(224, 224), mode="bilinear", align_corners=False)[:, 0].detach()
        tot = cam.flatten(1).sum(1).clamp_min(1e-12)
        vals += (cam * region).flatten(1).sum(1).div(tot).cpu().tolist()
        chance += region.float().flatten(1).mean(1).cpu().tolist()
    if is_vit:
        h.remove()
    return float(np.mean(vals)), float(np.mean(chance))


def load_json(cache, name):
    return json.load(open(os.path.join(cache, name)))
