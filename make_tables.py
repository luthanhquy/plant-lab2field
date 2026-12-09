"""Aggregate results/*.json into the paper's tables (Markdown)."""
import argparse, glob, json, os
import numpy as np
from scipy import stats as ss

BB = ["mnv3l", "effv2s", "convnext_t", "dinov2_s"]
BBN = {"mnv3l": "MobileNetV3-L", "effv2s": "EfficientNetV2-S", "convnext_t": "ConvNeXt-T", "dinov2_s": "DINOv2 ViT-S/14"}
RECIPES = ["weak", "strong", "cutmix", "augmix", "swap", "swapcons"]
RN = {"weak": "Weak", "strong": "Strong", "cutmix": "Strong + CutMix", "augmix": "AugMix", "swap": "Strong + swap",
      "swapcons": "Strong + swap + consistency"}


def ms(v, d=3):
    v = np.asarray(v, float)
    return "–" if len(v) == 0 else f"{v.mean():.{d}f} ± {(v.std(ddof=1) if len(v) > 1 else 0):.{d}f}"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="results"); ap.add_argument("--cache", default="cache")
    a = ap.parse_args()
    R = [json.load(open(f)) for f in glob.glob(os.path.join(a.out, "*.json"))]
    runs = {r["run"]: r for r in R}
    L = []; P = L.append

    def get(bb, rec, extra=""):
        return [runs[f"{bb}_{rec}_s{s}{extra}"] for s in range(10) if f"{bb}_{rec}_s{s}{extra}" in runs]

    P("## Table 1: EfficientNetV2-S (mean ± std over seeds; [mean 95% bootstrap half-width])\n")
    P("| Recipe | n | PV acc | PD-crop acc | PD-crop F1 | PD-image acc | PD-image F1 |\n|---|---|---|---|---|---|---|")
    for rec in RECIPES:
        g = get("effv2s", rec)
        if not g: continue
        f = lambda k, m: [x[k][m] for x in g]
        P(f"| {RN[rec]} | {len(g)} | {ms(f('pv','acc'))} | {ms(f('pd_crop','acc'))} | {ms(f('pd_crop','f1'))} [{np.mean(f('pd_crop','f1_halfwidth')):.3f}] | "
          f"{ms(f('pd_image','acc'))} | {ms(f('pd_image','f1'))} [{np.mean(f('pd_image','f1_halfwidth')):.3f}] |")

    P("\n## Table 2: backbones, PD-crop macro-F1 strong vs strong+swap+consistency\n")
    P("| Backbone | Params (M) | FPS bs1 fp16 | VRAM GB (strong/swapcons) | Strong | + swap + cons | Δ (rounded means) |\n|---|---|---|---|---|---|---|")
    diffs = []
    for bb in BB:
        s, c = get(bb, "strong"), get(bb, "swapcons")
        if not s or not c: continue
        ms_, mc = np.mean([x["pd_crop"]["f1"] for x in s]), np.mean([x["pd_crop"]["f1"] for x in c])
        P(f"| {BBN[bb]} | {s[0]['n_params']/1e6:.1f} | {np.mean([x['fps_bs1_fp16'] for x in s]):.0f} | "
          f"{np.mean([x['peak_train_vram_gb'] or 0 for x in s]):.1f}/{np.mean([x['peak_train_vram_gb'] or 0 for x in c]):.1f} | "
          f"{ms([x['pd_crop']['f1'] for x in s])} | {ms([x['pd_crop']['f1'] for x in c])} | {round(mc,3)-round(ms_,3):+.3f} |")
        ss_ = {x["args"]["seed"]: x["pd_crop"]["f1"] for x in s}
        for x in c:
            if x["args"]["seed"] in ss_: diffs.append(x["pd_crop"]["f1"] - ss_[x["args"]["seed"]])
    if len(diffs) >= 6:
        P(f"\nPaired (backbone, seed): {sum(d > 0 for d in diffs)}/{len(diffs)} improve, mean {np.mean(diffs):+.3f}, "
          f"Wilcoxon p = {ss.wilcoxon(diffs).pvalue:.4f}")

    P("\n## Table 3: references (PD-crop / PD-image)\n")
    P("| Model | PV acc | PD-crop acc | PD-crop F1 | PD-image acc | PD-image F1 |\n|---|---|---|---|---|---|")
    for k in ("probe_dinov2_s", "probe_clip_b16"):
        if k in runs:
            r = runs[k]; P(f"| {k} | {r['pv']['acc']:.3f} | {r['pd_crop']['acc']:.3f} | {r['pd_crop']['f1']:.3f} | {r['pd_image']['acc']:.3f} | {r['pd_image']['f1']:.3f} |")
    for bb, rec in [("effv2s", "swap"), ("effv2s", "swapcons"), ("dinov2_s", "strong")]:
        g = get(bb, rec)
        if g:
            f = lambda k, m: ms([x[k][m] for x in g])
            P(f"| {BBN[bb]} {RN[rec]} | {f('pv','acc')} | {f('pd_crop','acc')} | {f('pd_crop','f1')} | {f('pd_image','acc')} | {f('pd_image','f1')} |")
    for k in (5, 10):
        g = [runs[n] for n in runs if n.startswith(f"fewshot_k{k}_")]
        if g:
            P(f"| + fine-tune {k}/class (n={g[0]['n_shots']}), {len(g)} seeds | – | {ms([x['pd_crop']['acc'] for x in g])} | {ms([x['pd_crop']['f1'] for x in g])} | "
              f"{ms([x['pd_image']['acc'] for x in g])} (before {ms([x['before']['pd_image']['acc'] for x in g])}) | {ms([x['pd_image']['f1'] for x in g])} |")

    P("\n## Table 4: diagnostics EfficientNetV2-S (mean over seeds)\n")
    P("| Recipe | BG-only acc | PV EBPG | PD-image EBPG |\n|---|---|---|---|")
    ch = None
    for rec in RECIPES:
        g = [x for x in get("effv2s", rec) if "bg_only_acc" in x]
        if g:
            ch = (g[0]["ebpg_pv_chance"], g[0]["ebpg_pd_chance"])
            P(f"| {RN[rec]} | {ms([x['bg_only_acc'] for x in g])} | {ms([x['ebpg_pv'] for x in g])} | {ms([x['ebpg_pd'] for x in g])} |")
    if ch: P(f"\nChance: BG-only 1/28 = 0.036, PV EBPG {ch[0]:.3f}, PD EBPG {ch[1]:.3f}")
    P("\n## Table 5: diagnostics per backbone, strong → swap+cons\n")
    P("| Backbone | BG-only acc | PD-image EBPG |\n|---|---|---|")
    for bb in BB:
        s, c = get(bb, "strong"), get(bb, "swapcons")
        if s and c:
            m = lambda g, k: np.mean([x[k] for x in g])
            P(f"| {BBN[bb]} | {m(s,'bg_only_acc'):.3f} → {m(c,'bg_only_acc'):.3f} | {m(s,'ebpg_pd'):.3f} → {m(c,'ebpg_pd'):.3f} |")

    P("\n## Table 6: ablations EfficientNetV2-S (3 seeds); paired Δ vs reference\n")
    P("| Variant | n | PV acc | PD-crop F1 | PD-image F1 | Δ PD-crop F1 vs ref (paired) |\n|---|---|---|---|---|---|")
    ref_sc = {x["args"]["seed"]: x for x in get("effv2s", "swapcons")}
    ref_st = {x["args"]["seed"]: x for x in get("effv2s", "strong")}
    for lbl, g, ref in [("Swap + cons., λ=0.5", get("effv2s", "swapcons", "_lam0.5"), ref_sc),
                        ("Swap + cons., λ=1 (reference)", list(ref_sc.values()), None),
                        ("Swap + cons., λ=2", get("effv2s", "swapcons", "_lam2"), ref_sc),
                        ("Swap + cons., heuristic masks", get("effv2s", "swapcons", "_heuristicmask"), ref_sc),
                        ("Strong, leaf-grouped split (reference)", list(ref_st.values()), None),
                        ("Strong, random image-level split", get("effv2s", "strong", "_splitrandom"), ref_st),
                        ("Swap + cons., 22 classes, fully leaf-grouped", get("effv2s", "swapcons", "_splitleaf22"), None)]:
        if not g: continue
        dd = ""
        if ref:
            d = [x["pd_crop"]["f1"] - ref[x["args"]["seed"]]["pd_crop"]["f1"] for x in g if x["args"]["seed"] in ref]
            dd = f"{np.mean(d):+.3f} (range {min(d):+.3f}…{max(d):+.3f})" if d else ""
        P(f"| {lbl} | {len(g)} | {ms([x['pv']['acc'] for x in g], 4)} | {ms([x['pd_crop']['f1'] for x in g])} | {ms([x['pd_image']['f1'] for x in g])} | {dd} |")
    g = get("effv2s", "swapcons", "_splitleaf22")
    if g: P(f"\n22-class variant: {g[0]['pd_crop']['n']} crops")

    P("\n## Table 7: DINOv2 ViT-S/14 fine-tuning settings (strong augmentation)\n")
    P("| Setting | n | PV acc | PD-crop F1 | PD-image F1 |\n|---|---|---|---|---|")
    for lbl, ex in [("lr 3e-4, one-cycle (CNN setting)", ""), ("lr 1e-5, warm-up+cosine", "_lr1e-05_wu1"),
                    ("lr 3e-5, warm-up+cosine", "_lr3e-05_wu1"), ("lr 5e-5, warm-up+cosine", "_lr5e-05_wu1"),
                    ("LP-FT (2 ep. probe, then lr 1e-5)", "_lr1e-05_wu1_lpft2")]:
        g = get("dinov2_s", "strong", ex)
        if g: P(f"| {lbl} | {len(g)} | {ms([x['pv']['acc'] for x in g])} | {ms([x['pd_crop']['f1'] for x in g])} | {ms([x['pd_image']['f1'] for x in g])} |")
    P("\n## Table 8: MixStyle baseline, EfficientNetV2-S (mean ± std over seeds); paired Δ PD-crop F1\n")
    P("| Variant | n | PV acc | PD-crop acc | PD-crop F1 [hw] | PD-image acc | PD-image F1 | leaf-masked acc | PD EBPG | Δ vs ref (paired, range) |\n|---|---|---|---|---|---|---|---|---|---|")
    ms_st = {x["args"]["seed"]: x for x in get("effv2s", "strong", "_mixstyle")}
    for lbl, g, ref, rl in [("Strong (reference)", list(ref_st.values()), None, ""),
                            ("Strong + MixStyle", list(ms_st.values()), ref_st, "vs Strong"),
                            ("Swap + cons. (reference)", list(ref_sc.values()), None, ""),
                            ("Swap + cons. + MixStyle", get("effv2s", "swapcons", "_mixstyle"), ref_sc, "vs Swap + cons."),
                            ("Swap + cons. + MixStyle ", get("effv2s", "swapcons", "_mixstyle"), ms_st, "vs Strong + MixStyle")]:
        if not g: continue
        dd = ""
        if ref:
            d = [x["pd_crop"]["f1"] - ref[x["args"]["seed"]]["pd_crop"]["f1"] for x in g if x["args"]["seed"] in ref]
            dd = f"{rl}: {np.mean(d):+.3f} ({min(d):+.3f}…{max(d):+.3f})" if d else ""
        f = lambda k, m: [x[k][m] for x in g]
        P(f"| {lbl} | {len(g)} | {ms(f('pv','acc'))} | {ms(f('pd_crop','acc'))} | {ms(f('pd_crop','f1'))} [{np.mean(f('pd_crop','f1_halfwidth')):.3f}] | "
          f"{ms(f('pd_image','acc'))} | {ms(f('pd_image','f1'))} | {ms([x.get('bg_only_acc', np.nan) for x in g])} | "
          f"{ms([x.get('ebpg_pd', np.nan) for x in g])} | {dd} |")
    if ms_st:
        P(f"MixStyle runs: train minutes {np.mean([x['train_minutes'] for x in ms_st.values()]):.1f}, "
          f"peak VRAM {np.mean([x['peak_train_vram_gb'] or 0 for x in ms_st.values()]):.1f} GB")
    mr = os.path.join(a.cache, "mask_report.json")
    if os.path.exists(mr): P("\nMask report: " + open(mr).read().replace("\n", " "))
    ix = os.path.join(a.cache, "pv_index.json")
    if os.path.exists(ix):
        it = json.load(open(ix)); n = len(it); cov = sum(x["leaf"] is not None for x in it)
        P(f"\nPlantVillage: {n} images, leaf map {cov} ({cov/n:.1%}); image-level split {n-cov} ({(n-cov)/n:.1%}); "
          + ", ".join(f"{s} {sum(x['split_leaf']==s for x in it)}" for s in ("train", "val", "test")))
    open(os.path.join(a.out, "tables.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
