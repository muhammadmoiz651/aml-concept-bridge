"""
extract_features.py - one frozen embedding per cell image (Step 3).

Works for any dataset whose manifest has columns: path (relative to --root), subject, label.
C-NMC: use audit_report/cnmc_manifest.csv. AML-Hehr later: same script, its own manifest.

Backbones:
  resnet50      ImageNet ResNet50 (old paper baseline), 2048-d
  dinobloom_s   DinoBloom-S, 384-d     dinobloom_b  DinoBloom-B, 768-d
  dinobloom_l   DinoBloom-L, 1024-d
  dinov2_b      vanilla DINOv2 ViT-B/14 (natural images only), 768-d. Use it as the clean
                control on AML-Hehr: DinoBloom saw ~80% of AML-Hehr patients during pretraining
DinoBloom weights: download once from https://zenodo.org/records/10908163
(DinoBloom-S.pth / -B.pth / -L.pth) into --weights_dir.
The ViT code comes from torch.hub (facebookresearch/dinov2) and needs internet the first time.

Output: <out>/<backbone>/feats.npy (float32, N x D) + index.csv (same row order) + info.json

  python extract_features.py --manifest audit_report/cnmc_manifest.csv --root "C:/data/C-NMC_Leukemia" ^
         --backbone dinobloom_b --weights_dir weights --out features --smoke
  (drop --smoke for the full run; fp32 on purpose: fp16 autocast failed on this vGPU)
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
DINO = {"dinobloom_s": ("dinov2_vits14", "DinoBloom-S.pth", 384),
        "dinobloom_b": ("dinov2_vitb14", "DinoBloom-B.pth", 768),
        "dinobloom_l": ("dinov2_vitl14", "DinoBloom-L.pth", 1024)}


def load_dinobloom(name, weights_dir):
    hub_name, fname, dim = DINO[name]
    ckpt = torch.load(os.path.join(weights_dir, fname), map_location="cpu", weights_only=False)
    state = ckpt.get("teacher", ckpt)
    state = {k.replace("backbone.", ""): v for k, v in state.items()
             if "dino_head" not in k and "ibot_head" not in k}
    model = torch.hub.load("facebookresearch/dinov2", hub_name)
    # DinoBloom was trained at 224 px -> 16x16 patches + CLS = 257 positions
    model.pos_embed = nn.Parameter(torch.zeros(1, 257, dim))
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise SystemExit(f"Weight mismatch. missing={missing[:5]} unexpected={unexpected[:5]}")
    return model, dim  # forward() returns the CLS embedding


def load_backbone(name, weights_dir):
    if name == "resnet50":
        m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        m.fc = nn.Identity()
        return m, 2048
    if name in DINO:
        return load_dinobloom(name, weights_dir)
    if name == "dinov2_b":
        return torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14"), 768
    raise SystemExit(f"unknown backbone {name}")


class Cells(Dataset):
    def __init__(self, root, paths, size):
        self.root, self.paths = root, paths
        self.tf = transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor(),
                                      transforms.Normalize(MEAN, STD)])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(os.path.join(self.root, self.paths[i])) as im:
            return self.tf(im.convert("RGB"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--backbone", required=True, choices=["resnet50", "dinov2_b", *DINO])
    ap.add_argument("--weights_dir", default="weights")
    ap.add_argument("--out", default="features")
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--workers", type=int, default=0, help="keep 0 inside Windows Jupyter")
    ap.add_argument("--smoke", action="store_true", help="only 2 batches, to test the setup")
    a = ap.parse_args()

    man = pd.read_csv(a.manifest)
    man = man[man.label.notna() & man.subject.notna()].reset_index(drop=True)
    if a.smoke:
        man = man.sample(min(len(man), 2 * a.batch), random_state=0).reset_index(drop=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, dim = load_backbone(a.backbone, a.weights_dir)
    model.eval().to(dev)

    dl = DataLoader(Cells(a.root, man.path.tolist(), a.size), batch_size=a.batch,
                    num_workers=a.workers, shuffle=False, pin_memory=(dev == "cuda"))
    feats, t0 = [], time.time()
    with torch.inference_mode():
        for i, x in enumerate(dl):
            feats.append(model(x.to(dev, non_blocking=True)).float().cpu().numpy())
            if i % 20 == 0:
                print(f"  batch {i + 1}/{len(dl)}  {time.time() - t0:.0f}s", flush=True)
    feats = np.concatenate(feats)
    assert feats.shape == (len(man), dim), feats.shape
    assert np.isfinite(feats).all(), "NaN/Inf in features"

    od = os.path.join(a.out, a.backbone + ("_smoke" if a.smoke else ""))
    os.makedirs(od, exist_ok=True)
    np.save(os.path.join(od, "feats.npy"), feats.astype(np.float32))
    man[["path", "subject", "label"]].to_csv(os.path.join(od, "index.csv"), index=False)
    json.dump(dict(backbone=a.backbone, dim=dim, n=len(man), size=a.size, device=dev,
                   torch=torch.__version__, seconds=round(time.time() - t0)),
              open(os.path.join(od, "info.json"), "w"), indent=2)
    print(f"Saved {feats.shape} to {od}  | mean norm {np.linalg.norm(feats, axis=1).mean():.2f}")


if __name__ == "__main__":
    main()
