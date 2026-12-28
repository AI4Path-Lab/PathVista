"""Step 1. Build one PathVista input file per slide from CellViT cells and TRIDENT patch features.

For every slide this script
  1. reads the cell centroids found by CellViT / CellViT++,
  2. reads the patch coordinates and UNI2-h features written by TRIDENT,
  3. crops 64 x 64 level-0 pixels around each cell and embeds it with CellSwAV (1024 values),
  4. splits each patch into 2 x 2 parts, puts every cell in the part that contains it, and saves <slide>.npy.

The saved dict is {(x, y): {"cell_ids", "cell_centroids", "patch_embeddings", "cell_embeddings"}}. (x, y) is the top-left corner of
the part in level-0 pixels. The four parts of a patch share its UNI2-h embedding. Parts without cells have empty cell lists.

python create_dict.py --slides slides/ --cells cellvit/ --patch-features trident/20x_256px_0px_overlap/features_uni_v2/ \
                      --weights weights/cellswav.pth --out dicts/
"""
import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

import h5py
import numpy as np
import torch
from openslide import OpenSlide
from torch.utils.data import DataLoader, Dataset

from models.resnet50 import resnet50

SLIDE_TYPES = {".svs", ".tif", ".tiff", ".ndpi", ".mrxs", ".scn", ".bif"}
CELL_ENDINGS = ("_cell_detection.json.snappy", "_cells.json.snappy", "_cell_detection.json", "_cells.json", "_cells.geojson",
                "_cell_detection.geojson", ".json.snappy", ".json", ".geojson")
CROP, SPLIT = 64, 2                                    # cell crop in level-0 pixels; parts per patch side
MEAN, STD = (0.485, 0.456, 0.406), (0.228, 0.224, 0.225)          # values used to train and run CellSwAV


def find_cells(folder, slide):
    """CellViT file of a slide. CellViT may cut the slide name at the first dot, so both names are tried."""
    for name in dict.fromkeys((slide, slide.split(".")[0])):
        for ending in CELL_ENDINGS:
            if (folder / (name + ending)).exists():
                return folder / (name + ending)
    raise FileNotFoundError(f"no CellViT file for {slide} in {folder}")


def read_centroids(path):
    """Cell centroids (x, y) in level-0 pixels, as whole numbers, from CellViT json / json.snappy / geojson."""
    raw = path.read_bytes()
    if path.suffix == ".snappy":
        import snappy
        raw = snappy.decompress(raw)
    data = json.loads(raw)
    if isinstance(data, dict) and "cells" in data:
        xy = [cell["centroid"] for cell in data["cells"]]
    else:                                              # geojson: one feature per cell type, or one per cell
        from shapely.geometry import Polygon
        xy = []
        for feature in data["features"] if isinstance(data, dict) else data:
            kind, coords = feature["geometry"]["type"], feature["geometry"]["coordinates"]
            if kind == "Point":
                xy.append(coords)
            elif kind == "MultiPoint":
                xy.extend(coords)
            elif kind in ("Polygon", "MultiPolygon"):
                for polygon in [coords] if kind == "Polygon" else coords:
                    if len(polygon[0]) >= 3:
                        center = Polygon(polygon[0]).centroid
                        xy.append((center.x, center.y))
            else:
                raise ValueError(f"unknown geometry {kind} in {path}")
    return np.array(xy, dtype=np.float64).reshape(-1, 2).astype(np.int64)


def read_patches(path):
    """Patch corners (level-0 pixels), features and patch width (level-0 pixels) from a TRIDENT .h5 file."""
    with h5py.File(path) as f:
        coords = f["coords"][:].astype(np.int64)
        features = f["features"][:].astype(np.float32).reshape(len(coords), -1)
        size = float(f["coords"].attrs["patch_size_level0"])
        overlap = float(f["coords"].attrs.get("overlap", 0))
    if features.shape[1] != 1536:
        raise ValueError(f"expected 1536 UNI2-h values per patch, found {features.shape[1]}")
    if overlap or size != int(size) or int(size) % SPLIT:
        raise ValueError(f"patches must not overlap and must have an even level-0 width (overlap {overlap}, width {size})")
    return coords, features, int(size)


def assign_cells(cells, patches, size):
    """Index of the part (4 * patch + part) that holds each cell, -1 if the cell is outside all patches."""
    if len(np.unique(patches, axis=0)) != len(patches) or ((patches - patches[0]) % size).any():
        raise ValueError("patches do not lie on one regular grid")
    origin = patches[0] % size
    index = {tuple(p): i for i, p in enumerate(patches.tolist())}
    corner = (cells - origin) // size * size + origin
    patch = np.array([index.get(tuple(c), -1) for c in corner.tolist()], dtype=np.int64)
    right, down = ((cells - corner) >= size // SPLIT).T
    return np.where(patch < 0, -1, patch * 4 + right * 2 + down)


class Regions(Dataset):
    """Reads each patch once, with a margin, and cuts out all its cells (same pixels as reading every cell separately)."""

    def __init__(self, slide, patches, groups, cells, size):
        self.slide, self.patches, self.groups, self.cells, self.size, self.handle = str(slide), patches, groups, cells, size, None

    def __len__(self):
        return len(self.groups)

    def __getitem__(self, i):
        if self.handle is None:
            self.handle = OpenSlide(self.slide)
        ids, half = self.groups[i], CROP // 2
        x, y = (int(v) for v in self.patches[i])
        area = np.asarray(self.handle.read_region((x - half, y - half), 0, (self.size + CROP,) * 2).convert("RGB"))
        return torch.from_numpy(np.stack([area[v:v + CROP, u:u + CROP] for u, v in self.cells[ids] - (x, y)])), torch.from_numpy(ids)


def collate(batch):
    return torch.cat([b[0] for b in batch]), torch.cat([b[1] for b in batch])


def load_cellswav(path, device):
    model = resnet50(normalize=True, hidden_mlp=2048, output_dim=128, nmb_prototypes=1000, eval_mode=False, getFeatsLayers=3)
    state = torch.load(path, map_location="cpu")["state_dict"]
    model.load_state_dict({k[7:] if k.startswith("module.") else k: v for k, v in state.items()}, strict=True)
    return model.eval().to(device)


@torch.inference_mode()
def embed_cells(slide, cells, patches, size, part, model, device, args):
    """CellSwAV embedding of every cell that lies in a patch. Returns {cell index: row} as an array, and the embeddings."""
    inside = np.flatnonzero(part >= 0)
    inside = inside[np.argsort(part[inside], kind="stable")]
    row = np.full(len(cells), -1)
    row[inside] = np.arange(len(inside))
    embeddings = np.empty((len(inside), 1024), np.float32)
    owner = part[inside] // 4
    used, start = np.unique(owner, return_index=True)
    data = Regions(slide, patches[used], np.split(inside, start[1:]) if len(used) else [], cells, size)
    loader = DataLoader(data, batch_size=32, num_workers=args.workers, collate_fn=collate, pin_memory=device.type == "cuda")
    mean, std = (torch.tensor(v, device=device).view(1, 3, 1, 1) for v in (MEAN, STD))
    for crops, ids in loader:
        out = [model.forward_backbone((c.to(device).permute(0, 3, 1, 2).float() / 255 - mean) / std)[0].cpu() for c in crops.split(args.batch_size)]
        embeddings[row[ids.numpy()]] = torch.cat(out).numpy()
    return row, embeddings


def build(slide, out, model, device, args):
    began = time.time()
    cells = read_centroids(find_cells(args.cells, slide.stem))
    patches, features, size = read_patches(args.patch_features / f"{slide.stem}.h5")
    power = OpenSlide(str(slide)).properties.get("openslide.objective-power")
    if power is not None and float(power) != 40:
        print(f"WARNING {slide.stem}: scanned at {power}x. CellSwAV was trained on 64 x 64 pixel crops at 40x.", flush=True)
    part = assign_cells(cells, patches, size)
    row, embeddings = embed_cells(slide, cells, patches, size, part, model, device, args)
    order = np.argsort(part, kind="stable")
    bounds = np.searchsorted(part[order], np.arange(4 * len(patches) + 1))
    half, xy, result = size // SPLIT, cells.astype(np.float32), {}
    for p in range(len(patches)):
        for q, shift in enumerate(((0, 0), (0, half), (half, 0), (half, half))):
            ids = order[bounds[4 * p + q]:bounds[4 * p + q + 1]]
            result[tuple((patches[p] + shift).astype(np.float32))] = {
                "cell_ids": list(ids), "cell_centroids": [tuple(c) for c in xy[ids]],
                "patch_embeddings": features[p], "cell_embeddings": embeddings[row[ids]] if len(ids) else []}
    temporary = out.with_suffix(".tmp")
    with open(temporary, "wb") as f:                   # renamed when complete, so an interrupted run leaves no broken .npy
        np.save(f, result)
    os.replace(temporary, out)
    print(f"OK {slide.stem}: {len(patches)} patches, {len(embeddings)} of {len(cells)} cells inside patches, {time.time() - began:.0f} s", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--slides", type=Path, required=True, help="folder with slides, or one slide")
    p.add_argument("--cells", type=Path, required=True, help="folder with the CellViT output files")
    p.add_argument("--patch-features", type=Path, required=True, help="TRIDENT features_uni_v2 folder (<slide>.h5)")
    p.add_argument("--weights", type=Path, required=True, help="CellSwAV checkpoint")
    p.add_argument("--out", type=Path, required=True, help="output folder")
    p.add_argument("--batch-size", type=int, default=2048, help="cells per GPU batch")
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    slides = [args.slides] if args.slides.is_file() else sorted(f for f in args.slides.iterdir() if f.suffix.lower() in SLIDE_TYPES)
    if not slides:
        sys.exit(f"no slides in {args.slides}")
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, failed = load_cellswav(args.weights, device), []
    for slide in slides:
        out = args.out / f"{slide.stem}.npy"
        if out.exists():
            print(f"SKIP {slide.stem}: already done", flush=True)
            continue
        try:
            build(slide, out, model, device, args)
        except Exception:
            failed.append(slide.stem)
            print(f"FAILED {slide.stem}\n{traceback.format_exc()}", flush=True)
    print(f"finished: {len(slides) - len(failed)} of {len(slides)} slides ready" + (f", failed: {failed}" if failed else ""))
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()
