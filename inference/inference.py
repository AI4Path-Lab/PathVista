"""Step 2. Score slides with PathVista, using the files written by create_dict.py.

python inference.py --dicts dicts/ --weights weights/pathvista.pth --out predictions.csv

predictions.csv has one row per slide: slide, patches, probability (5-year colorectal cancer death), prediction (probability > threshold).
With --patients patients.csv (columns slide, patient) slide probabilities are averaged per patient into <out>_patients.csv.
With --attention folder/ the patch and cell attention of every slide are saved as <slide>.npz.
"""
import argparse
import random
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from models.pathvista import PathVista


def load_model(path, device):
    checkpoint = torch.load(path, map_location="cpu")
    state = checkpoint.get("state_dict", checkpoint)
    model = PathVista()
    model.load_state_dict({k[7:] if k.startswith("module.") else k: v for k, v in state.items()}, strict=True)
    return model.eval().to(device)


def load_slide(path, max_patches):
    """Patches that contain cells, most cells first. The files are Python pickles: only open files you trust."""
    data = [(xy, d) for xy, d in np.load(path, allow_pickle=True).item().items() if len(d["cell_embeddings"])]
    if not data:
        raise ValueError("no patch contains a cell")
    if len(data) > max_patches:
        data = random.Random(7).sample(data, max_patches)
    data.sort(key=lambda item: -len(item[1]["cell_embeddings"]))
    tensor = lambda v: torch.from_numpy(np.asarray(v, dtype=np.float32))
    return [xy for xy, _ in data], [tuple(map(tensor, (xy, d["patch_embeddings"], d["cell_embeddings"], d["cell_centroids"]))) for xy, d in data]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dicts", type=Path, required=True, help="folder with .npy files from create_dict.py, or one file")
    p.add_argument("--weights", type=Path, required=True, help="PathVista checkpoint")
    p.add_argument("--out", type=Path, default=Path("predictions.csv"))
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--patients", type=Path, help="csv with columns slide, patient")
    p.add_argument("--attention", type=Path, help="folder for the attention files")
    p.add_argument("--max-patches", type=int, default=70000, help="larger slides are sampled down to this many patches")
    args = p.parse_args()
    files = [args.dicts] if args.dicts.is_file() else sorted(args.dicts.glob("*.npy"))
    if not files:
        sys.exit(f"no .npy files in {args.dicts}")
    patients = pd.read_csv(args.patients, dtype=str).set_index("slide").patient if args.patients else None
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, rows, failed = load_model(args.weights, device), [], []
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for file in files:
        try:
            corners, patches = load_slide(file, args.max_patches)
            with torch.inference_mode():
                logit, patch_attention, cell_attention = model(patches)
            probability = torch.sigmoid(logit).item()
            if not np.isfinite(probability):
                raise ValueError("the probability is not a number")
            if args.attention:
                args.attention.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(args.attention / f"{file.stem}.npz", patch_xy=np.array(corners), patch_attention=patch_attention.cpu().numpy(),
                                    cell_xy=torch.cat([q[3] for q in patches]).numpy(), cell_attention=torch.cat(cell_attention).cpu().numpy(),
                                    cells_per_patch=np.array([len(q[3]) for q in patches]))
            rows.append({"slide": file.stem, "patches": len(patches), "probability": probability, "prediction": int(probability > args.threshold)})
            print(f"OK {file.stem}: {probability:.4f} ({len(patches)} patches)", flush=True)
        except Exception:
            failed.append(file.stem)
            print(f"FAILED {file.stem}\n{traceback.format_exc()}", flush=True)
    table = pd.DataFrame(rows, columns=["slide", "patches", "probability", "prediction"])
    table.to_csv(args.out, index=False)
    if patients is not None:
        table["patient"] = table.slide.map(patients)
        if table.patient.isna().any():
            print("WARNING slides without a patient, left out:", table.slide[table.patient.isna()].tolist())
        mean = table.groupby("patient").probability.agg(slides="size", probability="mean").reset_index()
        mean["prediction"] = (mean.probability > args.threshold).astype(int)
        mean.to_csv(args.out.with_name(args.out.stem + "_patients.csv"), index=False)
    print(f"finished: {len(rows)} of {len(files)} slides scored" + (f", failed: {failed}" if failed else ""))
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()
