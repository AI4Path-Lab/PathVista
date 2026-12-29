# PathVista inference

Two steps: `create_dict.py` turns CellViT and TRIDENT outputs into one input file per slide, and `inference.py` scores the slides.

## Setup
Python 3.10, the OpenSlide library, and a CUDA GPU (inference also runs on CPU, slowly).

    pip install -r requirements.txt

Put the two checkpoints in `weights/`: `cellswav.pth` (cell encoder) and `pathvista.pth` (slide model). `pathvista.pth` is included through Git LFS: run `git lfs install` before cloning, or `git lfs pull` afterwards. `cellswav.pth` will be added.

## Input
| What | Made with | Expected |
|---|---|---|
| Slides | | H&E, scanned at 40x, readable by OpenSlide |
| Cells | CellViT or CellViT++ | `<slide>_cell_detection.json(.snappy)`, `<slide>_cells.json(.snappy)` or `<slide>_cells.geojson` |
| Patch features | TRIDENT, encoder `uni_v2`, 20x, 256 px, no overlap | `<slide>.h5` with `coords` and `features` (1536 values) |

`<slide>` is the slide file name without its extension. CellViT names cut at the first dot are also found.

## Run

    python create_dict.py --slides slides/ --cells cellvit/ \
        --patch-features trident/20x_256px_0px_overlap/features_uni_v2/ \
        --weights weights/cellswav.pth --out dicts/

    python inference.py --dicts dicts/ --weights weights/pathvista.pth --out predictions.csv

`predictions.csv` has the columns `slide, patches, probability, prediction`. The probability is for colorectal cancer death within 5 years; the prediction is 1 above 0.5.

Options of `inference.py`: `--patients patients.csv` (columns `slide, patient`) averages slides per patient, and `--attention folder/` saves patch and cell attention.

## Notes
- Finished slides are skipped, so an interrupted `create_dict.py` run can be repeated.
- The `.npy` files are Python pickles. Only open files you trust.
- `models/resnet50.py` is adapted from SwAV (https://github.com/facebookresearch/swav) and stays under the SwAV license.
- For research use only, not for clinical decisions.
