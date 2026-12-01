# Curriculum Multi-Task Self-Supervision Improves Lightweight Architectures for Onboard Satellite Hyperspectral Image Segmentation - ICRA 2026

![Overview of CMTSSL](assets/main_figure.png)
---
## Abstract

In this repo, we implement a novel curriculum multi-task self-supervised learning (CMTSSL) framework designed for lightweight architectures for HSI analysis. CMTSSL integrates masked image modeling with decoupled spatial and spectral jigsaw puzzle solving, guided by a curriculum learning strategy that progressively increases data difficulty during self-supervision. This enables the encoder to jointly capture fine-grained spectral continuity, spatial structure, and global semantic features. Unlike prior dual-task SSL methods, CMTSSL simultaneously addresses spatial and spectral reasoning within a unified and computationally efficient design, being particularly suitable for training lightweight models for onboard satellite deployment. We validate our approach on four public benchmark datasets, demonstrating consistent gains in downstream segmentation tasks, using architectures that are over 16,000× lighter than some state-of-the-art models. These results highlight the potential of CMTSSL in generalizable representation learning with lightweight architectures for real-world HSI applications.

---
## Citation

If you use this code in your research, please cite the corresponding paper:

Hugo Carlesso, Josiane Mothe, and Radu Tudor Ionescu. "Curriculum multi-task self-supervision improves lightweight architectures for onboard satellite hyperspectral image segmentation." In IEEE International Conference on Robotics and Automation (ICRA), pp. 2180-2187. IEEE, 2026.

```
@inproceedings{carlesso2026curriculum,
  title={Curriculum multi-task self-supervision improves lightweight architectures for onboard satellite hyperspectral image segmentation},
  author={Carlesso, Hugo and Mothe, Josiane and Ionescu, Radu Tudor},
  booktitle={IEEE International Conference on Robotics and Automation (ICRA)},
  pages={2180--2187},
  year={2026},
  organization={IEEE}
}
```

---

## Installation

First, install **PyTorch** with the appropriate CUDA build. For example, for **PyTorch 2.6.0 + CUDA 12.6**:

```bash
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu126
```

Then install this package (use editable mode if you are developing):

```bash
pip install -e .
```

---

## Dataset Preparation

Download your dataset into the `dataset/` directory.  
An example folder structure is provided under:

```
dataset/WHU-Hi-HanChuan
```

Specifically, for the **WHU-Hi-HanChuan dataset** (in `.mat` format):

1. Place the raw dataset inside `dataset/`.
2. Edit `src/configs/config_pretraining.py`:
   - Set the dataset name to `"hanchuan"`.
   - Define the `tile_size`.
3. Run the notebook `src/data/split_mat_dataset.ipynb` to generate the dataset splits.

---

## HYPSO-1 Dataset

We use the **HYPSO-1 Sea-Land-Clouds Dataset**, available at:

👉 [https://ntnu-smallsat-lab.github.io/hypso1_sea_land_clouds_dataset/](https://ntnu-smallsat-lab.github.io/hypso1_sea_land_clouds_dataset/)

### Download and Organization

1. Download all dataset tiles from the official site.
2. Organize them into the following folder structure, following the official **train/val/test** split:

```
dataset/Hypso/
├── train/
│   └── labeled/
│       └── 4-20220827_CaptureDL_00_incheon_2022_08_27T01_50_08/
│           ├── DATA/
│           │   └── 4-20220827_CaptureDL_00_incheon_2022_08_27T01_50_08-radiance.npy
│           └── GROUND-TRUTH LABELS/
│               ├── incheon_2022_08_27T01_50_08_class_NPY_FORMAT.npy   <-- used in experiments
│               ├── 4-incheon_2022_08_27T01_50_08-bin3.png
│               ├── 4-incheon_2022_08_27T01_50_08-unbinned-converted-png.png
│               ├── incheon_2022_08_27T01_50_08_labels_mahalanobis.png
│               └── (other label variants)
         └── ...

├── val/
│   └── ...
│       
└── test/
    └── ...
        
```

### Input and Ground-Truth Files

- **Input hyperspectral image**:  
  The `.npy` file under the `dataset/` folder, e.g.:

  ```
  .../dataset/Hypso/train/labeled/4-20220827_CaptureDL_00_incheon_2022_08_27T01_50_08/DATA/4-20220827_CaptureDL_00_incheon_2022_08_27T01_50_08-radiance.npy
  ```

- **Ground-truth labels**:  
  The class labels in `.npy` format under `GROUND-TRUTH LABELS/`, specifically:

  ```
  .../dataset/Hypso/train/labeled/4-20220827_CaptureDL_00_incheon_2022_08_27T01_50_08/GROUND-TRUTH LABELS/incheon_2022_08_27T01_50_08_class_NPY_FORMAT.npy
  ```

⚠️ **Note:** The `GROUND-TRUTH LABELS/` folder contains multiple formats (e.g., PNG, Mahalanobis maps).  
For our experiments we **only use the `*_class_NPY_FORMAT.npy` file** as the ground-truth segmentation map.

### Preparing Hypso Tiles

For experiments, we process the original HYPSO-1 hyperspectral images into **tiles**.  
This ensures that large images are standardized, padded if necessary, and then cut into smaller patches for training.

We provide a utility class `SaveHypsoDatasetTiles` (see `src/data/hypso_dataset.py`) that:

- Loads each hyperspectral image (`*-radiance.npy`) and its ground-truth label (`*_class_NPY_FORMAT.npy`).
- Removes unused channels (e.g., noisy bands at spectrum edges).
- Applies optional transforms (padding, standardization).
- Splits the image into overlapping tiles of size `tile_size` with a given `stride`.
- Saves all tiles as `.npy` files into:

```
tiles/
├── images/   # standardized hyperspectral tiles
└── labels/   # ground-truth tiles (if split != "full")
```

#### Transforms for Tiling

Two important transforms are used during tiling (see `src/data/transforms.py`):

- **`StandardizeData`** → standardizes hyperspectral data using precomputed dataset mean and standard deviation.  
- **`PaddingData`** → pads hyperspectral images so their dimensions are divisible by the tile size

#### Example usage:

```python
from data.hypso_dataset import SaveHypsoDatasetTiles
from data.transforms import StandardizeData, PaddingData

# Define transforms to apply before tiling
transforms = [
    StandardizeData(split="train", stats_folder="DATA/Hypso/stats"),
    PaddingData(tile_size=16, strategy="original"),
]

# Build and save tiles for the training split
tiler = SaveHypsoDatasetTiles(
    tile_size=16,
    stride=16,
    split="train",
    transforms=transforms,
    save_dir="train/labeled/tiles/"
)

print(f"Total number of tiles saved: {len(tiler)}")
```

⚠️ Notes:
- If `split="full"`, only input tiles are generated (labels are replaced by dummy arrays).
- Saved tiles are **already standardized** (mean/variance normalization).
- Use `PreSavedTilesDataset` to reload saved tiles for training.

### Final Organization of Tiles

Once processed, tiles should be stored under each split as follows:

```
dataset/Hypso/
├── train/
│   ├── labeled/tiles/images/
│   ├── labeled/tiles/labels/
│   └── unlabeled/tiles/images/
├── val/
│   └── tiles/
│       ├── images/
│       └── labels/
└── test/
    └── tiles/
        ├── images/
        └── labels/
```

- For **train**: we keep both labeled and unlabeled tiles separately.  
- For **val** and **test**: each contains tiles/images and tiles/labels. 


## Pretraining

To run pretraining:

1. Edit `src/configs/config_pretraining.py` with the relevant parameters.  
   - Reference dataset-specific settings are provided in `src/data/dict_dataset.py`.  
2. Configure the pretraining strategy:
   - **Jigsaw config**
   - **MIM config**
   - **MTSSL config**
   - **Curriculum config**  
3. Run:

```bash
python src/pretraining.py
```

Pretrained weights will be saved under:

```
models/pretraining/<dataset_name>
```

For example, for the HanChuan dataset:

```
models/pretraining/hanchuan
```

---

## Training and Finetuning

To train from scratch or finetune a pretrained model:

1. Edit `src/configs/config_training.py`.  
   - Reference dataset-specific settings are in `src/data/dict_dataset.py`.  
2. Choose a training strategy:  
   - **From scratch**:  
     ```python
     config.training_strategy = "from_scratch"
     ```
   - **Finetuning**:  
     ```python
     config.training_strategy = "finetuning"
     config.checkpoint_path = "<path_to_pretrained_weights>"
     ```
3. Run:

```bash
python src/training.py
```
