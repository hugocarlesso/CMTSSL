import os
import json
import logging
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from typing import Dict, List, Union, Optional
from utils.path import (
    PATH_TO_HYPSO_DATA_FOLDER,
    PATH_STATS_HYPSO,
    PATH_HYPSO_DATA_UNLABELED,
    PATH_HYPSO_DATA_LABELED,
)
from data.transforms import TileData

logger = logging.getLogger(__name__)


class SaveHypsoDatasetTiles(Dataset):
    def __init__(
        self,
        tile_size: int,
        stride: int,
        out_tile_size: int = None,
        split: str = "full'",
        transforms=None,
        save_dir: str = "tiles",
    ):
        """
        Build dataset with tiles from hyperspectral images.
        Padding original HSI (bigger image are padded) as well as standardization.

        !!! Saved tiles are already standardized !!!
        """
        self.ignore_channels = [0, 1, 2, 3, 106, 107, 108, 109]
        self.tile_size = tile_size
        self.stride = stride
        self.transforms = transforms or []
        self.split = split
        self.split_path = os.path.join(PATH_TO_HYPSO_DATA_FOLDER, self.split)
        self.images_dir = [
            d
            for d in os.listdir(self.split_path)
            if os.path.isdir(os.path.join(self.split_path, d))
            and not d.startswith("tiles")
        ]
        self.num_images = len(self.images_dir)
        self.out_tile_size = out_tile_size or self.tile_size
        self.tiles_per_image = None
        self.total_tiles = 0
        self.save_dir = save_dir
        self.save_images_dir = os.path.join(self.save_dir, "images")
        self.save_labels_dir = os.path.join(self.save_dir, "labels")
        if self.split != "full":
            os.makedirs(self.save_labels_dir, exist_ok=True)
        os.makedirs(self.save_images_dir, exist_ok=True)
        # Calculate total number of tiles and save them
        self.calculate_and_save_tiles()

    def calculate_and_save_tiles(self):
        logger.info("strating downloading tiles")
        for image_name in self.images_dir:
            logger.info(f"Dealing with {image_name}")
            data_subfolder_path = os.path.join(self.split_path, image_name)
            if self.split != "full":
                label_subfolder_path = os.path.join(
                    data_subfolder_path, "GROUND-TRUTH LABELS"
                )
                label_file = [
                    f
                    for f in os.listdir(label_subfolder_path)
                    if f.endswith("class_NPY_FORMAT.npy")
                ]
                data_subfolder_path = os.path.join(data_subfolder_path, "DATA")
            data_file = [
                f
                for f in os.listdir(data_subfolder_path)
                if f.endswith("-radiance.npy")
            ]
            if data_file:
                data_path = os.path.join(data_subfolder_path, data_file[0])
                image = np.load(data_path).astype(np.float32)
                image = np.delete(image, self.ignore_channels, axis=-1)
                image_tensor = torch.tensor(image, dtype=torch.float32)
                if self.split != "full":
                    label_path = os.path.join(label_subfolder_path, label_file[0])
                    label = np.load(label_path)
                    label_tensor = torch.tensor(label, dtype=torch.long)
                else:
                    label_tensor = torch.zeros(
                        (image_tensor.shape[0], image_tensor.shape[1], 1)
                    )
                # Apply transforms -> use Padding and Standardization if needed
                for transform in self.transforms:
                    image_tensor, label_tensor = transform(image_tensor, label_tensor)
                    if torch.isnan(image_tensor).any():
                        raise ValueError(
                            f"Transformed image {image_name} contains NaN values caused by transform {transform}"
                        )
                tile_transform = TileData(tile_size=self.tile_size, stride=self.stride)
                image_tiles, label_tiles = tile_transform(
                    image_tensor, label_tensor, out_tile_size=self.out_tile_size
                )
                image_tiles = image_tiles.reshape(-1, *image_tiles.shape[2:]).permute(
                    0, 3, 1, 2
                )  # Reshape to [NUM_tiles, NUM_CHANNELS, HEIGHT, WIDTH]
                label_tiles = label_tiles.reshape(
                    -1, *label_tiles.shape[2:]
                ).squeeze()  # Reshape to [NUM_tiles, HEIGHT, WIDTH]
                num_tiles = image_tiles.shape[0]

                if self.tiles_per_image is None:
                    self.tiles_per_image = num_tiles
                self.total_tiles += num_tiles

                # Save tiles
                for i in range(num_tiles):
                    tile_path = os.path.join(
                        self.save_images_dir, f"{image_name}_tile_{i}.npy"
                    )
                    np.save(tile_path, image_tiles[i].numpy())
                    if self.split != "full":
                        label_tile_path = os.path.join(
                            self.save_labels_dir, f"{image_name}_label_tile_{i}.npy"
                        )
                        np.save(label_tile_path, label_tiles[i].numpy())

    def __len__(self):
        return self.total_tiles

    def __getitem__(self, index):
        raise NotImplementedError("Use PreSavedTilesDataset to load tiles")


class PreSavedTilesDataset(Dataset):
    def __init__(
        self,
        split: str,
        tile_size: int,
        pixelwise: bool = False,
        curriculum: bool = False,
        threshold_percentile: Optional[float] = 0.0,
        nbr_stages: Optional[int] = 0,
        stage: Optional[int] = 0,
        stats_key: str = "mean",
        with_path: bool = False,
        portion: float = 1.0,
        seed: int = 42,
        apply_pca=False,
        pca_channels=100,
        dim: str = "2D",
    ):
        """
        Dataset with pre-saved tiles from hyperspectral images.
        Args:
            split: One of 'train', 'val', 'test', 'unlabeled'.
            tile_size: Size of the tiles in pixels.
            pixelwise: If True, return only the center pixel label (for pixelwise classification).
            curriculum: If True, apply curriculum learning filtering based on stats_key.
            threshold_percentile: Percentile threshold for curriculum filtering (0-50).
            nbr_stages: Number of stages for curriculum filtering.
            stage: Current stage (1-based) for curriculum filtering.
            stats_key: Key in JSON stats to use for curriculum filtering ('mean', 'max', etc.).
            with_path: If True, __getitem__ returns (image, label, path).
            portion: Portion of training data to use (between 0 and 1).
            seed: Random seed for portion sampling.
            apply_pca: If True, apply PCA transformation to the tiles.
            pca_channels: Number of PCA channels to reduce to if apply_pca is True.
            dim: '1D' or '2D' - whether to return 1D spectral vectors or 2D patches.

        !!! Saved tiles are already standardized
        """
        self.dim = dim
        self.apply_pca = apply_pca
        # 1. Validate arguments
        self._validate_args(split, curriculum, threshold_percentile, nbr_stages, stage)

        # 3. Gather image paths
        self.image_paths = self._gather_paths(split, tile_size)

        # 4. Apply curriculum filtering if requested
        if curriculum:
            info = self._load_json_features(split, tile_size)
            self.image_paths = get_files_by_percentile(
                list_info=info,
                name_stats=stats_key,
                threshold=threshold_percentile,
                nbr_stages=nbr_stages,
                stage=stage,
            )
        if apply_pca:
            self._load_pca(pca_channels=pca_channels)
        # 4bis. Apply portion filtering only for training
        if (split in ["train", "unlabeled"]) and (portion < 1.0):
            rng = np.random.default_rng(seed)
            n_keep = int(len(self.image_paths) * portion)
            indices = rng.choice(len(self.image_paths), size=n_keep, replace=False)
            self.image_paths = [self.image_paths[i] for i in indices]
            logger.info("Keepin only %.2f%% of the training data", portion * 100)

        # 5. Sort and build label paths
        self.image_paths = sorted(self.image_paths)
        self.label_paths = [self._to_label_path(p) for p in self.image_paths]
        self.total_tiles = len(self.image_paths)
        self.pixelwise = pixelwise
        self.tile_size = tile_size
        self.split = split
        self.with_path = with_path

    def _validate_args(
        self,
        split: str,
        curriculum: bool,
        threshold: float,
        nbr_stages: int,
        stage: int,
    ):
        """
        Validates constructor arguments for the dataset.

        Raises:
            ValueError: If split is invalid, curriculum args are out of range, or threshold is out of [0,50).
        """
        if split not in {"train", "val", "test", "unlabeled"}:
            raise ValueError(f"Invalid split: {split}")
        if curriculum:
            if split in ["val", "test"]:
                raise ValueError(
                    f"curriculum is performed only on training data (unlabeled or train) not in {split}"
                )
            if nbr_stages <= 0:
                raise ValueError("`nbr_stages` must be > 0 for curriculum.")
            if not (1 <= stage <= nbr_stages):
                raise ValueError(f"`stage` must be in [1, {nbr_stages}], got {stage}")
        if not (0.0 <= threshold < 50.0):
            raise ValueError("`threshold_percentile` must be in [0, 50).")

    def _gather_paths(self, split: str, tile_size: int) -> List[str]:
        """
        Gathers all .npy image tile paths for the given data split and tile size.

        Args:
            split: Data split ('train', 'val', 'test', 'unlabeled').
            tile_size: Size of the tiles in pixels.

        Returns:
            A list of file paths to image tiles.
        """
        base = os.path.join(PATH_TO_HYPSO_DATA_FOLDER, split)
        if split == "train":
            base = os.path.join(base, "labeled")

        if split == "unlabeled":
            dirs = [
                os.path.join(PATH_HYPSO_DATA_UNLABELED, f"tiles_{tile_size}", "images"),
                os.path.join(PATH_HYPSO_DATA_LABELED, f"tiles_{tile_size}", "images"),
            ]
        else:
            dirs = [os.path.join(base, f"tiles_{tile_size}", "images")]

        paths = []
        for d in dirs:
            for fn in os.listdir(d):
                if fn.endswith(".npy"):
                    paths.append(os.path.join(d, fn))
        return paths

    def _load_json_features(self, split: str, tile_size: int) -> List[Dict]:
        """
        Loads and normalizes JSON feature info for curriculum filtering.

        Args:
            split: Data split corresponding to the JSON file.
            tile_size: Tile size for naming the JSON file.

        Returns:
            A list of dicts with absolute 'path' entries and associated statistics.
        """
        path = os.path.join(
            PATH_STATS_HYPSO,
            f"tile_gradient_features_{split}_{tile_size}.json",
        )
        if not os.path.exists(path):
            raise ValueError(
                f"JSON with difficulty criterion is not existing. Run precompute_gradients_batched() first located in data.tile_gradients with config_pretraining"
            )
        with open(path, "r") as f:
            info = json.load(f)
        # Convert relative paths to absolute
        for e in info:
            e["path"] = os.path.join(PATH_TO_HYPSO_DATA_FOLDER, e["path"])
        return info

    def _load_pca(self, pca_channels):
        """
        Fit PCA on the full pretraining 'train' set (train minus val), save params,
        or load them if they already exist.
        """
        # Build a deterministic file name
        path_pca = os.path.join(
            PATH_STATS_HYPSO,
            f"pca_tile__outC{pca_channels}.pth",
        )

        # If exists -> load and return
        if os.path.exists(path_pca):
            stats = torch.load(path_pca)
            # keep tensors for fast torch matmul
            self.pca_mean = stats["mean"].float()  # [C]
            self.pca_components = stats["components"].float()  # [K, C]
            logger.info(f"Loaded PCA params from {path_pca}")
            return
        raise ValueError(f"Invalid path_pca :{path_pca}")

    def _apply_pca(self, patch: torch.Tensor) -> torch.Tensor:
        """
        Transform a normalized patch [C, H, W] using pre-fitted PCA params.
        """
        if not hasattr(self, "pca_mean") or not hasattr(self, "pca_components"):
            raise RuntimeError("PCA parameters not loaded.")

        C, H, W = patch.shape
        # Flatten to [H*W, C]
        X = patch.permute(1, 2, 0).reshape(-1, C)  # [N, C], N=H*W

        # (X - mean) @ W^T
        # pca_mean: [C], pca_components: [K, C]
        Xc = X - self.pca_mean
        Y = Xc @ self.pca_components.t()  # [N, K]

        # Reshape back to [K, H, W]
        patch_pca = (
            Y.reshape(H, W, self.pca_components.shape[0]).permute(2, 0, 1).contiguous()
        )
        return patch_pca

    def _to_label_path(self, image_path: str) -> str:
        """
        Converts an image tile path to its corresponding label tile path.

        Args:
            image_path: Path to the .npy image tile.

        Returns:
            The path to the corresponding label .npy file.
        """
        return image_path.replace("images", "labels").replace("tile_", "label_tile_")

    def __len__(self) -> int:
        return self.total_tiles

    def __getitem__(self, idx):
        img = np.load(self.image_paths[idx])
        img_t = torch.tensor(img, dtype=torch.float32)
        if self.dim == "1D":
            img_t = img_t[:, c - 1, c]
        if self.apply_pca:
            # PCA sees all spectral bands and outputs pca_channels
            img_t = self._apply_pca(img_t)
        # Determine if label exists
        has_label = (
            self.label_paths
            and os.path.exists(self.label_paths[idx])
            and self.split != "unlabeled"
        )
        if has_label:
            lbl = np.load(self.label_paths[idx])
            lbl_t = torch.tensor(lbl, dtype=torch.long)
            # If pixelwise, return only center pixel
            if self.pixelwise:
                c = self.tile_size // 2
                if lbl_t.ndim == 2:
                    lbl_t = lbl_t[c - 1, c]
                else:
                    lbl_t = lbl_t[c - 1, c, ...]
        else:
            lbl_t = torch.full((self.tile_size, self.tile_size), -1, dtype=torch.long)
        if self.with_path:
            path = self.image_paths[idx]
            return img_t, lbl_t, path
        return img_t, lbl_t


def get_files_by_percentile(
    list_info: List[Dict[str, Union[str, float]]],
    name_stats: str,
    threshold: float,
    nbr_stages: int,
    stage: int,
) -> List[str]:
    """
    Returns the list of file paths whose associated statistic (`name_stats`)
    falls within a dynamically computed percentile range.

    The function divides the interval between `threshold` and `100 - threshold`
    into `nbr_stages` equal parts, then selects the segment corresponding to `stage`:

      - For "mim": from threshold up to threshold + stage * step
      - For "jigsaw": from (100 - threshold) - stage * step up to 100 - threshold

    Args:
        list_info: List of dictionaries, each containing `"path"` (str) and the
                   statistic under `name_stats` (float).
        name_stats: Key in each dict for the numeric value to percentile.
        threshold: Percentile cutoff at both lower and upper ends (0–100).
        nbr_stages: Number of equal segments between the two cutoffs.
        stage: 1-based index of which segment to select.

    Returns:
        A list of file paths (str) whose statistic falls within the selected percentile band.
    """
    logger.info("Using get_files_by_percentile() with pair-based filtering.")

    # Build a list of (path, value) pairs in a single pass
    pairs: List[tuple[str, float]] = [
        (entry["path"], entry[name_stats]) for entry in list_info
    ]
    values = torch.tensor([value for _, value in pairs], dtype=torch.float32)

    # Compute the width of each percentile stage
    percent_per_stage = (100.0 - 2 * threshold) / nbr_stages

    # Determine lower/upper percentile for this stage
    lower_percentile = threshold
    upper_percentile = threshold + stage * percent_per_stage

    # Convert percentiles to quantile bounds in [0,1]
    lower_bound = torch.quantile(values, lower_percentile / 100.0)
    upper_bound = torch.quantile(values, upper_percentile / 100.0)

    logger.info(f"Lower bound (quantile {lower_percentile:.2f}%) = {lower_bound:.2f}")
    logger.info(f"Upper bound (quantile {upper_percentile:.2f}%) = {upper_bound:.2f}")
    # Create mask and select paths directly from pairs
    mask = (values >= lower_bound) & (values <= upper_bound)
    selected_indices = torch.nonzero(mask, as_tuple=True)[0]
    logger.info(
        f"Filtered {selected_indices.numel()}/{values.numel()} tiles using '{name_stats}'"
    )
    # Extract and return only the file paths
    return [pairs[i][0] for i in selected_indices.tolist()]


# ---------------PIXELWISE------------------------#


class Padding2Data:
    def __init__(self, tile_size):
        self.tile_size = tile_size

    def __call__(self, image, mask):
        """
        image: Tensor of shape (H, W, C)
        mask:  Tensor of shape (H, W)   or  (H, W, 1)
        ow much to pad on each side
        """
        # how much to pad on each side
        pad_top = self.tile_size // 2 - 1
        pad_bottom = self.tile_size // 2
        pad_left = self.tile_size // 2
        pad_right = self.tile_size // 2 - 1

        # 1) PAD THE IMAGE
        # permute to (C, H, W)
        img = image.permute(2, 0, 1)
        img = F.pad(img, (pad_left, pad_right, pad_top, pad_bottom), mode="replicate")
        # back to (H, W, C)
        image = img.permute(1, 2, 0)

        # 2) PAD THE MASK
        if mask.ndim == 2:
            m = mask.unsqueeze(0)
            m = F.pad(
                m, (pad_left, pad_right, pad_top, pad_bottom), mode="constant", value=-1
            )
            mask = m.squeeze(0)
        else:
            m = mask.permute(2, 0, 1)
            m = F.pad(
                m, (pad_left, pad_right, pad_top, pad_bottom), mode="constant", value=-1
            )
            mask = m.permute(1, 2, 0)

        return image, mask


class Tile2Data:
    def __init__(self, tile_size):
        self.tile_size = tile_size

    def __call__(self, image, mask):
        _, _, C = image.shape

        image = (
            image.unfold(0, self.tile_size, 1)
            .unfold(1, self.tile_size, 1)
            .permute(0, 1, 3, 4, 2)
            .reshape(-1, self.tile_size, self.tile_size, C)
        )
        mask = (
            mask.unfold(0, self.tile_size, 1)
            .unfold(1, self.tile_size, 1)
            .permute(0, 1, 2, 3)
            .reshape(-1, self.tile_size, self.tile_size)
        )

        # Extract label at (tile_size//2 - 1, tile_size//2)
        center_label = mask[:, self.tile_size // 2 - 1, self.tile_size // 2]

        return image.permute(0, 3, 1, 2), center_label.long()


class HypsoDatasetTilesOnTheFly(Dataset):
    def __init__(
        self,
        split: str,
        tile_size: int,
        pixelwise: bool,
        stride: int = 1,
        is_3D: bool = False,
        apply_pca: bool = False,
        pca_channels: int = 100,
    ):
        """
        Build dataset with tiles from hyperspectral images on the fly.
        Padding original HSI (bigger image are padded) as well as standardization.
        Args:
            split: One of 'train', 'val', or 'test'.
            tile_size: Size of the tiles in pixels.
            pixelwise: If True, return only the center pixel label (for pixelwise classification).
            stride: Stride for sliding window (default 1).
            is_3D: If True, use 3D convolutions (not implemented here).
            apply_pca: If True, apply PCA transformation to the tiles.
            pca_channels: Number of PCA channels to reduce to if apply_pca is True.
        """
        logger.info(f"In HypsoDatasetTilesOnTheFly classes building on the fly dataset")
        self.ignore_channels = [0, 1, 2, 3, 106, 107, 108, 109]
        self.split = split
        self.tile_size = tile_size
        self.pixelwise = pixelwise
        self.is_3D = is_3D
        self._set_stride(stride)
        self.split_path = os.path.join(PATH_TO_HYPSO_DATA_FOLDER, split)
        self.apply_pca = apply_pca
        if self.split == "train":
            self.split_path = os.path.join(self.split_path, "labeled")
        self.images_dir = [
            f for f in os.listdir(self.split_path) if not f.startswith("tile")
        ]
        self.mean = torch.tensor(
            np.load(os.path.join(PATH_STATS_HYPSO, "data_mean_full.npy")),
            dtype=torch.float32,
        ).view(-1, 1, 1)
        self.std = torch.tensor(
            np.load(os.path.join(PATH_STATS_HYPSO, "data_std_full.npy")),
            dtype=torch.float32,
        ).view(-1, 1, 1)

        if apply_pca:
            self._load_pca(pca_channels=pca_channels)

        self.images_rgb_path = []
        self.labels_path = []
        self.num_images = len(self.images_dir)
        self.image_dict = {}
        self.image_padded_dict = {}
        self.mask_padded_dict = {}
        self.image_padded_tiled_dict = {}
        self.mask_padded_tiled_dict = {}
        self.index_map = []

        # Iterate over all images in the dataset
        for image_name in self.images_dir:
            subfolder_path = os.path.join(self.split_path, image_name)
            data_subfolder_path = os.path.join(subfolder_path, "DATA")
            label_subfolder_path = os.path.join(subfolder_path, "GROUND-TRUTH LABELS")
            # Look for the radiance data and label files
            data_file = [
                f
                for f in os.listdir(data_subfolder_path)
                if f.endswith("-radiance.npy")
            ]
            label_file = [
                f
                for f in os.listdir(label_subfolder_path)
                if f.endswith("class_NPY_FORMAT.npy")
            ]
            rgb_label_file = [
                f
                for f in os.listdir(label_subfolder_path)
                if f.endswith("unbinned-converted-png.png")
            ]
            if data_file and label_file:
                data_path = os.path.join(data_subfolder_path, data_file[0])
                label_path = os.path.join(label_subfolder_path, label_file[0])
                rgb_label_path = os.path.join(label_subfolder_path, rgb_label_file[0])
                self.images_rgb_path.append(rgb_label_path)
                self.labels_path.append(label_path)
                # Load the image and mask
                image = np.load(data_path).astype(
                    np.float32
                )  # Convert to float32 for consistency
                image = np.delete(image, self.ignore_channels, axis=-1)
                mask = np.load(label_path)
                self.image_dict[data_file[0]] = image

                # Convert to torch tensors
                image_tensor = torch.tensor(image, dtype=torch.float32)
                mask_tensor = torch.tensor(mask, dtype=torch.long)

                padding = Padding2Data(tile_size=self.tile_size)
                image_tensor, mask_tensor = padding(image_tensor, mask_tensor)
                self.image_padded_dict[data_file[0] + "_padded"] = image_tensor
                self.mask_padded_dict[data_file[0] + "_padded"] = mask_tensor

        for key in self.image_padded_dict:
            I = self.image_padded_dict[key]
            H, W, _ = I.shape
            max_r = H - tile_size + 1
            max_c = W - tile_size + 1
            for r in range(0, max_r, self.stride):
                for c in range(0, max_c, self.stride):
                    self.index_map.append((key, r, c))

        logger.info(f"Total number of tiles for {self.split} is {len(self.index_map)}")

    def __len__(self):
        return len(self.index_map)

    def _set_stride(self, stride):
        if self.split == "test" and self.pixelwise:
            self.stride = 1
        else:
            self.stride = stride

    def _load_pca(self, pca_channels):
        """
        Fit PCA on the full pretraining 'train' set (train minus val), save params,
        or load them if they already exist.
        """
        path_pca = os.path.join(
            PATH_STATS_HYPSO,
            f"pca_tile__outC{pca_channels}.pth",
        )
        if os.path.exists(path_pca):
            stats = torch.load(path_pca)
            # keep tensors for fast torch matmul
            self.pca_mean = stats["mean"].float()  # [C]
            self.pca_components = stats["components"].float()  # [K, C]
            logger.info(f"Loaded PCA params from {path_pca}")
            return
        raise ValueError(f"Invalid path_pca :{path_pca}")

    def _apply_pca(self, patch: torch.Tensor) -> torch.Tensor:
        """
        Transform a normalized patch [C, H, W] using pre-fitted PCA params.
        """
        if not hasattr(self, "pca_mean") or not hasattr(self, "pca_components"):
            raise RuntimeError("PCA parameters not loaded.")

        C, H, W = patch.shape
        # Flatten to [H*W, C]
        X = patch.permute(1, 2, 0).reshape(-1, C)  # [N, C], N=H*W
        Xc = X - self.pca_mean
        Y = Xc @ self.pca_components.t()  # [N, K]
        patch_pca = (
            Y.reshape(H, W, self.pca_components.shape[0]).permute(2, 0, 1).contiguous()
        )
        return patch_pca  # [K, H, W]

    def __getitem__(self, idx):
        key, r, c = self.index_map[idx]
        I = self.image_padded_dict[key]  # (Hpad, Wpad, C)
        M = self.mask_padded_dict[key]  # (Hpad, Wpad) or (...,Cmask)
        tile = I[r : r + self.tile_size, c : c + self.tile_size].permute(
            2, 0, 1
        )  # (C, tile, tile)

        # ------------ Standardization ------------
        tile = (tile - self.mean) / self.std  # (C, tile, tile)
        if self.apply_pca:
            tile = self._apply_pca(tile)
        # ---------------------------------------------------------------
        if self.pixelwise:
            center = (self.tile_size // 2 - 1, self.tile_size // 2)
            if M.ndim == 2:
                lbl = M[r + center[0], c + center[1]]
            else:
                lbl = M[r + center[0], c + center[1], :]
        else:
            if M.ndim == 2:
                lbl = M[r + self.tile_size, c + self.tile_size]
            else:
                lbl = M[r + self.tile_size, c + self.tile_size, :]
        if self.is_3D:
            tile = tile.unsqueeze(0)
        return tile, lbl.long()
