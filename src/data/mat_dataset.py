import os
import math
import torch
import json
from typing import Optional, List, Dict, Union, Tuple
import numpy as np
import random
from torch.utils.data import Dataset
import torch.nn.functional as F
import logging
from sklearn.decomposition import IncrementalPCA

logger = logging.getLogger(__name__)


class MatDataset(Dataset):
    def __init__(
        self,
        path_data_folder: str,
        path_stats: str,
        tile_size: int,
        nbr_channels: int,
        stride: int,
        split: str,
        nbr_sample_per_classe: int,
        nbr_classes: int,
        pretraining: bool,
        ignore_background: bool = True,
        use_transform: bool = True,
        seed: int = 42,
        with_path: bool = False,
        curriculum: bool = False,
        threshold_percentile: float = 0.0,
        nbr_stages: int = 0,
        stage: int = 0,
        stats_key: str = "mean",
        apply_pca: bool = False,
        pca_channels: int = None,
    ):
        """
        Dataset used for pretraining on independent dataset.

        Args:
            path_data_folder (str): Path containing mat files.
            path_stats (str): Path to statistics files.
            tile_size (int): Tile size returned.
            nbr_channels (int): Number of channels that will be returned. This may differ from the input channels; for example, for Pavia, input channels are 103 but this parameter may be set to 102 since pretraining requires the number of channels not being a prime number.
            stride (int): Stride to use, usually tile_size//2.
            split (str): "train" or "val".
            nbr_sample_per_classe (int): Number of samples per class.
            nbr_classes (int): Number of classes.
            pretraining (bool): Whether to use pretraining mode.
            ignore_background (bool, optional): Whether to ignore background class. Defaults to True.
            use_transform (bool, optional): Whether to use data augmentation transforms. Defaults to True.
            seed (int, optional): Random seed. Defaults to 42.
            with_path (bool, optional): Whether to return the path with each sample. Defaults to False.
            curriculum (bool, optional): Whether to use curriculum learning. Defaults to False.
            threshold_percentile (float, optional): Percentile threshold for curriculum. Defaults to 0.0.
            nbr_stages (int, optional): Number of curriculum stages. Defaults to 0.
            stage (int, optional): Current curriculum stage. Defaults to 0.
            stats_key (str, optional): Key for statistics. Defaults to "mean".
            apply_pca (bool, optional): Whether to apply PCA for dimensionality reduction. Defaults to False.
            pca_channels (int, optional): Number of PCA channels to retain. Defaults to None.
        """
        super().__init__()
        self.tile_size = tile_size
        self.nbr_channels = nbr_channels
        self.ignore_background = ignore_background
        self.stride = stride
        self.split = split
        self.with_path = with_path
        self.path_data_folder = path_data_folder
        self.path_stats = path_stats
        self.seed = seed
        self.pretraining = pretraining
        self.apply_pca = apply_pca
        self.pca_channels = pca_channels
        self.nbr_classes = nbr_classes

        # 1. Validate arguments
        self._validate_args(split, curriculum, threshold_percentile, nbr_stages, stage)

        # 3 set transform
        self._set_transform(split=split, use_transform=use_transform)

        # 2) Load all pieces and build a full list of (piece_idx, x, y)
        all_tiles = self._build_list_index(
            stride=stride, tile_size=tile_size, split=split
        )

        # 3) Select tiles
        self.selected_tiles_index = self._select_tiles(
            split=split,
            all_tiles=all_tiles,
            nbr_classes=nbr_classes,
            samples_per_class=nbr_sample_per_classe,
            pretraining=pretraining,
            curriculum=curriculum,
            stats_key=stats_key,
            threshold=threshold_percentile,
            nbr_stages=nbr_stages,
            stage=stage,
        )

        # 4) Load normalization after slicing train/val
        self.mean, self.std = self._load_mean_std(
            all_tiles, nbr_classes, nbr_sample_per_classe
        )

        # 5) Prepare/load PCA params if requested
        if self.apply_pca:
            self._load_or_fit_pca(
                all_tiles=all_tiles,
                nbr_classes=nbr_classes,
                nbr_sample_per_classe=nbr_sample_per_classe,
            )

    def __len__(self):
        return len(self.selected_tiles_index)

    def __getitem__(self, idx):
        path, label = self.selected_tiles_index[idx]
        piece_idx, x, y = self._parse_tile_path(path)
        patch = self.hsi_pieces[piece_idx][
            :, y : y + self.tile_size, x : x + self.tile_size
        ]

        # augmentations
        for t in self.transforms:
            patch = t(patch)

        # normalize
        patch = (patch - self.mean) / self.std

        if self.apply_pca:
            # PCA sees all spectral bands and outputs pca_channels
            patch = self._apply_pca(patch)

        else:
            # No PCA -> just keep the requested number of raw channels
            patch = patch[: self.nbr_channels, ...]

        if self.with_path:
            return patch, torch.zeros(1, 2), f"{piece_idx}_{x}_{y}"

        if self.pretraining:
            return patch, torch.zeros(1, 2)

        else:
            return patch, label

    def _set_transform(self, split, use_transform):
        if split == "train" and use_transform:
            self.transforms = [
                self.random_horizontal_flip,
                self.random_vertical_flip,
                self.random_90_rotation,
            ]
        else:
            self.transforms = []

    def _parse_tile_path(self, path: str) -> Tuple[int, int, int]:
        """
        Parses a tile path string in the format 'piece_idx_x_y' and returns the indices as integers.

        Args:
            path (str): Tile path string.

        Returns:
            Tuple[int, int, int]: piece_idx, x, y
        """
        return tuple(int(t) for t in path.split("_"))

    def _validate_args(
        self,
        split: str,
        curriculum: bool,
        threshold_percentile: float,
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
            if not (0.0 <= threshold_percentile < 50.0):
                raise ValueError("`threshold_percentile` must be in [0, 50).")
            if split in ["val", "test"]:
                raise ValueError(
                    f"curriculum is performed only on training data (unlabeled or train) not in {split}"
                )
            if nbr_stages <= 0:
                raise ValueError("`nbr_stages` must be > 0 for curriculum.")
            if not (1 <= stage <= nbr_stages):
                raise ValueError(f"`stage` must be in [1, {nbr_stages}], got {stage}")
            if not (0.0 <= threshold_percentile < 50.0):
                raise ValueError("`threshold_percentile` must be in [0, 50).")

    def _load_mean_std(
        self,
        all_tiles: List[Tuple[str, int]],
        nbr_classes: int,
        nbr_sample_per_classe: int,
    ):
        path_stat = os.path.join(
            self.path_data_folder,
            "train",
            f"stats_seed_{self.seed}_nbr_sample_per_class_{nbr_sample_per_classe}.pth",
        )
        if os.path.exists(path_stat):
            logger.info(f"Loading mean and std from {path_stat}")
            stats = torch.load(path_stat)
            mean, std = stats["mean"], stats["std"]
        else:
            mean, std = self._compute_normalization(
                all_tiles=all_tiles,
                nbr_classes=nbr_classes,
                nbr_sample_per_classe=nbr_sample_per_classe,
                path_stat=path_stat,
            )
        return mean.view(-1, 1, 1), std.view(-1, 1, 1)

    def _compute_normalization(
        self,
        all_tiles: List[Tuple[str, int]],
        nbr_classes: int,
        nbr_sample_per_classe: int,
        path_stat: str,
    ):
        logger.info("Computing mean and std over the full training set...")
        C = self.hsi_pieces[0].shape[0]
        device = self.hsi_pieces[0].device
        sum_ = torch.zeros(C, device=device)
        sumsq = torch.zeros(C, device=device)
        count = 0
        full_training_tiles = self._select_tiles(
            split="train",
            all_tiles=all_tiles,
            nbr_classes=nbr_classes,
            samples_per_class=nbr_sample_per_classe,
            pretraining=True,
        )
        for path, _ in full_training_tiles:
            piece_idx, x, y = (int(t) for t in path.split("_"))
            patch = self.hsi_pieces[piece_idx][
                :, y : y + self.tile_size, x : x + self.tile_size
            ]
            C, H, W = patch.shape
            pix = patch.flatten(1)  # [C, H*W]
            sum_ += pix.sum(dim=1)
            sumsq += (pix * pix).sum(dim=1)
            count += H * W

        mean = sum_ / count
        var = sumsq / count - mean.pow(2)
        std = torch.sqrt(var) + 1e-8
        torch.save(
            {"mean": mean, "std": std},
            path_stat,
        )
        return mean.view(-1, 1, 1), std.view(-1, 1, 1)

    def _build_list_index(
        self, stride: int, tile_size: int, split: str
    ) -> List[Tuple[str, int]]:
        """
        Generates tile indices from padded hyperspectral image patches.

        Pads each image so tiles of size `tile_size` can be extracted using
        the given `stride`, ensuring full coverage. Stores the padded patches
        and returns all tile position indices + there corresponding labels.

        Args:
            stride (int): Stride for sliding the tile window across the patch.
            tile_size (int): Size of each square tile to extract.
            split (str): One of 'train', 'val', or 'test'.

        Returns:
            List[Tuple[str, int]]: List of tuples containing tile path strings and their corresponding labels.
        """
        self.hsi_pieces = []
        self.label_pieces = []
        all_tiles = []
        if split in ["train", "val"]:
            pieces_folder = os.path.join(self.path_data_folder, "train", "piece_hsi")
        else:
            pieces_folder = os.path.join(self.path_data_folder, "test", "piece_hsi")

        for piece_idx, fname in enumerate(sorted(os.listdir(pieces_folder))):
            patch_path = os.path.join(pieces_folder, fname)
            label_path = patch_path.replace("piece_hsi", "piece_label")
            patch = self._load_array(patch_path)
            label = self._load_array(label_path)

            patch_size_y, patch_size_x = label.size()
            padded_patch = self._pad(image=patch, tile_size=tile_size, stride=stride)

            self.hsi_pieces.append(padded_patch)
            self.label_pieces.append(label)

            for y in range(0, patch_size_y, stride):
                for x in range(0, patch_size_x, stride):
                    all_tiles.append(
                        (
                            f"{piece_idx}_{x}_{y}",
                            self._build_label(label=label, index_x=x, index_y=y),
                        )
                    )
        return all_tiles

    def _load_or_fit_pca(
        self,
        all_tiles: List[Tuple[str, int]],
        nbr_classes: int,
        nbr_sample_per_classe: int,
    ):
        """
        Fit PCA on the full pretraining 'train' set (train minus val), save params,
        or load them if they already exist.
        Args:
            all_tiles (List[Tuple[str, int]]): List of all tiles with their labels.
            nbr_classes (int): Number of classes.
            nbr_sample_per_classe (int): Number of samples per class.
        Raises:
            RuntimeError: If PCA params are not found when split is not 'train'.
        """
        # Build a deterministic file name
        path_pca = os.path.join(
            self.path_data_folder,
            "train",
            f"pca_tile__outC{self.pca_channels}.pth",
        )

        # If exists -> load and return
        if os.path.exists(path_pca):
            stats = torch.load(path_pca)
            # keep tensors for fast torch matmul
            self.pca_mean = stats["mean"].float()  # [C]
            self.pca_components = stats["components"].float()  # [K, C]
            logger.info(f"Loaded PCA params from {path_pca}")
            return

        # Not found on disk:
        if not self.split == "train":
            raise RuntimeError(
                f"PCA params not found at {path_pca}. "
                f"Run once with split='train' (apply_pca=True) to fit and save them."
            )

        # === FIT PHASE (only once, on pretraining train set) ===
        logger.info("Fitting IncrementalPCA on the full pretraining training set...")
        ipca = IncrementalPCA(n_components=self.pca_channels)

        # Recreate the 'full_pretraining' list (train minus val) like in _compute_normalization
        full_pretraining = self._select_tiles(
            split="train",
            all_tiles=all_tiles,
            nbr_classes=nbr_classes,
            samples_per_class=nbr_sample_per_classe,
            pretraining=False,
            curriculum=False,  # Important: use full pretraining set, not curriculum-filtered
        )

        # Stream tiles
        for path, _ in full_pretraining:
            piece_idx, x, y = (int(t) for t in path.split("_"))
            patch = self.hsi_pieces[piece_idx][
                :, y : y + self.tile_size, x : x + self.tile_size
            ]  # [C,H,W]

            # Normalize exactly like __getitem__
            patch = (patch - self.mean) / self.std  # [C,H,W]

            # Use ALL channels for PCA input (do NOT slice first)
            C, _, _ = patch.shape
            X = patch.permute(1, 2, 0).reshape(-1, C)  # [N, C]

            ipca.partial_fit(X.numpy())  # scikit-learn expects numpy

        # Save PCA params
        mean = torch.from_numpy(ipca.mean_).float()  # [C]
        components = torch.from_numpy(ipca.components_).float()  # [K, C]
        torch.save({"mean": mean, "components": components}, path_pca)
        logger.info(f"Saved PCA params to {path_pca}")

        # Keep in memory for immediate use
        self.pca_mean = mean
        self.pca_components = components

    def _apply_pca(self, patch: torch.Tensor) -> torch.Tensor:
        """
        Transform a normalized patch [C, H, W] using pre-fitted PCA params.
        """
        if not hasattr(self, "pca_mean") or not hasattr(self, "pca_components"):
            raise RuntimeError(
                "PCA parameters not loaded. Call _load_or_fit_pca() first."
            )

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

    def _build_label(
        self, label: torch.Tensor, index_x: int, index_y: int
    ) -> torch.Tensor:
        """
        Extracts a label from the label tensor at a given (x, y) position.

        If `ignore_background` is True, the label is offset by -1.

        Args:
            label (torch.Tensor): A 2D tensor of shape (H, W) containing labels.
            index_x (int): X-coordinate of the label to extract.
            index_y (int): Y-coordinate of the label to extract.

        Returns:
            torch.Tensor: A scalar tensor containing the class index.
        """
        # Bounds checking
        if (
            index_y < 0
            or index_y >= label.shape[0]
            or index_x < 0
            or index_x >= label.shape[1]
        ):
            value = -1  # Default to background or invalid label
        else:
            value = label[index_y, index_x]
            if self.ignore_background:
                value = value - 1
        return torch.tensor(value, dtype=torch.long)

    def _select_tiles(
        self,
        split: str,
        all_tiles: List[Tuple[str, int]],
        nbr_classes: int,
        samples_per_class: int,
        pretraining: bool,
        curriculum: bool = False,
        threshold: Optional[float] = 0.0,
        nbr_stages: Optional[int] = 0,
        stage: Optional[int] = 0,
        stats_key: str = "mean",
    ) -> List[Tuple[str, int]]:
        """
        Select tiles for training/validation.
        For 'val' split, selects a balanced subset of tiles.
        For 'train' split, selects either all tiles (if not pretraining),
        or a balanced subset (if pretraining without curriculum),
        or a curriculum-filtered subset (if pretraining with curriculum).
        Args:
            split (str): One of 'train', 'val', or 'test'.
            all_tiles (List[Tuple[str, int]]): List of all tiles with their labels.
            nbr_classes (int): Number of classes.
            samples_per_class (int): Number of samples per class.
            pretraining (bool): Whether in pretraining mode.
            curriculum (bool, optional): Whether to use curriculum learning. Defaults to False.
            threshold (Optional[float], optional): Percentile threshold for curriculum. Defaults to 0.0.
            nbr_stages (Optional[int], optional): Number of curriculum stages. Defaults to 0.
            stage (Optional[int], optional): Current curriculum stage. Defaults to 0.
            stats_key (str, optional): Key for statistics. Defaults to "mean".
        Returns:
            List[Tuple[str, int]]: List of tuples containing tile path strings and their corresponding
        """
        if split not in ["train", "val"]:
            return all_tiles

        random.seed(self.seed)
        random.shuffle(all_tiles)

        val_dict = {str(i): [] for i in range(nbr_classes)}
        train_dict = {str(i): [] for i in range(nbr_classes)}
        val_indices = set()

        for i, (path, label) in enumerate(all_tiles):
            if label != -1:
                label_str = str(label.item())

                if len(val_dict[label_str]) < samples_per_class // 2:
                    val_dict[label_str].append((path, label))
                    val_indices.add(i)
                    continue

                if len(train_dict[label_str]) < samples_per_class:
                    train_dict[label_str].append((path, label))
        self.val_dict = val_dict

        self.train_dict = train_dict

        if split == "val":
            return [item for sub in val_dict.values() for item in sub]

        if not pretraining:
            return [item for sub in train_dict.values() for item in sub]

        full_pretraining = [
            tile for i, tile in enumerate(all_tiles) if i not in val_indices
        ]
        if not curriculum:
            return full_pretraining

        list_info = self._load_json_features(split=split)
        list_info_filtered = self._filter_list_info(
            list_info=list_info, all_tiles=all_tiles
        )
        list_path_curriculum = self.get_files_by_percentile(
            list_info=list_info_filtered,
            name_stats=stats_key,
            threshold=threshold,
            nbr_stages=nbr_stages,
            stage=stage,
        )
        return [tile for tile in full_pretraining if tile[0] in list_path_curriculum]

    def _load_array(self, path):
        arr = np.load(path)
        return torch.from_numpy(arr).float()

    def _filter_list_info(
        self,
        list_info: List[Dict[str, Union[str, float]]],
        all_tiles: List[Tuple[str, int]],
    ) -> List[Dict[str, Union[str, float]]]:
        """
        Filters the list_info to include only entries whose 'path' exists in all_tiles.

        Args:
            list_info (List[Dict[str, Union[str, float]]]): List of dictionaries with 'path' keys.
            all_tiles (List[Tuple[str, int]]): List of all tiles with their labels.
        Returns:
            List[Dict[str, Union[str, float]]]: Filtered list of dictionaries.
        """
        available_path = [i[0] for i in all_tiles]
        filtered_list_info = [i for i in list_info if i["path"] in available_path]
        return filtered_list_info

    def _pad(self, image, tile_size, stride):
        """
        Pads a torch.Tensor image of shape [H, W, C] and returns a tensor of shape [C, H_padded, W_padded].

        Args:
            image (torch.Tensor): Input image tensor of shape [H, W, C].
            tile_size (int): Size of the tile for padding.
            stride (int): Stride used for tiling.

        Returns:
            torch.Tensor: Padded image tensor of shape [C, H_padded, W_padded].
        """
        H, W, _ = image.shape

        # Compute required padding to fit tiles with given stride
        pad_H = (math.ceil(H / stride) - 1) * stride + tile_size - H
        pad_W = (math.ceil(W / stride) - 1) * stride + tile_size - W

        # Split padding equally (top/bottom, left/right)
        pad_top, pad_bottom = pad_H // 2, pad_H - pad_H // 2
        pad_left, pad_right = pad_W // 2, pad_W - pad_W // 2

        # Permute to [C, H, W] for padding
        img = image.permute(2, 0, 1)

        # Apply reflect padding
        img = F.pad(img, (pad_left, pad_right, pad_top, pad_bottom), mode="reflect")

        return img  # Shape: [C, H_padded, W_padded]

    def random_horizontal_flip(self, patch):
        if random.random() < 0.5:
            return patch.flip(-1)  # Flip last dimension (width)
        return patch

    def random_vertical_flip(self, patch):
        if random.random() < 0.5:
            return patch.flip(-2)  # Flip second last dimension (height)
        return patch

    def random_90_rotation(self, patch):
        k = random.randint(0, 3)
        return torch.rot90(patch, k=k, dims=[1, 2])  # Rotate over H and W

    def _load_json_features(self, split: str) -> List[Dict]:
        """
        Loads and normalizes JSON feature info for curriculum filtering.

        Args:
            split: Data split corresponding to the JSON file.

        Returns:
            A list of dicts with absolute 'path' entries and associated statistics.
        """
        path = os.path.join(
            self.path_stats,
            f"tile_gradient_features_{split}_{self.tile_size}.json",
        )
        if not os.path.exists(path):
            raise ValueError(
                f"JSON with difficulty criterion is not existing. Run precompute_gradients_batched() first located in data.tile_gradients with config_pretraining"
            )
        with open(path, "r") as f:
            self.info = json.load(f)
        return self.info

    def get_files_by_percentile(
        self,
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

        logger.info(
            f"Lower bound (quantile {lower_percentile:.2f}%) = {lower_bound:.2f}"
        )
        logger.info(
            f"Upper bound (quantile {upper_percentile:.2f}%) = {upper_bound:.2f}"
        )
        # Create mask and select paths directly from pairs
        mask = (values >= lower_bound) & (values <= upper_bound)
        selected_indices = torch.nonzero(mask, as_tuple=True)[0]
        logger.info(
            f"Filtered {selected_indices.numel()}/{values.numel()} tiles using '{name_stats}'"
        )
        # Extract and return only the file paths
        return [pairs[i][0] for i in selected_indices.tolist()]
