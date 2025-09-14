import numpy as np
import torch
import os
from utils.path import PATH_STATS_HYPSO
from typing import Dict, Tuple
import torch.nn.functional as F


class NormalizeData(object):
    """
    A transform to normalize hyperspectral data (tensor) based on the max and
    min computed during training over all channels. During validation or testing,
    it will load precomputed statistics from a specified folder.
    """

    def __init__(self, split: str):
        self.split = split
        self.stats_folder = PATH_STATS_HYPSO
        self.max_file = os.path.join(self.stats_folder, "data_max.npy")
        self.min_file = os.path.join(self.stats_folder, "data_min.npy")
        self.data_max = np.load(self.max_file)
        self.data_min = np.load(self.min_file)
        # Convert to torch tensors for compatibility with PyTorch operations
        self.data_max = torch.tensor(self.data_max, dtype=torch.float32)
        self.data_min = torch.tensor(self.data_min, dtype=torch.float32)

    def __call__(
        self, data: torch.Tensor, mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Normalizes the data based on precomputed max and min (or computes them if
        'train').

        Args:
            data (torch.Tensor): The input hyperspectral data
                                 (shape: [num_images, LINES, SAMPLES, CHANNELS]).

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: Normalized data tensor and
            unchanged mask tensor.
        """
        # Apply standardization (using broadcasting)
        normalized_data = (data - self.data_min) / (self.data_max - self.data_min)
        return normalized_data, mask


class StandardizeData(object):
    """
    A transform to standardize hyperspectral data (tensor) based on the mean and
    standard deviation computed during training. During validation or testing,
    it will load precomputed statistics from a specified folder.
    """

    def __init__(self, split: str, stats_folder: str = PATH_STATS_HYPSO):
        self.split = split
        self.stats_folder = stats_folder
        if self.split == "full":
            self.mean_file = os.path.join(self.stats_folder, "data_mean_full.npy")
            self.std_file = os.path.join(self.stats_folder, "data_std_full.npy")
        else:
            self.mean_file = os.path.join(self.stats_folder, "data_mean.npy")
            self.std_file = os.path.join(self.stats_folder, "data_std.npy")
        self.data_mean = np.load(self.mean_file)
        self.data_std = np.load(self.std_file)
        # Convert to torch tensors for compatibility with PyTorch operations
        self.data_mean = torch.tensor(self.data_mean, dtype=torch.float32).view(
            1, 1, -1
        )
        self.data_std = torch.tensor(self.data_std, dtype=torch.float32).view(1, 1, -1)

    def __call__(
        self, data: torch.Tensor, mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Standardizes the data based on precomputed mean and std (or computes them if
        'train').

        Args:
            data (torch.Tensor): The input hyperspectral data
                                 (shape: [num_images, LINES, SAMPLES, CHANNELS]).

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: Standardized data tensor and
            unchanged mask tensor.
        """
        if torch.isnan(self.data_mean).any():
            raise ValueError(f"Data mean contains Nan")
        if torch.isnan(self.data_std).any():
            raise ValueError(f"Data std contains Nan")
        # Apply standardization (using broadcasting)
        standardized_data = (data - self.data_mean) / self.data_std
        return standardized_data, mask


class PaddingData:
    """
    A unified transform class to pad hyperspectral data (tensor) to ensure the dimensions
    are compatible with patch size. Supports multiple strategies for padding.
    """

    def __init__(self, tile_size: int, strategy: str = "original"):
        """
        Initializes the class with patch size and strategy.

        Args:
            tile_size (int): The tile size to be used.
            strategy (str): The padding strategy to use. Options: "original", "centered".
        """
        self.tile_size = tile_size
        if strategy not in {"original", "centered"}:
            raise ValueError("Strategy must be 'original' or 'centered'.")
        self.strategy = strategy

    def calculate_pad_size_original(self, dimension_size: int) -> int:
        """
        Original strategy: Calculate padding required to make dimension divisible by
        patch size.

        Args:
            dimension_size (int): The size of the dimension to pad.

        Returns:
            int: The number of pixels to pad.
        """
        tiles_in_dimension = torch.tensor(
            dimension_size / self.tile_size, dtype=torch.float32
        )
        pad_size = int(
            (torch.ceil(tiles_in_dimension) - tiles_in_dimension) * self.tile_size
        )
        return pad_size if pad_size > 0 else 0

    def calculate_pad_size_centered(self, dimension_size: int) -> int:
        """
        New strategy: Calculate the required padding for a given dimension.

        Args:
            dimension_size (int): The size of the dimension to pad.

        Returns:
            int: The total number of pixels to pad.
        """
        lowest_pad = self.tile_size // 2
        remainder = (dimension_size + lowest_pad) % self.tile_size
        pad_size = lowest_pad + (self.tile_size - remainder if remainder != 0 else 0)
        return int(pad_size)

    def calculate_pad_size(self, dimension_size: int) -> int:
        """
        Determines the padding size based on the selected strategy.

        Args:
            dimension_size (int): The size of the dimension to pad.

        Returns:
            int: The calculated padding size.
        """
        if self.strategy == "original":
            return self.calculate_pad_size_original(dimension_size)
        else:
            return self.calculate_pad_size_centered(dimension_size)

    def pad_dimension(
        self, data: torch.Tensor, labels: torch.Tensor, axis: int, pad_size: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Custom padding for a specified axis using edge replication.

        Args:
            data (torch.Tensor): The data tensor to be padded.
            labels (torch.Tensor): The labels tensor to be padded.
            axis (int): The axis to apply padding.
            pad_size (int): The total size of padding to be applied.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: The padded data and labels tensors.
        """
        half_pad = pad_size // 2
        extra_pad = pad_size % 2

        def replicate_pad(tensor, axis, pad_front, pad_back):
            slices = [slice(None)] * tensor.ndim
            front_slice = slices[:]
            back_slice = slices[:]

            # Replicate along the axis
            front_slice[axis] = slice(0, 1)  # First slice
            back_slice[axis] = slice(-1, None)  # Last slice

            front_pad = tensor[tuple(front_slice)].repeat_interleave(
                pad_front, dim=axis
            )
            back_pad = tensor[tuple(back_slice)].repeat_interleave(pad_back, dim=axis)
            return torch.cat([front_pad, tensor, back_pad], dim=axis)

        data = replicate_pad(data, axis, half_pad, half_pad + extra_pad)
        labels = replicate_pad(labels, axis, half_pad, half_pad + extra_pad)

        return data, labels

    def apply_padding(
        self, data: torch.Tensor, labels: torch.Tensor, pad_params: Dict[str, int]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply padding to data and labels.

        Args:
            data (torch.Tensor): The data tensor to be padded.
            labels (torch.Tensor): The labels tensor to be padded.
            pad_params (Dict[str, int]): Padding sizes for 'samples' and/or 'lines'.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: The padded data and labels tensors.
        """
        if "samples" in pad_params:
            data, labels = self.pad_dimension(
                data, labels, axis=1, pad_size=pad_params["samples"]
            )
        if "lines" in pad_params:
            data, labels = self.pad_dimension(
                data, labels, axis=0, pad_size=pad_params["lines"]
            )

        return data, labels

    def calculate_padding_params(self, data: torch.Tensor) -> Dict[str, int]:
        """
        Calculates the padding parameters.

        Args:
            data (torch.Tensor): The data tensor to calculate padding for.

        Returns:
            Dict[str, int]: Padding sizes for 'samples' and 'lines'.
        """
        pad_params = {}
        pad_params["samples"] = self.calculate_pad_size(data.shape[1])
        pad_params["lines"] = self.calculate_pad_size(data.shape[0])
        return pad_params

    def __call__(
        self, data: torch.Tensor, labels: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply padding to data and labels based on the selected strategy.

        Args:
            data (torch.Tensor): Input data tensor of shape
                [LINES, SAMPLES, CHANNELS].
            labels (torch.Tensor): Input labels tensor of shape
                [LINES, SAMPLES].

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: Padded data and labels tensors.
        """
        pad_params = self.calculate_padding_params(data)
        return self.apply_padding(data, labels, pad_params)


class TileData:
    """
    A PyTorch transform class to patch images into tiles and corresponding annotations into smaller tiles.
    """

    def __init__(self, tile_size: int, stride: int = None, crop_labels: bool = False):
        """
        Initializes the patching class with the specified tile size.

        Args:
            tile_size (int): The size of the tiles to generate.
        """
        self.tile_size = tile_size
        self.stride = (
            stride or tile_size
        )  # If no stride is provided, it defaults to tile_size.
        self.crop_labels = crop_labels

    def tile_tensor(
        self, tensor: torch.Tensor, tile_size: int, stride: int
    ) -> torch.Tensor:
        """
        Tiles a tensor into smaller tiles with a given stride.

        Args:
            tensor (torch.Tensor): Input tensor to be patched (e.g., data or labels).
            tile_size (int): The size of the tiles.
            stride (int): The stride for the tile extraction (for overlap).

        Returns:
            torch.Tensor:
                - If input is 3D `[H, W, C]`, returns `[num_tiles_H, num_tiles_W, tile_size, tile_size, C]`
                - If input is 2D `[H, W]`, returns `[num_tiles_H, num_tiles_W, tile_size, tile_size]`
        """
        H, W = tensor.shape[:2]  # Works for both 2D and 3D tensors

        # Ensure dimensions are large enough for patching
        assert (
            H >= tile_size and W >= tile_size
        ), "Tensor dimensions must be >= tile size."

        # Calculate number of tiles
        self.tiles_h = (H - tile_size) // stride + 1
        self.tiles_w = (W - tile_size) // stride + 1

        # Create tiles using unfold
        tiles = tensor.unfold(0, tile_size, stride).unfold(
            1, tile_size, stride
        )  # [tiles_H, tiles_W, tile_size, tile_size, ...]

        if tensor.ndimension() == 3:  # If input has channels (H, W, C)
            tiles = tiles.permute(
                0, 1, 3, 4, 2
            )  # [tiles_H, tiles_W, tile_size, tile_size, C]
        else:  # If input is 2D (H, W)
            tiles = tiles.permute(
                0, 1, 2, 3
            )  # [tiles_H, tiles_W, tile_size, tile_size]

        return tiles

    def reshape_tensor(
        self, tensor: torch.tensor, num_images: int, num_tiles_h: int, num_tiles_w: int
    ) -> torch.tensor:
        """
        Reshape tensor to match original shape of the data [num_image, C, H, W]

        Args:
            - tensor (torch.tensor): input tensor with shape
            [num_tiles, channels, H_tile, W_tile] or [num_tiles, H_tile, W_tile]
        Ouput:
            - (torch.tensor): output tensor with shape [num_image, channels, H, W]
        """
        if tensor.ndimension() == 4:  # [num_tiles, channels, H_tile, W_tile]
            C = tensor.shape[1]
            tensor_rearranged = (
                tensor.view(
                    num_images,
                    num_tiles_h,
                    num_tiles_w,
                    C,
                    self.tile_size,
                    self.tile_size,
                )
                .permute(0, 3, 1, 4, 2, 5)
                .contiguous()
                .view(
                    num_images,
                    C,
                    num_tiles_h * self.tile_size,
                    num_tiles_w * self.tile_size,
                )
            )
            return tensor_rearranged

        elif tensor.ndimension() == 3:  # [num_tiles, H_tile, W_tile]
            tensor_rearranged = (
                tensor.view(
                    num_images, num_tiles_h, num_tiles_w, self.tile_size, self.tile_size
                )
                .permute(0, 1, 3, 2, 4)
                .contiguous()
                .view(
                    num_images,
                    C,
                    num_tiles_h * self.tile_size,
                    num_tiles_w * self.tile_size,
                )
            )
            return tensor_rearranged

    def extract_center_from_tiles(
        self, labels_tiles: torch.Tensor, out_tile_size: int
    ) -> torch.Tensor:
        """
        Extract the central part of the input tiles as the output tiles.

        Args:
            labels_tiles (torch.Tensor): Input tensor with patched labels of shape
                                        [num_tiles_height, num_tiles_width, tile_size,
                                        tile_size, num_classes]
                                        for one-hot encoded labels, or
                                        [num_tiles_height, num_tiles_width, tile_size,
                                        tile_size]
                                        for class index labels.
            out_tile_size (int): The size of the output patch.

        Returns:
            torch.Tensor: Output tiles containing only the center of each input patch.
        """
        # Calculate the start and end indices for cropping
        start = (self.tile_size - out_tile_size) // 2
        end = start + out_tile_size

        # Check if the input is one-hot encoded (5D) or class indices (4D)
        if labels_tiles.dim() == 5:  # One-hot encoded case
            label_center_tiles = labels_tiles[:, :, start:end, start:end, :]
        elif labels_tiles.dim() == 4:  # Categorical class indices case
            label_center_tiles = labels_tiles[:, :, start:end, start:end]
        else:
            raise ValueError(f"Unexpected labels_tiles shape: {labels_tiles.shape}")

        return label_center_tiles

    def __call__(
        self, data: torch.Tensor, labels: torch.Tensor, out_tile_size: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply patching to the input data and labels.

        Args:
            data (torch.Tensor): Input data tensor of shape [Batch x Height x Width x Channels].
            labels (torch.Tensor): Input labels tensor of shape [Batch x Height x Width].
            out_tile_size (int): The size of the output label tiles.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: tiles of data and labels with shapes
                                               [tiles_H x tiles_W x tile_size x tile_size x Channels]
                                               and [tiles_H x tiles_W x out_tile_size x out_tile_size].
        """
        # Patch data (input image) with specified patch size and stride
        data_tiles = self.tile_tensor(data, self.tile_size, self.stride)
        # Patch labels (output) with the same stride
        labels_tiles = self.tile_tensor(labels, self.tile_size, self.stride)
        # Now we need to extract the center region of each input patch as the output
        if out_tile_size != self.tile_size and self.crop_labels:
            if self.tile_size % out_tile_size != 0:
                raise ValueError(
                    f"out_tile_size must be a divisor of tile_size ({self.tile_size}), "
                    f"but got {out_tile_size}."
                )
            labels_tiles = self.extract_center_from_tiles(labels_tiles, out_tile_size)
        return data_tiles, labels_tiles


class OneHotEncodeLabels:
    """
    Transform class to one-hot encode labels.
    """

    def __init__(self, num_classes: int):
        """
        Initialize the OneHotEncodeLabels transform.

        Args:
            num_classes (int): The total number of classes for one-hot encoding.
        """
        self.num_classes = num_classes

    def __call__(
        self, data: torch.Tensor, labels: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply one-hot encoding to the labels.

        Args:
            data (torch.Tensor): Input data tensor (unchanged).
            labels (torch.Tensor): Input labels tensor (class indices).

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: Original data tensor and one-hot encoded labels tensor.
        """
        # Ensure labels are long integers for one-hot encoding
        if not torch.is_floating_point(labels):
            labels = labels.long()

        # One-hot encode labels
        labels_one_hot = F.one_hot(labels, num_classes=self.num_classes)
        return data, labels_one_hot
