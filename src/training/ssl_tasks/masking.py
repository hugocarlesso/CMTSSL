import numpy as np
import torch
import torch.nn as nn
from typing import Tuple


class MaskedImageModeling(nn.Module):
    def __init__(
        self,
        tiles_spatial_size: Tuple[int, int],
        tiles_num_channels: int,
        mask_shape: Tuple[int, int, int],
        mask_ratio=0.7,
    ):
        """
        Initializes the MaskedImageModeling module.

        Args:
            tiles_spatial_size (Tuple[int, int]): The height and width of the tiles.
            tiles_num_channels (int): The number of channels in the input tensor.
            batch_size (int): The batch size of the input tensor.
            mask_shape (Tuple[int, int, int]): The shape of the mask (depth, height, width).
            mask_ratio (float): The ratio of patches to mask (default is 0.7).
        """
        super().__init__()

        self.mask_depth, self.mask_height, self.mask_width = mask_shape
        self.mask_ratio = mask_ratio
        self.tiles_height, self.tiles_width = tiles_spatial_size
        self.tiles_num_channels = tiles_num_channels

        # Ensure divisibility
        if self.tiles_num_channels % self.mask_depth != 0:
            raise ValueError(
                f"Number of channels {self.tiles_num_channels} must be divisible by mask_depth {self.mask_depth}"
            )
        if self.tiles_height % self.mask_height != 0:
            raise ValueError("Height must be divisible by mask_height")
        if self.tiles_width % self.mask_width != 0:
            raise ValueError("Width must be divisible by mask_width")

        # Compute patch grid sizes
        self.num_channels_groups = self.tiles_num_channels // self.mask_depth
        self.num_patches_height = self.tiles_height // self.mask_height
        self.num_patches_width = self.tiles_width // self.mask_width
        self.total_patches = (
            self.num_channels_groups * self.num_patches_height * self.num_patches_width
        )

        # Precompute patch indices
        grid_c, grid_h, grid_w = torch.meshgrid(
            torch.arange(self.num_channels_groups),
            torch.arange(self.num_patches_height),
            torch.arange(self.num_patches_width),
            indexing="ij",
        )
        self.patch_indices = torch.stack((grid_c, grid_h, grid_w), dim=-1).reshape(
            -1, 3
        )  # Shape (total_patches, 3)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Applies random masking to the input tensor.

        Args:
            x (torch.Tensor): The input tensor with shape (batch_size, channels, height, width).

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: The masked input tensor and the applied mask.
        """
        batch_size = x.shape[0]
        num_masked_patches = int(self.mask_ratio * self.total_patches)

        # Create mask tensor (default: all ones)
        mask = torch.ones_like(x, device=x.device)

        # Generate random masked indices in batch (batch_size, num_masked_patches)
        masked_indices = torch.randint(
            0, self.total_patches, (batch_size, num_masked_patches), device=x.device
        )
        self.patch_indices = self.patch_indices.to(x.device)
        # Gather selected patches (batch_size, num_masked_patches, 3)
        selected_patches = self.patch_indices[masked_indices]

        # Compute start indices for each dimension
        c_start = (
            selected_patches[..., 0] * self.mask_depth
        )  # (batch_size, num_masked_patches)
        h_start = selected_patches[..., 1] * self.mask_height
        w_start = selected_patches[..., 2] * self.mask_width

        # Generate offset indices
        c_offsets = torch.arange(self.mask_depth, device=x.device).view(
            1, 1, -1
        )  # (1, 1, mask_depth)
        h_offsets = torch.arange(self.mask_height, device=x.device).view(
            1, 1, -1
        )  # (1, 1, mask_height)
        w_offsets = torch.arange(self.mask_width, device=x.device).view(
            1, 1, -1
        )  # (1, 1, mask_width)

        # Expand indices for broadcasting
        batch_idx = torch.arange(batch_size, device=x.device).view(
            -1, 1, 1, 1, 1
        )  # (batch_size, 1, 1, 1, 1)

        # Fix the expansion of c_idx, h_idx, and w_idx
        c_idx = (c_start.unsqueeze(-1) + c_offsets).expand(
            -1, -1, self.mask_depth
        )  # (batch_size, num_masked_patches, mask_depth)
        h_idx = (h_start.unsqueeze(-1) + h_offsets).expand(
            -1, -1, self.mask_height
        )  # (batch_size, num_masked_patches, mask_height)
        w_idx = (w_start.unsqueeze(-1) + w_offsets).expand(
            -1, -1, self.mask_width
        )  # (batch_size, num_masked_patches, mask_width)

        # Ensure correct shape for advanced indexing
        c_idx = c_idx.unsqueeze(-1).unsqueeze(
            -1
        )  # (batch_size, num_masked_patches, mask_depth, 1, 1)
        h_idx = h_idx.unsqueeze(-2).unsqueeze(
            -1
        )  # (batch_size, num_masked_patches, 1, mask_height, 1)
        w_idx = w_idx.unsqueeze(-2).unsqueeze(
            -2
        )  # (batch_size, num_masked_patches, 1, 1, mask_width)

        # Broadcast indices correctly
        c_idx, h_idx, w_idx = torch.broadcast_tensors(
            c_idx, h_idx, w_idx
        )  # Ensures matching shape

        # Apply the mask
        mask[batch_idx, c_idx, h_idx, w_idx] = 0

        masked_x = x * mask  # Apply mask to input
        return masked_x, mask
