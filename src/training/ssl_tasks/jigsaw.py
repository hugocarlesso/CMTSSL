import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class JigsawPuzzleModelingDecoupled(nn.Module):
    def __init__(
        self,
        tiles_shape: Tuple[int, int, int],
        nbr_spectral_piece: int,
        nbr_spatial_piece: int,
    ):
        """
        Args:
            - tiles_shape (Tuple[int, int, int]): shape of the tiles that will be mixed
                with shape(C,H,W)
            - nbr_spectral_piece (int): number of pieces that will be mixed in the depth
                dimension
            - nbr_spatial_piece (int): number of pieces in the spatial dimension that
                will be mixed. Since tiles are squared it must be a clear squared value
                like 4, 16, 25 ...
        """
        super().__init__()
        self.tile_depth, self.tile_height, self.tile_width = map(int, tiles_shape)

        # Compute number of patches
        self.nbr_spectral_piece = int(nbr_spectral_piece)
        self.nbr_spatial_piece = int(nbr_spatial_piece)
        self.nbr_height_piece = int(nbr_spatial_piece**0.5)  # squared tile
        self.nbr_width_piece = int(nbr_spatial_piece**0.5)  # squared tile

        # Ensure divisibility constraints
        if self.tile_depth % self.nbr_spectral_piece != 0:
            raise ValueError(
                "Number of channels must be divisible by nbr_spectral_piece"
            )
        if self.tile_height % self.nbr_height_piece != 0:
            raise ValueError("Height must be divisible by nbr_height_piece")
        if self.tile_width % self.nbr_width_piece != 0:
            raise ValueError("Width must be divisible by patch_width")

        self.patch_height = self.tile_height // self.nbr_height_piece
        self.patch_width = self.tile_width // self.nbr_width_piece
        self.patch_depth = self.tile_depth // self.nbr_spectral_piece

    def build_spatial_patches(self, x: torch.Tensor) -> torch.Tensor:
        """
        Build the tensor containing spatial patchs.

        Args :
            x (torch.Tensor): input tensor with shape [B, C, H, W]
        Returns:
            (torch.Tensor): output tensor with patches having shape
                [B, nbr_spatial_piece, C, piece_height, piece_width]
        """
        batch_size, _, _, _ = x.shape
        # Rearrange to [batch, total_patches, channels, patch_height, patch_width]
        x_patches = (
            x.view(  # [B, C, H, W]  # [B, C, nbr_h_piece, piece_height, nbr_w_piece, piece_width]
                batch_size,
                self.tile_depth,
                self.nbr_height_piece,
                self.patch_height,
                self.nbr_width_piece,
                self.patch_width,
            )
            # [B, nbr_h_piece, nbr_w_piece, C, piece_height, piece_width]
            .permute(
                0, 2, 4, 1, 3, 5
            ).reshape(  # [B, nbr_spatial_piece, C, piece_height, piece_width]
                batch_size,
                self.nbr_spatial_piece,
                self.tile_depth,
                self.patch_height,
                self.patch_width,
            )
        )
        return x_patches

    def shuffle_spatial_patches(self, x_patches: torch.Tensor):
        """
        Shuffles the spatial patches and creates the index that will be predicted by the
        model

        Args:
            - x_patches (torch.Tensor): input tensor with shape
                [B, nbr_spatial_piece, C, piece_height, piece_width]
        Returns:
            (Tuple[torch.Tensor, torch.Tensor]): first element of the tuple is the
                shuffled tiles with shape [B,C,H,W], the second is the shuffled index
                that will be predicted shape [B, nbr_spatial_piece]
        """
        batch_size, _, _, _, _ = x_patches.shape

        shuffled_indices = torch.rand(
            batch_size, self.nbr_spatial_piece, device=x_patches.device
        ).argsort(
            dim=-1
        )  # [B, nbr_spatial_piece] with int

        shuffled_indices_expanded = (
            shuffled_indices.unsqueeze(-1)  # [B, nbr_spatial_piece]
            .unsqueeze(-1)
            .unsqueeze(-1)  # [B, nbr_spatial_piece, 1, 1 ,1]
            .expand(-1, -1, self.tile_depth, self.patch_height, self.patch_width)
            # [B, nbr_spatial_piece, C, piece_height ,piece_width]
        )

        # shuffling
        shuffled_patches = torch.gather(x_patches, 1, shuffled_indices_expanded)

        # Reshape back to original image shape
        shuffled_x = (
            shuffled_patches.view(  # [B, nbr_spatial_piece, C, piece_height ,piece_width]
                batch_size,
                self.nbr_height_piece,
                self.nbr_width_piece,
                self.tile_depth,
                self.patch_height,
                self.patch_width,
            )
            .permute(0, 3, 1, 4, 2, 5)
            .reshape(batch_size, self.tile_depth, self.tile_height, self.tile_width)
        )

        return shuffled_x, shuffled_indices

    def build_spectral_patches(self, x: torch.Tensor):
        """
        Build the tensor containing spectral patches.

        Args :
            x (torch.Tensor): input tensor with shape [B, C, H, W]
        Returns:
            (torch.Tensor): output tensor with patches having shape
                [B, nbr_spectral_piece, piece_depth, H, W]
        """
        batch_size, _, _, _ = x.shape

        # Reshape into channel groups
        x_grouped = x.view(
            batch_size,
            self.nbr_spectral_piece,
            self.patch_depth,
            self.tile_height,
            self.tile_width,
        )

        return x_grouped

    def shuffle_spectral_patches(self, x_grouped: torch.Tensor):
        """
        Shuffles the spectral patches and creates the index that will be predicted by the
        model

        Args:
            - x_patches (torch.Tensor): input tensor with shape
                [B, nbr_spectral_piece, piece_depth, H, W]
        Returns:
            (Tuple[torch.Tensor, torch.Tensor]): first element of the tuple is the
                shuffled tiles with shape [B, C, H, W], the second is the shuffled index
                that will be predicted shape [B, nbr_spectral_piece]
        """
        batch_size, _, _, _, _ = x_grouped.shape

        shuffled_indices = torch.rand(
            batch_size, self.nbr_spectral_piece, device=x_grouped.device
        ).argsort(dim=-1)

        indices_expanded = (
            shuffled_indices.unsqueeze(-1)
            .unsqueeze(-1)
            .unsqueeze(-1)
            .expand(-1, -1, self.patch_depth, self.tile_height, self.tile_width)
        )

        shuffled_x_grouped = torch.gather(x_grouped, 1, indices_expanded)

        # Reshape back to original image shape
        shuffled_x = shuffled_x_grouped.view(
            batch_size, self.tile_depth, self.tile_height, self.tile_width
        )

        return shuffled_x, shuffled_indices

    def forward(self, x: torch.Tensor):

        spatial_patches = self.build_spatial_patches(x)
        (shuffled_spatial_x, spatial_indices) = self.shuffle_spatial_patches(
            spatial_patches
        )

        spectral_patches = self.build_spectral_patches(x)
        (shuffled_spectral_x, spectral_indices) = self.shuffle_spectral_patches(
            spectral_patches
        )

        return (shuffled_spatial_x, spatial_indices), (
            shuffled_spectral_x,
            spectral_indices,
        )

    def compute_cosine_similarity(self, x: torch.Tensor):
        """
        Computes the cosine similarity between spatial and spectral patches independently,
        then multiplies them. After computing the similarity, we take the mean and median.
        Specifically, cosine similarity is computed for all unique pairs of patches.
        """
        # 1. Build spatial patches and compute cosine similarity
        x_spatial_patches = self.build_spatial_patches(
            x
        )  # Shape: [batch_size, total_patches, num_channels, patch_height, patch_width]

        # Flatten patches to [batch_size, total_patches, patch_height * patch_width]
        spatial_patches_flattened = x_spatial_patches.view(
            x_spatial_patches.shape[0], x_spatial_patches.shape[1], -1
        )

        # Normalize spatial patches
        norm_spatial_patches = F.normalize(
            spatial_patches_flattened.float(), p=2, dim=-1
        )  # Normalize across the flattened patch

        # Compute pairwise cosine similarity for spatial patches
        batch_size, total_patches, _ = norm_spatial_patches.shape
        pairwise_cosine_spatial = []

        for i in range(total_patches):
            for j in range(i + 1, total_patches):  # Unique pairs: i < j
                cosine_sim = torch.einsum(
                    "bc,bc->b",
                    norm_spatial_patches[:, i, :],
                    norm_spatial_patches[:, j, :],
                )
                pairwise_cosine_spatial.append(cosine_sim)

        pairwise_cosine_spatial = torch.stack(pairwise_cosine_spatial, dim=-1)

        # Take the mean and median over the pairwise similarities
        spatial_cosine_mean = pairwise_cosine_spatial.mean(
            dim=-1
        )  # Mean across the patch pairs
        spatial_cosine_median = pairwise_cosine_spatial.median(
            dim=-1
        ).values  # Median across the patch pairs
        spatial_cosine_max = pairwise_cosine_spatial.max(dim=-1).values

        # 2. Build spectral patches and compute cosine similarity
        x_spectral_patches = self.build_spectral_patches(
            x
        )  # Shape: [batch_size, total_patches, num_channels, patch_height, patch_width]

        # Flatten patches to [batch_size, total_patches, patch_height * patch_width]
        spectral_patches_flattened = x_spectral_patches.view(
            x_spectral_patches.shape[0], x_spectral_patches.shape[1], -1
        )

        # Normalize spectral patches
        norm_spectral_patches = F.normalize(
            spectral_patches_flattened.float(), p=2, dim=-1
        )  # Normalize across the flattened patch

        # Compute pairwise cosine similarity for spectral patches
        batch_size, total_patches, _ = norm_spectral_patches.shape
        pairwise_cosine_spectral = []

        for i in range(total_patches):
            for j in range(i + 1, total_patches):  # Unique pairs: i < j
                cosine_sim = torch.einsum(
                    "bc,bc->b",
                    norm_spectral_patches[:, i, :],
                    norm_spectral_patches[:, j, :],
                )
                pairwise_cosine_spectral.append(cosine_sim)

        pairwise_cosine_spectral = torch.stack(pairwise_cosine_spectral, dim=-1)
        # Take the mean and median over the pairwise similarities
        spectral_cosine_mean = pairwise_cosine_spectral.mean(
            dim=-1
        )  # Mean across the patch pairs
        spectral_cosine_median = pairwise_cosine_spectral.median(
            dim=-1
        ).values  # Median across the patch pairs
        spectral_cosine_max = pairwise_cosine_spectral.max(
            dim=-1
        ).values  # Max across the patch pairs

        # 3. Multiply the spatial and spectral cosine similarities
        combined_cosine_sim_mean = spatial_cosine_mean * spectral_cosine_mean
        combined_cosine_sim_median = spatial_cosine_median * spectral_cosine_median
        combined_cosine_sim_max = spatial_cosine_max * spectral_cosine_max

        return (
            combined_cosine_sim_mean,
            combined_cosine_sim_median,
            combined_cosine_sim_max,
        )

    def compute_cosine_similarity_edge(self, x: torch.Tensor, num_pixel: int):
        pairwise_cosine_spectral = []
        pairwise_cosine_spatial = []
        for i in range(1, max(self.num_patches_height, self.num_channels_groups)):
            # Spatial computations (height and width)
            if i < self.num_patches_height:
                border_down = x[
                    :, :, i * self.patch_height : i * self.patch_height + num_pixel, :
                ]
                border_down = F.normalize(border_down.float(), p=2, dim=(1, 2, 3))
                border_up = x[
                    :, :, i * self.patch_height - num_pixel : i * self.patch_height, :
                ]
                border_up = F.normalize(border_up.float(), p=2, dim=(1, 2, 3))
                cosine_sim_height = torch.einsum("bchw,bchw->b", border_up, border_down)
                border_right = x[
                    :, :, :, i * self.patch_height : i * self.patch_height + num_pixel
                ]
                border_right = F.normalize(border_right.float(), p=2, dim=(1, 2, 3))

                border_left = x[
                    :, :, :, i * self.patch_height - num_pixel : i * self.patch_height
                ]
                border_left = F.normalize(border_left.float(), p=2, dim=(1, 2, 3))

                cosine_sim_width = torch.einsum(
                    "bchw,bchw->b", border_right, border_left
                )

                # Compute spatial cosine similarity (height * width)
                cosine_sim = cosine_sim_height * cosine_sim_width
                pairwise_cosine_spatial.append(cosine_sim)

            # Spectral computations (depth)
            if i < self.num_channels_groups:
                border_depth = x[
                    :, i * self.patch_depth : i * self.patch_depth + num_pixel, :, :
                ]
                border_depth = F.normalize(border_depth.float(), p=2, dim=(1, 2, 3))

                border_shallow = x[
                    :, i * self.patch_depth - num_pixel : i * self.patch_depth, :, :
                ]
                border_shallow = F.normalize(border_shallow.float(), p=2, dim=(1, 2, 3))

                cosine_sim_height = torch.einsum(
                    "bchw,bchw->b", border_depth, border_shallow
                )

                pairwise_cosine_spectral.append(cosine_sim_height)

        # Stack the results along the last dimension
        pairwise_cosine_spectral = torch.stack(pairwise_cosine_spectral, dim=-1)
        pairwise_cosine_spatial = torch.stack(pairwise_cosine_spatial, dim=-1)
        print("pairwise_cosine_spectral", pairwise_cosine_spectral)
        print("pairwise_cosine_spatial", pairwise_cosine_spatial)

        spectral_cosine_mean = pairwise_cosine_spectral.mean(dim=-1)
        spectral_cosine_median = pairwise_cosine_spectral.median(dim=-1).values
        spectral_cosine_max = pairwise_cosine_spectral.max(dim=-1).values
        print("spectral_cosine_mean", spectral_cosine_mean)

        spatial_cosine_mean = pairwise_cosine_spatial.mean(dim=-1)
        spatial_cosine_median = pairwise_cosine_spatial.median(dim=-1).values
        spatial_cosine_max = pairwise_cosine_spatial.max(dim=-1).values
        print("spatial_cosine_mean", spatial_cosine_mean)

        pairwise_cosine_median = spectral_cosine_median * spatial_cosine_median
        pairwise_cosine_max = spectral_cosine_max * spatial_cosine_max
        pairwise_cosine_mean = spectral_cosine_mean * spatial_cosine_mean

        return pairwise_cosine_median, pairwise_cosine_max, pairwise_cosine_mean

    def compute_manhattan_similarity(self, x: torch.Tensor):
        """
        Computes the Manhattan (L1) distance between spatial and spectral patches independently,
        then multiplies them. After computing the similarity, we take the mean and median.
        """
        # 1. Build spatial patches and compute Manhattan distance
        x_spatial_patches = self.build_spatial_patches(
            x
        )  # [batch_size, total_patches, channels, patch_h, patch_w]

        # Flatten patches to [batch_size, total_patches, flattened_size]
        spatial_patches_flattened = x_spatial_patches.view(
            x_spatial_patches.shape[0], x_spatial_patches.shape[1], -1
        )

        # Compute pairwise Manhattan distance for spatial patches
        batch_size, total_patches, _ = spatial_patches_flattened.shape
        pairwise_manhattan_spatial = []

        for i in range(total_patches):
            for j in range(i + 1, total_patches):  # Unique pairs: i < j
                l1_distance = torch.cdist(
                    spatial_patches_flattened[:, i, :].unsqueeze(1),
                    spatial_patches_flattened[:, j, :].unsqueeze(1),
                    p=1,
                )
                pairwise_manhattan_spatial.append(l1_distance.squeeze(1))

        pairwise_manhattan_spatial = torch.stack(pairwise_manhattan_spatial, dim=-1)

        # Compute mean and median Manhattan distance for spatial patches
        spatial_manhattan_mean = pairwise_manhattan_spatial.mean(dim=-1)
        spatial_manhattan_median = pairwise_manhattan_spatial.median(dim=-1).values
        spatial_manhattan_max = pairwise_manhattan_spatial.max(dim=-1).values

        # 2. Build spectral patches and compute Manhattan distance
        x_spectral_patches = self.build_spectral_patches(
            x
        )  # [batch_size, total_patches, channels, patch_h, patch_w]

        # Flatten patches
        spectral_patches_flattened = x_spectral_patches.view(
            x_spectral_patches.shape[0], x_spectral_patches.shape[1], -1
        )

        # Compute pairwise Manhattan distance for spectral patches
        batch_size, total_patches, _ = spectral_patches_flattened.shape
        pairwise_manhattan_spectral = []

        for i in range(total_patches):
            for j in range(i + 1, total_patches):  # Unique pairs: i < j
                l1_distance = torch.cdist(
                    spectral_patches_flattened[:, i, :].unsqueeze(1),
                    spectral_patches_flattened[:, j, :].unsqueeze(1),
                    p=1,
                )
                pairwise_manhattan_spectral.append(l1_distance.squeeze(1))

        pairwise_manhattan_spectral = torch.stack(pairwise_manhattan_spectral, dim=-1)

        # Compute mean and median Manhattan distance for spectral patches
        spectral_manhattan_mean = pairwise_manhattan_spectral.mean(dim=-1)
        spectral_manhattan_median = pairwise_manhattan_spectral.median(dim=-1).values
        spectral_manhattan_max = pairwise_manhattan_spectral.max(dim=-1).values

        # 3. Multiply the spatial and spectral Manhattan distances
        combined_manhattan_mean = spatial_manhattan_mean + spectral_manhattan_mean
        combined_manhattan_median = spatial_manhattan_median + spectral_manhattan_median
        combined_manhattan_max = spatial_manhattan_max + spectral_manhattan_max

        return (
            combined_manhattan_mean,
            combined_manhattan_median,
            combined_manhattan_max,
        )
