import torch
import os
import logging
import numpy as np
from typing import Optional, Tuple
from data.hypso_dataset import (
    PreSavedTilesDataset,
    HypsoDatasetTilesOnTheFly,
)
from data.mat_dataset import MatDataset
from utils.workers import get_suggested_num_workers

logger = logging.getLogger(__name__)


def get_dataset(
    config: object,
    split: str,
    threshold_percentile: Optional[float] = None,
    nbr_stages: Optional[int] = None,
    stage: Optional[int] = None,
    with_path: str = False,
    pretraining: bool = False,
):
    """
    Factory function to get the appropriate dataset based on the configuration.
    Args:
        config (object): Configuration object containing dataset parameters.
        split (str): The dataset split. Expected values: 'train', 'val', 'test'.
        threshold_percentile (float, optional): If set, enables curriculum
            learning by only including tiles above this percentile. Defaults to None.
        nbr_stages (int, optional): Total number of curriculum stages. Defaults to None.
        stage (int, optional): Current curriculum stage (1-based). Defaults to None.
        with_path (bool, optional): Whether to return the path of each tile. Defaults to False.
        pretraining (bool, optional): Whether the dataset is for pretraining. Defaults to False.
    Returns:
        torch.utils.data.Dataset: The appropriate dataset instance.
    Raises:
        ValueError: If the dataset specified in config is not supported.
    """
    # --------------- Hypso ---------------#
    if config.dataset == "hypso":

        if config.onthefly or split == "test":
            dataset = HypsoDatasetTilesOnTheFly(
                split=split,
                tile_size=config.tile_size,
                is_3D=config.is_3D,
                pixelwise=config.pixelwise,
                stride=config.stride,
                apply_pca=getattr(config, "apply_pca", False),
                pca_channels=getattr(config, "pca_channels", 100),
            )

        else:
            if threshold_percentile is None:
                portion = getattr(config, "portion", None)
                portion = getattr(config, "pretraining_data_portion", portion)
                if portion is None:
                    portion = 1.0
                dataset = PreSavedTilesDataset(
                    split=split,
                    tile_size=config.tile_size,
                    pixelwise=config.pixelwise,
                    with_path=with_path,
                    portion=portion,
                    seed=config.seed,
                    apply_pca=getattr(config, "apply_pca", False),
                    pca_channels=getattr(config, "pca_channels", 100),
                )
            else:
                dataset = PreSavedTilesDataset(
                    split=split,
                    tile_size=config.tile_size,
                    pixelwise=config.pixelwise,
                    curriculum=True,
                    threshold_percentile=threshold_percentile,
                    nbr_stages=nbr_stages,
                    stage=stage,
                    with_path=with_path,
                    apply_pca=getattr(config, "apply_pca", False),
                    pca_channels=getattr(config, "pca_channels", 100),
                )
    # -------------------- Mat dataset --------------------------#
    elif config.dataset in ["paviaU", "pavia", "hanchuan"]:
        if config.onthefly:
            dataset = MatDataset(
                path_data_folder=config.path_to_data,
                path_stats=config.path_stats,
                split=split,
                stride=config.stride,
                tile_size=config.tile_size,
                nbr_channels=config.nbr_channels,
                nbr_sample_per_classe=config.nbr_tiles_training,
                nbr_classes=config.nbr_classes,
                pretraining=pretraining,
                with_path=with_path,
                apply_pca=getattr(config, "apply_pca", False),
                pca_channels=getattr(config, "pca_channels", 100),
            )
        else:
            logger.error(
                f"No tile saved for dataset {config.dataset}, use 'onthefly=True'"
            )

    else:
        logger.error(f"dataset {config.dataset} is not available")
    return dataset


def get_dataloaders(
    config: object,
    split: str,
    threshold_percentile: Optional[float] = None,
    nbr_stages: Optional[int] = None,
    stage: Optional[int] = None,
) -> torch.utils.data.DataLoader:
    """
    Create a DataLoader for the specified dataset and split.
    Args:
        config (object): Configuration object containing dataset parameters.
        split (str): The dataset split. Expected values: 'train', 'val', 'test'.
        threshold_percentile (float, optional): If set, enables curriculum
            learning by only including tiles above this percentile. Defaults to None.
        nbr_stages (int, optional): Total number of curriculum stages. Defaults to None.
        stage (int, optional): Current curriculum stage (1-based). Defaults to None.
    Returns:
        torch.utils.data.DataLoader: DataLoader for the specified dataset and split.
    Raises:
        ValueError: If the dataset specified in config is not supported.
    """
    logger.info(f"In get_dataloaders() for split {split}.")
    dataset = get_dataset(
        config=config,
        split=split,
        threshold_percentile=threshold_percentile,
        nbr_stages=nbr_stages,
        stage=stage,
    )
    shuffle = split == "train"
    # No several worker when using on the fly data
    if config.onthefly:
        return torch.utils.data.DataLoader(
            dataset,
            batch_size=config.batch_size,
            shuffle=shuffle,
        )
    # Optimize multiprocessing
    num_workers = min(config.num_workers, os.cpu_count())
    logger.info(f"Number of workers: {num_workers}")
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=shuffle,
        pin_memory=True,
        num_workers=num_workers,
        persistent_workers=True if num_workers > 0 else False,
    )


def get_dataloaders_pretraining(
    config: object,
    split: str,
    threshold_percentile: Optional[float] = 0,
    nbr_stages: Optional[int] = 1,
    stage: Optional[int] = 1,
) -> Tuple[torch.utils.data.DataLoader, Optional[torch.utils.data.DataLoader]]:
    """
    Create DataLoader(s) for pretraining on the Hypso tiled dataset.
    If config.pretraining == "mixed" first one is for mim and second one is for jigsaw

    Args:
        config (object):
            - dataset (str): must be "hypso"
            - tile_size (int): size of each square tile
            - batch_size (int): overall batch size
            - pretraining (str): one of "mim", "jigsaw", or "mixed"
        split (str): which split to load; e.g. "unlabeled", "train", or "val"
        threshold_percentile (float, optional): if set, enables curriculum
            learning by only including tiles above this percentile. Defaults to None.
        nbr_stages (int, optional): total number of curriculum stages. Defaults to None.
        stage (int, optional): current curriculum stage (1-based). Defaults to None.

    Returns:
        Tuple[DataLoader, Optional[DataLoader]]:
            primary_loader: the main DataLoader
            secondary_loader: for "mixed" pretraining only (or None otherwise)

    Raises:
        ValueError: if `config.dataset` is not "hypso" or if
            `config.pretraining` is an unsupported strategy.
    """

    logger.info("In get_dataloaders_pretraining().")

    shuffle = (split == "unlabeled") | (split == "train")
    workers_dict = {
        "hypso": get_suggested_num_workers(),
        "paviaU": 0,
        "pavia": 0,
        "hanchuan": 0,
    }

    def create_loader(dataset, batch_size, workers, shuffle=True, use_pin_memory=True):
        kwargs = dict(
            dataset=dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=workers,
        )

        if workers > 0:
            kwargs.update(
                pin_memory=use_pin_memory,
                persistent_workers=True,
                prefetch_factor=4,
            )
        else:
            kwargs.update(
                pin_memory=use_pin_memory,
            )

        return torch.utils.data.DataLoader(**kwargs)

    def make_dataset(pt_type):
        if config.dataset == "hypso":
            if threshold_percentile == 0 or split == "val":
                return PreSavedTilesDataset(
                    split=split,
                    tile_size=config.tile_size,
                    portion=config.pretraining_data_portion,
                )
            else:
                return PreSavedTilesDataset(
                    split="unlabeled",
                    curriculum=True,
                    tile_size=config.tile_size,
                    threshold_percentile=threshold_percentile,
                    nbr_stages=nbr_stages,
                    stage=stage,
                    portion=config.pretraining_data_portion,
                )
        else:
            curriculum = config.curriculum
            if threshold_percentile == 0 or split == "val":
                curriculum = False
            dataset = MatDataset(
                path_data_folder=config.path_to_data,
                path_stats=config.path_stats,
                split=split,
                stride=config.stride,
                tile_size=config.tile_size,
                nbr_channels=config.nbr_channels,
                nbr_sample_per_classe=config.nbr_tiles_training,
                nbr_classes=config.nbr_classes,
                pretraining=True,
                curriculum=curriculum,
                threshold_percentile=threshold_percentile,
                nbr_stages=nbr_stages,
                stage=stage,
                use_transform=False,
            )
            return dataset

    secondary: Optional[torch.utils.data.DataLoader] = None
    if config.pretraining in ("mim", "jigsaw"):
        primary = create_loader(
            dataset=make_dataset(config.pretraining),
            batch_size=config.batch_size,
            workers=workers_dict[config.dataset],
            shuffle=shuffle,
        )
    elif config.pretraining == "mixed":
        primary = create_loader(
            dataset=make_dataset(config.pretraining),
            batch_size=config.batch_size,
            workers=workers_dict[config.dataset] // 2,
            shuffle=shuffle,
        )
        secondary = create_loader(
            dataset=make_dataset(config.pretraining),
            batch_size=config.batch_size,
            workers=workers_dict[config.dataset] // 2,
            shuffle=shuffle,
        )
    else:
        raise ValueError(
            f"Pretraining {config.pretraining} strategy is not implemented."
        )

    return primary, secondary


def get_channel_statistics(path_stats_folder: str):
    """
    Calculate the mean and standard deviation of each channel in a dataset of images,
    ignoring specified channels and handling NaN values.

    This function processes images stored in a specified directory, computes the sum
    and squared sum of pixel values for each channel, and calculates the mean and
    standard deviation for each channel. It also handles images containing NaN values
    by skipping them and logs their filenames.

    Returns:
        tuple: A tuple containing:
            - channel_means (numpy.ndarray): The mean values for each channel, with
              shape (1, 1, 1, num_channels).
            - channel_stds (numpy.ndarray): The standard deviation values for each
              channel, with shape (1, 1, 1, num_channels).

    Notes:
        - The function assumes that the images are stored in subdirectories within
          the specified data folder.
        - The function saves the calculated mean and standard deviation values as
          .npy files in the specified stats folder.
        - The function prints progress messages and logs any images containing NaN
          values.
    """
    ignore_channels = [0, 1, 2, 3, 106, 107, 108, 109]
    train_path = os.path.join(path_stats_folder, "train")
    unlabeled_path = os.path.join(path_stats_folder, "unlabeled")
    images_dir = [
        d for d in os.listdir(train_path) if os.path.isdir(os.path.join(train_path, d))
    ] + [
        d
        for d in os.listdir(unlabeled_path)
        if os.path.isdir(os.path.join(unlabeled_path, d))
    ]
    channel_sums = np.zeros(112)
    channel_squared_sums = np.zeros(112)
    num_pixels = 0
    images_with_nan = []
    for i, data_subfolder_path in enumerate(images_dir):
        data_file = [
            f for f in os.listdir(data_subfolder_path) if f.endswith("-radiance.npy")
        ]
        if data_file:
            data_path = os.path.join(data_subfolder_path, data_file[0])
            image = np.load(data_path).astype(np.float32)
            if np.isnan(image).any():
                images_with_nan.append(data_file[0])
                logger.error(f"{data_file} contains nan value")
                continue
            image = np.delete(image, ignore_channels, axis=-1)
            channel_sums += image.sum(axis=(0, 1))
            channel_squared_sums += (image**2).sum(axis=(0, 1))
            num_pixels += image.shape[0] * image.shape[1]
        if i % 10 == 0:
            logger.info(f"image number {i}")
            channel_means = channel_sums / num_pixels
            variance = channel_squared_sums / num_pixels - channel_means**2
            negative_variance_indices = np.where(variance < 0)[0]
            if len(negative_variance_indices) > 0:
                logger.info(
                    f"Number of negative variances: {len(negative_variance_indices)}"
                )
                logger.info(
                    f"Negative variance values: {variance[negative_variance_indices]}"
                )
    channel_means = channel_sums / num_pixels
    variance = channel_squared_sums / num_pixels - channel_means**2

    # Check for negative variances
    negative_variance_indices = np.where(variance < 0)[0]
    if len(negative_variance_indices) > 0:
        logger.info(f"Number of negative variances: {len(negative_variance_indices)}")
        logger.info(f"Negative variance values: {variance[negative_variance_indices]}")

    variance = np.maximum(variance, 0)  # Ensure non-negative variance
    channel_stds = np.sqrt(variance)

    channel_means = channel_means.reshape(1, 1, 1, -1)
    channel_stds = channel_stds.reshape(1, 1, 1, -1)
    os.makedirs(path_stats_folder, exist_ok=True)
    np.save(os.path.join(path_stats_folder, "data_mean_full.npy"), channel_means)
    np.save(os.path.join(path_stats_folder, "data_std_full.npy"), channel_stds)
    return channel_means, channel_stds
