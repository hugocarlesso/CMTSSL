import os
import json
from typing import Any, Dict, Tuple, Union, Optional, Literal
import torch
import torch.nn as nn
import torch.nn.functional as F
import time
import numpy as np
import random
import matplotlib.pyplot as plt
from logging import Logger
from training.ssl_tasks.jigsaw import JigsawPuzzleModelingDecoupled
from training.ssl_tasks.masking import MaskedImageModeling
from training.get import get_optimizer, get_scheduler
from data.get import get_dataloaders_pretraining, get_dataloaders
from models.get import get_models_pretraining


class PreTrainer:
    def __init__(
        self,
        config: Any,
        device: torch.device,
        logger: Logger,
    ):
        self.config = config
        self.split = "unlabeled" if self.config.dataset == "hypso" else "train"
        self.device = device
        self.logger = logger
        if self.config.set_seed:
            self.set_seed()
        self.LOSS_KEYS = self._build_loss_keys()
        self.model = get_models_pretraining(config=self.config, device=self.device)
        logger.info(f"Model is on cuda {next(self.model.parameters()).is_cuda}")
        self.transformer, self.transformer_secondary = self._select_transformer()
        self.optimizer = get_optimizer(self.model, self.config)
        self.scheduler = get_scheduler(self.optimizer, self.config)
        (self.val_loader, self.val_loader_secondary) = get_dataloaders_pretraining(
            self.config, split="val"
        )
        self.logger.info(
            f"Total number of batch in val loader : {len(self.val_loader)}"
        )

    def set_seed(self):
        SEED = self.config.seed
        self.logger.info(f"Seed is set to {SEED}")
        random.seed(SEED)
        np.random.seed(SEED)
        torch.manual_seed(SEED)
        torch.cuda.manual_seed(SEED)
        torch.backends.cudnn.deterministic = True

    def _select_transformer(
        self,
    ) -> Tuple[
        Union[MaskedImageModeling, JigsawPuzzleModelingDecoupled],
        Optional[Union[MaskedImageModeling, JigsawPuzzleModelingDecoupled]],
    ]:
        module_secondary = None
        if self.config.pretraining == "mim":
            module = MaskedImageModeling(
                tiles_spatial_size=(self.config.tile_size, self.config.tile_size),
                tiles_num_channels=self.config.nbr_channels,
                mask_shape=self.config.mask_shape,
                mask_ratio=self.config.mim_masking_ratio,
            )
        elif self.config.pretraining == "jigsaw":
            module = JigsawPuzzleModelingDecoupled(
                tiles_shape=(
                    self.config.nbr_channels,
                    self.config.tile_size,
                    self.config.tile_size,
                ),
                nbr_spectral_piece=self.config.nbr_spectral_piece,
                nbr_spatial_piece=self.config.nbr_spatial_piece,
            )
        elif self.config.pretraining == "mixed":
            module = MaskedImageModeling(
                tiles_spatial_size=(self.config.tile_size, self.config.tile_size),
                tiles_num_channels=self.config.nbr_channels,
                mask_shape=self.config.mask_shape,
                mask_ratio=self.config.mim_masking_ratio,
            )
            module_secondary = JigsawPuzzleModelingDecoupled(
                tiles_shape=(
                    self.config.nbr_channels,
                    self.config.tile_size,
                    self.config.tile_size,
                ),
                nbr_spectral_piece=self.config.nbr_spectral_piece,
                nbr_spatial_piece=self.config.nbr_spatial_piece,
            )

        self.logger.info("Transformer selected is %s", module.__class__.__name__)
        self.logger.info(
            "Transformer secondary selected is %s", module_secondary.__class__.__name__
        )
        return (module, module_secondary)

    def _build_loss_keys(self):
        base = {
            "mim": ["mim"],
            "jigsaw": ["jigsaw", "spatial", "spectral"],
            "mixed": ["mixed"],
        }
        expanded = {}
        for mode, names in base.items():
            train_keys = [f"train_{n}_losses" for n in names]
            val_keys = [k.replace("train_", "val_") for k in train_keys]
            expanded[mode] = train_keys + val_keys
        expanded["mixed"] = expanded["jigsaw"] + expanded["mim"] + expanded["mixed"]
        return expanded

    def init_history(self):
        """For epoch level storage (lists)."""
        keys = self.LOSS_KEYS[self.config.pretraining]
        return {k: [] for k in keys}

    def init_running(self, prefix: Literal["train", "val"]):
        keys = [
            k
            for k in self.LOSS_KEYS[self.config.pretraining]
            if k.startswith(f"{prefix}_")
        ]
        return {k: 0.0 for k in keys}

    def compute_loss_mim(
        self,
        batch: torch.Tensor,
        masking_module: "MaskedImageModeling",
    ) -> Tuple[torch.Tensor]:
        """Compute masked image modeling (MIM) loss using L1 reconstruction loss.

        Moves input batch to device, applies the masking module, performs forward
        pass through model, and computes the loss over masked regions.

        Args:
            batch (torch.Tensor): Input tensor of shape [B, C, H, W] containing
                image tiles.
            model (nn.Module): Model that processes the masked input and returns
                predicted reconstructions.
            masking_module (MaskedImageModeling): Module that applies masking to
                the input batch and returns masked input and binary mask.
            device (Union[str, torch.device]): Device to move data to, e.g.,
                "cuda" or "cpu".

        Returns:
            torch.Tensor: Scalar tensor representing the L1 loss over masked
        """
        batch = batch.to(self.device)

        masked_batch, mask = masking_module(batch)
        if self.config.pretraining == "mixed":
            _, _, output = self.model(masked_batch)
        else:
            output = self.model(masked_batch)

        masked_regions = mask == 0
        loss = F.l1_loss(
            output[masked_regions].to(self.device),
            batch[masked_regions].to(self.device),
        )
        return (loss,)

    def compute_loss_jigsaw(
        self,
        batch: torch.Tensor,
        jigsaw_module: "JigsawPuzzleModelingDecoupled",
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute Jigsaw puzzle loss using spatial and spectral permutations.

        Applies spatial and spectral shuffling using the jigsaw module, passes the
        shuffled inputs through the model, and computes the combined loss using
        a weighted average of the spatial and spectral losses.

        Args:
            batch (torch.Tensor): Input tensor of shape [B, C, H, W] containing
                image tiles.
            model (nn.Module): Model that outputs predictions for jigsaw tasks.
            jigsaw_module (JigsawPuzzleModelingDecoupled): Module that returns
                spatial and spectral shuffled batches and their labels.
        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor]: Tuple containing
                total loss, spatial loss, and spectral loss.
        """
        criterion = nn.CrossEntropyLoss(reduction="mean")
        batch = batch.to(self.device)

        (shuffle_spatial_x, shuffle_spatial_indices), (
            shuffle_spectral_x,
            shuffle_spectral_indices,
        ) = jigsaw_module(batch)

        shuffle_spatial_x = shuffle_spatial_x.to(self.device)
        shuffle_spatial_indices = shuffle_spatial_indices.to(self.device).long()
        shuffle_spectral_x = shuffle_spectral_x.to(self.device)
        shuffle_spectral_indices = shuffle_spectral_indices.to(self.device).long()
        if self.config.pretraining == "mixed":
            output_spatial, _, _ = self.model(shuffle_spatial_x)
            _, output_spectral, _ = self.model(shuffle_spectral_x)
        else:
            output_spatial, _ = self.model(shuffle_spatial_x)
            _, output_spectral = self.model(shuffle_spectral_x)

        spatial_loss = criterion(output_spatial.float(), shuffle_spatial_indices)
        spectral_loss = criterion(output_spectral.float(), shuffle_spectral_indices)

        loss = self.config.beta * spatial_loss + (1 - self.config.beta) * spectral_loss
        return loss, spatial_loss, spectral_loss

    def compute_loss_mixed(
        self,
        batch_mim: torch.Tensor,
        batch_jigsaw: torch.Tensor,
        jigsaw_module: "JigsawPuzzleModelingDecoupled",
        masking_module: "MaskedImageModeling",
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        jigsaw_loss, spatial_loss, spectral_loss = self.compute_loss_jigsaw(
            batch=batch_jigsaw, jigsaw_module=jigsaw_module
        )
        (mim_loss,) = self.compute_loss_mim(
            batch=batch_mim, masking_module=masking_module
        )
        loss = (
            self.config.mim_loss_coef * mim_loss
            + self.config.jig_spa_loss_coef * spatial_loss
            + self.config.jig_spe_loss_coef * spectral_loss
        )
        return jigsaw_loss, spatial_loss, spectral_loss, mim_loss, loss

    def compute_loss(
        self,
        batch: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
        prefix: Literal["train", "val"] = "train",
    ) -> Dict[str, torch.Tensor]:
        mode = self.config.pretraining
        if mode == "mixed":
            bm_batch, bj_batch = batch
            imgs_mim, _ = bm_batch
            imgs_jig, _ = bj_batch
            raw = self.compute_loss_mixed(
                batch_mim=imgs_mim,
                batch_jigsaw=imgs_jig,
                jigsaw_module=self.transformer_secondary,
                masking_module=self.transformer,
            )
        elif mode == "mim":
            imgs, _ = batch
            raw = self.compute_loss_mim(imgs, self.transformer)
        else:
            imgs, _ = batch
            raw = self.compute_loss_jigsaw(imgs, self.transformer)
        keys = [k for k in self.LOSS_KEYS[mode] if k.startswith(f"{prefix}_")]
        return dict(zip(keys, raw))

    @torch.no_grad()
    def warmup_batchnorm(self, num_batches: int = 100):
        """
        Run a few batches from the full dataset to initialize BatchNorm running stats.
        """
        self.logger.info(
            f"[BN Warmup] Running {num_batches} batches from full dataset..."
        )
        self.model.train()
        self.config.pixelwise = True
        dataloader = get_dataloaders(self.config, split="train")
        batches = iter(dataloader)
        for i in range(num_batches):
            try:
                batch = next(batches)
            except StopIteration:
                break  # not enough batches

            if isinstance(batch, (list, tuple)):
                imgs, _ = batch
            else:
                imgs = batch
            imgs = imgs.to(self.device)
            _ = self.model(imgs)  # forward pass to update BN stats

        self.logger.info("[BN Warmup] Done. Stats updated.")

    def freeze_batchnorm(self, module):
        for name, m in module.named_modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()  # prevents running_mean/var update
                for p in m.parameters():
                    p.requires_grad = False
                # Log layer name, mode, and parameter status
                self.logger.info(
                    f"Froze BatchNorm2d layer at '{name}' (set to eval mode, gradients disabled)"
                )

    def train_epoch(self) -> Dict[str, float]:
        self.model.train()
        running = self.init_running(prefix="train")
        if self.config.pretraining == "mixed":
            nb = min(len(self.train_loader), len(self.train_loader_secondary))
            for bm, bj in zip(self.train_loader, self.train_loader_secondary):

                self.optimizer.zero_grad()
                losses = self.compute_loss((bm, bj), prefix="train")
                losses[f"train_{self.config.pretraining}_losses"].backward()
                self.optimizer.step()
                for k, v in losses.items():
                    running[k] += v.item()
        else:
            nb = len(self.train_loader)
            for batch in self.train_loader:
                imgs, _ = batch
                self.optimizer.zero_grad()
                losses = self.compute_loss((imgs, None), prefix="train")
                losses[f"train_{self.config.pretraining}_losses"].backward()
                self.optimizer.step()
                for k, v in losses.items():
                    running[k] += v.item()
        return {k: running[k] / nb for k in running}

    @torch.no_grad()
    def validate_epoch(self) -> Dict[str, float]:
        self.model.eval()
        running = self.init_running(prefix="val")
        if self.config.pretraining == "mixed":
            nb = min(len(self.val_loader), len(self.val_loader_secondary))
            for bm, bj in zip(self.val_loader, self.val_loader_secondary):
                losses = self.compute_loss((bm, bj), prefix="val")
                for k, v in losses.items():
                    running[k] += v.item()
        else:
            nb = len(self.val_loader)
            for batch in self.val_loader:
                imgs, _ = batch
                losses = self.compute_loss((imgs, None), prefix="val")
                for k, v in losses.items():
                    running[k] += v.item()
        return {k: running[k] / nb for k in running}

    def save_stats(self, history, epoch):
        stats = {
            **history,
            **{
                "model_state_dict": self.model.state_dict(),
                "lr_current": self.scheduler.optimizer.param_groups[0]["lr"],
            },
        }
        torch.save(
            stats,
            os.path.join(
                self.config.model_run_path,
                "checkpoints",
                f"model_{self.config.model_name}_ep{epoch}.pth",
            ),
        )
        self.path_last = os.path.join(
            self.config.model_run_path,
            "checkpoints",
            f"model_{self.config.model_name}_ep{epoch}.pth",
        )

    def _build_epoch_schedule(self):
        if (
            self.config.curriculum
            and getattr(self.config, "threshold_percentile", None) is not None
            and getattr(self.config, "nbr_stages", None) is not None
            and getattr(self.config, "epoch_first_stage", None) is not None
            and getattr(self.config, "factor_curri", None) is not None
        ):
            self.logger.info("------ [Curriculum plan] ------")
            E0 = self.config.epoch_first_stage
            S = self.config.nbr_stages

            # 1) Compute per-stage lengths
            stage_lengths = [
                int(round(E0 * (self.config.factor_curri ** (i)))) for i in range(S)
            ]
            # 2) Compute remaining (full-data) length using factor at final stage
            rem_length = int(round(E0 * (self.config.factor_curri**S)))

            total_epochs = sum(stage_lengths) + rem_length

            # 3) Build a mapping: epoch -> stage (1..S) or None for full-data
            stage_for_epoch = []
            for stage_idx, length in enumerate(stage_lengths, start=1):
                stage_for_epoch += [stage_idx] * length
                self.logger.info(f"{length} epochs for stage {stage_idx}")
            stage_for_epoch += [None] * rem_length
            self.logger.info(f"{rem_length} epochs for full-data training")

        else:
            # no curriculum
            total_epochs = self.config.epochs
            stage_for_epoch = [None] * total_epochs
        return total_epochs, stage_for_epoch

    def fit(self):
        start_time = time.time()
        os.makedirs(
            os.path.join(self.config.model_run_path, "checkpoints"),
            exist_ok=True,
        )
        with open(
            os.path.join(self.config.model_run_path, "config.json"), "w"
        ) as json_file:
            json.dump(self.config.__dict__, json_file, indent=4)

        history = self.init_history()
        self.logger.info(f"History before train_epoch is {history}")

        # --- Build epoch schedule ---
        total_epochs, stage_for_epoch = self._build_epoch_schedule()

        # --- Training loop ---
        prev_stage = None
        if hasattr(self.config, "recovery_epoch_num"):
            # This is working only for no curriculum training resumption
            start_epoch = self.config.recovery_epoch_num + 1
            self.logger.info(f"Resuming training from epoch {start_epoch}")
        else:
            start_epoch = 1

        for epoch in range(start_epoch, total_epochs + 1):
            curr_stage = stage_for_epoch[epoch - 1]

            if curr_stage is not None:
                thr = self.config.threshold_percentile
                ns = self.config.nbr_stages
                self.logger.info(
                    f"[Epoch {epoch}/{total_epochs}] "
                    f"Curriculum stage {curr_stage}/{ns} (threshold={thr:.2f}%)"
                )
            else:
                thr = 0
                ns = 0
                self.logger.info(f"[Epoch {epoch}/{total_epochs}] Full-data training")

            if curr_stage != prev_stage or epoch == start_epoch:
                if epoch == start_epoch:
                    if getattr(self.config, "warmup_batchnorm", False):
                        self.warmup_batchnorm(num_batches=100)
                    if getattr(self.config, "freeze_batch_norm", False):
                        self.freeze_batchnorm(self.model)
                        self.logger.info(
                            "BatchNorm layers frozen after full-distribution warmup."
                        )
                if self.config.curriculum:
                    self.train_loader, self.train_loader_secondary = (
                        get_dataloaders_pretraining(
                            self.config,
                            split=self.split,
                            threshold_percentile=thr,
                            nbr_stages=ns,
                            stage=curr_stage,
                        )
                    )
                else:
                    self.train_loader, self.train_loader_secondary = (
                        get_dataloaders_pretraining(
                            self.config,
                            split=self.split,
                        )
                    )
                prev_stage = curr_stage
                self.logger.info(
                    f"Total number of batch in training {len(self.train_loader)}"
                )
            start_time_epoch = time.time()
            train_stats = self.train_epoch()
            val_stats = self.validate_epoch()

            # logging
            if epoch % self.config.logging_freq == 0:
                all_stats = {**train_stats, **val_stats}
                stats_msg = "\n".join(f"{k}: {v:.4f}" for k, v in all_stats.items())
                self.logger.info(
                    "Epoch %d:\n%s",
                    epoch,
                    stats_msg,
                )

            # append to history
            for k, v in train_stats.items():
                history[k].append(v)
            for k, v in val_stats.items():
                history[k].append(v)

            # scheduler
            if self.config.scheduler == "ReduceLROnPlateau":
                last_val = history[f"val_{self.config.pretraining}_losses"][-1]
                self.scheduler.step(last_val)
            else:
                self.scheduler.step()

            # checkpoint & plot
            if epoch % self.config.model_save_freq == 0:
                self.save_stats(history=history, epoch=epoch)
                self.plot_losses_from_history(history=history)

            self.logger.info(
                f"Duration epoch {epoch} = {time.time() - start_time_epoch:.3f}s"
            )
        self.save_stats(history=history, epoch=epoch)
        self.logger.info(
            f"End {self.config.pretraining} training in "
            f"{time.time() - start_time:.2f}s"
        )
        return history

    def plot_losses_from_history(
        self, history: Dict[str, list], figsize: Tuple[int, int] = (8, 4)
    ) -> None:
        """
        Plot all loss curves on a single figure with subplots.

        Args:
            history: dict with keys like 'train_mim_losses', 'val_mim_losses', etc.,
                    each mapping to a list of per-epoch values.
            figsize: base figure size; height will scale with number of metrics.
        """
        # Identify unique metrics
        metrics = sorted(
            key[len("train_") : -len("_losses")]
            for key in history.keys()
            if key.startswith("train_") and key.endswith("_losses")
        )
        n = len(metrics)
        if n == 0:
            return

        # Create a tall figure: one row per metric
        fig, axes = plt.subplots(
            n, 1, figsize=(figsize[0], figsize[1] * n), squeeze=False
        )

        epochs_by_metric = {}
        for metric in metrics:
            train_key = f"train_{metric}_losses"
            val_key = f"val_{metric}_losses"
            train_vals = history.get(train_key, [])
            val_vals = history.get(val_key, [])
            epochs = list(range(1, len(train_vals) + 1))
            epochs_by_metric[metric] = (epochs, train_vals, val_vals)

        # Plot each metric
        for i, metric in enumerate(metrics):
            ax = axes[i, 0]
            epochs, train_vals, val_vals = epochs_by_metric[metric]
            ax.plot(epochs, train_vals, marker="o", label="Train")
            if val_vals:
                val_epochs = epochs[: len(val_vals)]
                ax.plot(val_epochs, val_vals, marker="s", label="Val")
            ax.set_title(f"{metric.capitalize()} Loss")
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Loss")
            ax.legend()
            ax.grid(True)

        plt.tight_layout()
        # Save combined figure
        combined_fname = os.path.join(
            self.config.model_run_path, "losses_all_metrics.png"
        )
        fig.savefig(combined_fname)
        plt.close(fig)
