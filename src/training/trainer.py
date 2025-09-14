import time
from typing import Any, Dict, Literal, Optional
import os
import json
import random
import numpy as np
import torch
import torch.nn as nn
from logging import Logger
from utils.histories import transform_history_format
from models.get import (
    get_models_to_be_finetuned,
    get_models,
)
from training.get import get_optimizer, get_scheduler
from data.get import get_dataloaders
from training.visualization import plot_training_history
from metrics.torch_metrics import VectorizedMetricCalculatorPixelWise
from training.callbacks import EarlyStopping


class Trainer:
    def __init__(
        self,
        config: Any,
        device: torch.device,
        logger: Logger,
    ):
        self.config = config
        self.device = device
        self.logger = logger
        self.val_loader = get_dataloaders(self.config, "val")

    def _set_checkpoint_dir(self):
        self.checkpoints_path = os.path.join(self.config.model_save_path, "checkpoints")
        os.makedirs(self.checkpoints_path, exist_ok=True)

    def _save_config(self):
        self.config.log_config()
        os.makedirs(self.config.model_save_path, exist_ok=True)
        with open(os.path.join(self.config.model_save_path, "config.json"), "w") as f:
            json.dump(self.config.__dict__, f, indent=4)

    def _set_seed(self):
        SEED = self.config.seed
        self.logger.info(f"Seed is set to {SEED}")
        random.seed(SEED)
        np.random.seed(SEED)
        torch.manual_seed(SEED)
        torch.cuda.manual_seed(SEED)
        torch.backends.cudnn.deterministic = True

    def _init_history(self):
        history = {"train_loss": [], "val_loss": [], "learning_rate": []}
        for metric in self.config.metrics_segmentation:
            history[f"train_{metric}"] = []
            history[f"val_{metric}"] = []
        self.logger.info(f"History before train_epoch is {history}")
        return history

    def _init_running(self, prefix: Literal["train", "val"]):
        keys = [
            k
            for k in self.LOSS_KEYS[self.config.pretraining]
            if k.startswith(f"{prefix}_")
        ]
        return {k: 0.0 for k in keys}

    def _init_metrics(self):
        metrics_history_path = os.path.join(
            self.config.model_save_path, "train_val_metrics_history.json"
        )
        self.train_metrics = VectorizedMetricCalculatorPixelWise(
            num_classes=self.config.nbr_classes,
            metrics_list=self.config.metrics_segmentation,
            ignore_background=self.config.ignore_background,
        )
        self.val_metrics = VectorizedMetricCalculatorPixelWise(
            num_classes=self.config.nbr_classes,
            metrics_list=self.config.metrics_segmentation,
            ignore_background=self.config.ignore_background,
        )
        return metrics_history_path

    def _update_history(
        self,
        history: Dict[str, float],
        train_loss: float,
        val_loss: float,
        train_metrics_dict: Dict[str, float],
        val_metrics_dict: Dict[str, float],
    ):
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        current_lr = self.scheduler.optimizer.param_groups[0]["lr"]
        history["learning_rate"].append(float(current_lr))
        for metric in self.config.metrics_segmentation:
            if metric in train_metrics_dict:
                history[f"train_{metric}"].append(train_metrics_dict[metric])
            if metric in val_metrics_dict:
                history[f"val_{metric}"].append(val_metrics_dict[metric])
        return history

    def _scheduler_update(self, val_loss):
        if self.config.scheduler == "ReduceLROnPlateau":
            self.scheduler.step(val_loss)
        else:
            self.scheduler.step()

    def _set_earlystopping(self):
        earlystopping = None
        if hasattr(self.config, "patience") and self.config.earlystopping:
            earlystopping = EarlyStopping(patience=self.config.patience, delta=0)
        return earlystopping

    def train_epoch(self):
        self.model.train()
        nb = len(self.train_loader)
        train_loss = 0.0
        for batch_idx, (images, masks) in enumerate(self.train_loader):
            images, masks = images.to(self.device), masks.to(self.device)

            # Forward pass
            outputs = self.model(images)
            if masks.dim() == 4:
                masks = masks.argmax(dim=1)
            loss = self.criterion(outputs, masks)

            # Backward pass and optimization
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            # Update metrics
            self.train_metrics.update(batch_labels=masks, batch_preds=outputs)
            train_loss += loss.item()
        train_metrics_dict = self.train_metrics.compute_metrics()
        return train_loss / nb, train_metrics_dict

    @torch.no_grad()
    def validate_epoch(self) -> Dict[str, float]:
        self.model.eval()
        val_loss = 0.0
        nb = len(self.val_loader)
        for batch_idx, (images, masks) in enumerate(self.val_loader):
            images, masks = images.to(self.device), masks.to(self.device)
            # Forward pass
            outputs = self.model(images)
            if masks.dim() == 4:
                masks = masks.argmax(dim=1)
            loss = self.criterion(outputs, masks)
            # Update metrics
            self.val_metrics.update(batch_labels=masks, batch_preds=outputs)
            val_loss += loss.item()
        val_metrics_dict = self.val_metrics.compute_metrics()
        return val_loss / nb, val_metrics_dict

    def _build_epoch_schedule(self):
        if (
            getattr(self.config, "threshold_percentile", None) is not None
            and getattr(self.config, "nbr_stages", None) is not None
            and getattr(self.config, "epoch_first_stage_finetunning", None) is not None
        ):
            self.logger.info("------ [Curriculum plan] ------")
            E0 = self.config.epoch_first_stage_finetunning
            S = self.config.nbr_stages

            # 1) Compute per-stage lengths
            stage_lengths = [int(round(E0 * (1.5 ** (i)))) for i in range(S)]
            # 2) Compute remaining (full-data) length using factor at final stage
            rem_length = int(round(E0 * (1.5**S)))

            total_epochs = sum(stage_lengths) + rem_length

            # 3) Build a mapping: epoch -> stage (1..S) or None for full-data
            stage_for_epoch = []
            for stage_idx, length in enumerate(stage_lengths, start=1):
                stage_for_epoch += [stage_idx] * length
                self.logger.info(f"{length} epochs for stage {stage_idx}")
            stage_for_epoch += [None] * rem_length
            self.logger.info(f"{rem_length} epochs for full-data training")

        else:
            total_epochs = self.config.epochs
            stage_for_epoch = [None] * total_epochs
        return total_epochs, stage_for_epoch

    def _update_loader(self, curr_stage, prev_stage, epoch, total_epochs):
        if curr_stage is not None:
            thr = self.config.threshold_percentile
            ns = self.config.nbr_stages
            self.logger.info(
                f"[Epoch {epoch}/{total_epochs}] "
                f"Curriculum stage {curr_stage}/{ns} (threshold={thr}%)"
            )
        else:
            thr = None
            ns = None
            self.logger.info(f"[Epoch {epoch}/{total_epochs}] Full-data training")
            # --- Only initialize the train loader for no curriculum at the first epoch  or for curriculum each time a change of stage is performed---
        if curr_stage != prev_stage or epoch == 1:
            if self.config.curriculum_finetuning:
                self.train_loader = get_dataloaders(
                    self.config,
                    split="train",
                    threshold_percentile=thr,
                    nbr_stages=ns,
                    stage=curr_stage,
                )
            else:
                self.train_loader = get_dataloaders(
                    self.config,
                    split="train",
                )
            self.logger.info(
                f"Total number of batch in training {len(self.train_loader)}"
            )
            prev_stage = curr_stage
        return prev_stage

    def fit(self):
        start_time = time.time()

        self.model = self.select_model()
        total_nbr_batch = 0

        # --- Save config and set checkpoint dir ---
        self._save_config()
        self._set_checkpoint_dir()

        # --- Set seed for reproducibility ---
        if self.config.set_seed:
            self._set_seed()

        # --- Define optimizer, scheduler and loss ---
        self.optimizer = get_optimizer(model=self.model, config=self.config)
        self.scheduler = get_scheduler(self.optimizer, self.config)
        self.criterion = nn.CrossEntropyLoss(ignore_index=-1)

        history = self._init_history()
        earlystopping = self._set_earlystopping()
        self.model = self.model.to(self.device)
        best_model_save_path = os.path.join(
            self.config.model_save_path, f"best_{self.config.model_name}.pth"
        )

        # --- Define metrics ---
        metrics_history_path = self._init_metrics()

        # --- Build epoch schedule ---
        total_epochs, stage_for_epoch = self._build_epoch_schedule()

        # --- Training loop ---
        prev_stage = None
        best_val_metrics_dict = None
        best_val_metric_ref = 0.0
        for epoch in range(1, total_epochs + 1):

            self.train_metrics.reset()
            self.val_metrics.reset()

            prev_stage = self._update_loader(
                curr_stage=stage_for_epoch[epoch - 1],
                prev_stage=prev_stage,
                epoch=epoch,
                total_epochs=total_epochs,
            )

            total_nbr_batch += len(self.train_loader)
            start_time_epoch = time.time()

            train_loss, train_metrics_dict = self.train_epoch()
            val_loss, val_metrics_dict = self.validate_epoch()
            val_metric_ref = val_metrics_dict[self.config.metric_reference]
            history = self._update_history(
                history=history,
                train_loss=train_loss,
                val_loss=val_loss,
                train_metrics_dict=train_metrics_dict,
                val_metrics_dict=val_metrics_dict,
            )

            #  --- Save the self.model if it has the best validation loss so far ---
            if val_metric_ref > best_val_metric_ref:
                best_val_metric_ref = val_metric_ref
                best_val_metrics_dict = val_metrics_dict
                torch.save(self.model.state_dict(), best_model_save_path)
                self.logger.info(
                    f"self.model saved with validation {self.config.metric_reference}:"
                    f" {val_metric_ref:.4f}"
                )
            self.logger.info(
                f"Time epoch {epoch}: {time.time() - start_time_epoch:.2f} seconds \n"
                f"Training Metrics: {train_metrics_dict} \n"
                f"Validation Metrics: {val_metrics_dict} \n"
                f"Learning rate {history['learning_rate'][-1]}"
            )
            #  --- Save the self.model weights if it has the best validation loss so far or if earlystopping is triggered ---
            if earlystopping is not None:
                earlystopping.update(val_loss)
            if (epoch % self.config.model_save_freq == 0) or (
                (earlystopping is not None) and (earlystopping(epoch))
            ):
                transform_histo = transform_history_format(history)
                plot_training_history(transform_histo, self.config.model_save_path)
                torch.save(
                    self.model.state_dict(),
                    os.path.join(
                        self.checkpoints_path,
                        f"{self.config.model_name}_epoch_{epoch}.pth",
                    ),
                )
                if earlystopping is not None:
                    if earlystopping(epoch):
                        break
            #  --- Scheduler update ---
            self._scheduler_update(val_loss)

        total_training_time = time.time() - start_time
        self.logger.info(f"Total training time: {total_training_time:.2f} seconds")
        with open(metrics_history_path, "w") as f:
            json.dump(history, f, indent=4)

        self.logger.info("Training complete!")
        self.logger.info(f"Best validation metric dicts {best_val_metrics_dict}")
        self.logger.info(f"Total number of batch seen during {total_nbr_batch}")
        return history, best_val_metrics_dict

    def fit_and_test_several_seed(self, num_runs):
        main_dir_path = self.config.model_save_path
        initial_seed = self.config.seed
        for run in range(1, num_runs + 1):
            self.logger.info(f"--- [Run {run}/{num_runs}] ---")
            self.config.model_save_path = os.path.join(main_dir_path, f"run_{run}")
            self.config.seed = initial_seed + run
            self.fit()
            self.test_model()
            self.logger.info(f"------------------------")

    def test_model(
        self, best_model_save_path: Optional[str] = None, save_results: bool = True
    ) -> Dict[str, float]:
        """
        Evaluate the trained model on the test dataset.
        Args:
            best_model_save_path (Optional[str], optional): Path to the best model weights.
                If None, defaults to the best model in the config's model save path.
            save_results (bool, optional): Whether to save the test metrics to a JSON file. Defaults to True.
        Returns:
            Dict[str, float]: Dictionary containing computed test metrics.
        """
        if best_model_save_path is None:
            best_model_save_path = os.path.join(
                self.config.model_save_path, f"best_{self.config.model_name}.pth"
            )
        self.model = get_models(config=self.config, device=self.device)
        self.model.load_state_dict(torch.load(best_model_save_path))
        self.model = self.model.to(self.device)
        # Set model to evaluation mode
        self.model.eval()
        # Initialize the metric calculator
        test_metrics = VectorizedMetricCalculatorPixelWise(
            num_classes=self.config.nbr_classes,
            metrics_list=self.config.metrics_segmentation,
            ignore_background=self.config.ignore_background,
        )
        test_metrics.reset()
        test_metrics_path = os.path.join(
            self.config.model_save_path, "test_metrics.json"
        )
        test_loss = 0.0
        criterion = nn.CrossEntropyLoss(ignore_index=-1)
        test_loader = get_dataloaders(self.config, "test")
        self.logger.info(f"Total number of test batches: {len(test_loader)}")
        with torch.no_grad():
            for batch_idx, (images, masks) in enumerate(test_loader):
                images, masks = images.to(self.device), masks.to(self.device)

                # Check for NaNs in inputs
                if torch.isnan(images).any():
                    self.logger.error(f"[Batch {batch_idx}] NaNs in input images")
                if torch.isnan(masks).any():
                    self.logger.error(f"[Batch {batch_idx}] NaNs in masks")
                # Forward pass
                outputs = self.model(images)
                # Check model output
                if torch.isnan(outputs).any():
                    self.logger.error(f"[Batch {batch_idx}] NaNs in model outputs")
                if torch.isinf(outputs).any():
                    self.logger.error(f"[Batch {batch_idx}] Infs in model outputs")

                if masks.dim() == 4:
                    masks = masks.argmax(dim=1)
                if (masks != -1).sum() == 0:
                    continue
                loss = criterion(outputs, masks)

                test_metrics.update(batch_labels=masks, batch_preds=outputs)

                test_loss += loss.item()

        # Compute and log final metrics
        test_metrics_dict = test_metrics.compute_metrics()
        test_loss /= len(test_loader)

        self.logger.info(f"Test Loss: {test_loss:.4f}")
        self.logger.info(f"Test Metrics: {test_metrics_dict}")
        if save_results:
            with open(test_metrics_path, "w") as f:
                json.dump(test_metrics_dict, f, indent=4)
        return test_metrics_dict

    def select_model(self):
        """
        Returns:
            nn.Module: model to be trained, either initialized with pretrained weights or randomly initialized
        """
        dico_get_model = {
            "from_scratch": get_models,
            "finetuning": get_models_to_be_finetuned,
        }
        model = dico_get_model.get(self.config.training_strategy)(
            config=self.config, device=self.device
        )
        model = model.to(self.device)
        self.logger.info(
            f"Model selected: {model.__class__.__name__} on device {self.device}"
        )
        return model
