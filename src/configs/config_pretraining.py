import os
from data.dict_dataset import dict_dataset
from utils.path import (
    REPO_ROOT,
)


class Config:
    def __init__(
        self,
        pretraining: str = None,
        curriculum: bool = False,
        nbr_stages: int = None,
        epoch_first_stage: int = None,
        threshold_percentile: int = None,
        factor_curri: float = None,
        jig_spa_loss_coef: int = None,
        jig_spe_loss_coef: int = None,
        mim_loss_coef: int = None,
        ablation_param: str = None,
    ):
        self.dataset = "hanchuan"
        self.onthefly = dict_dataset[self.dataset]["on_the_fly"]
        self.tile_size = 16
        self.pretraining_data_portion = dict_dataset[self.dataset]["portion"][
            "pretraining"
        ]
        self.pretraining = pretraining if pretraining is not None else "mim"
        self.stride = dict_dataset[self.dataset]["pretraining_stride"]
        self.set_seed = True
        self.seed = 42

        # Jigsaw config
        self.nbr_spatial_piece = 4
        self.nbr_spectral_piece = dict_dataset[self.dataset]["jigsaw_spectral_piece"]
        self.beta = 0.5
        self.jig_spa_loss_coef = (
            jig_spa_loss_coef if jig_spa_loss_coef is not None else 1
        )
        self.jig_spe_loss_coef = (
            jig_spe_loss_coef if jig_spe_loss_coef is not None else 1
        )

        ## Curriculum config
        self.curriculum = curriculum if curriculum is not None else False
        self.nbr_stages = nbr_stages if nbr_stages is not None else 3
        self.epoch_first_stage = (
            epoch_first_stage if epoch_first_stage is not None else 32
        )
        self.threshold_percentile = (
            threshold_percentile if threshold_percentile is not None else 10
        )
        self.factor_curri = factor_curri if factor_curri is not None else 1.5

        self.ablation_param = None
        ## MIM config
        self.patch_size = 4
        self.mim_masking_ratio = 0.6
        self.band_patch_size = dict_dataset[self.dataset]["band_patch_size"]
        self.mask_shape = (self.band_patch_size, self.patch_size, self.patch_size)
        self.mim_loss_coef = mim_loss_coef if mim_loss_coef is not None else 4

        ## Training config
        self.replace_batch_norm = False
        self.freeze_batch_norm = True
        self.warmup_batchnorm = True
        self.num_workers = 4
        self.epochs = dict_dataset[self.dataset]["epochs"]["pretraining"]
        self.scheduler = "ReduceLROnPlateau"
        self.scheduler_patience = 5
        # self.step = 10
        self.learning_rate = dict_dataset[self.dataset]["pretraining_lr"]
        self.weight_decay = dict_dataset[self.dataset]["wd"]["pretraining"]
        self.path_to_data = dict_dataset[self.dataset]["path_to_data"]
        self.path_stats = dict_dataset[self.dataset]["path_stats"]
        self.nbr_channels = dict_dataset[self.dataset]["nbr_channels"]
        self.input_image_shape = (self.nbr_channels, self.tile_size, self.tile_size)
        self.nbr_classes = dict_dataset[self.dataset]["nbr_classes"]
        self.nbr_tiles_training = dict_dataset[self.dataset]["nbr_tiles_training"]
        self.batch_size = dict_dataset[self.dataset]["batch_size"]["pretraining"]
        self.name_mat_hsi = dict_dataset[self.dataset]["name_mat_hsi"]
        self.name_mat_label = dict_dataset[self.dataset]["name_mat_label"]
        self.name_hsi = dict_dataset[self.dataset]["name_hsi"]
        self.name_label = dict_dataset[self.dataset]["name_label"]
        self.optimizer = "AdamW"

        self.logging_freq = 1
        self.model_save_freq = 10
        self.model_name = "CLOLN"

        self.model_run_path = self._set_model_name_folder()
        self.log_dir_path = os.path.join(self.model_run_path, "logs")

    def log_config(self, logger):
        """
        Print all configuration parameters for logging/debugging.
        """
        logger.info("Configuration:")
        for key, value in vars(self).items():
            logger.info(f"{key}: {value}")

    def _set_model_name_folder(self):
        parts = [
            REPO_ROOT,
            "MODELS",
            "pretraining",
            self.dataset,
            f"portion_{self.pretraining_data_portion}",
            self.pretraining,
            self.model_name,
            f"stride_{self.stride}",
            "curriculum" if self.curriculum else "no_curriculum",
        ]
        if self.ablation_param is not None:
            parts.append(f"ablation_{self.ablation_param}")
        if self.curriculum:
            parts.append(
                f"nbr_epoch__first_stage_{getattr(self, 'epoch_first_stage', 'NA')}"
                f"_threshold_{getattr(self, 'threshold_percentile', 'NA')}"
                f"_nbr_stage_{getattr(self, 'nbr_stages', 'NA')}"
                f"_factor_curri_{getattr(self, 'factor_curri', 'NA')}"
            )

        if self.pretraining == "mixed":
            parts.append(
                f"nbr_spatial_piece_{self.nbr_spatial_piece}_nbr_spectral_piece_{self.nbr_spectral_piece}_"
                f"mim_masking_ratio_{self.mim_masking_ratio}_mim_{self.mim_loss_coef}_spa_{self.jig_spa_loss_coef}_spe_{self.jig_spe_loss_coef}"
            )
        elif self.pretraining == "mim":
            parts.append(f"mim_masking_ratio_{self.mim_masking_ratio}")
        elif self.pretraining == "jigsaw":
            parts.append(
                f"nbr_spatial_piece_{self.nbr_spatial_piece}_nbr_spectral_piece_{self.nbr_spectral_piece}"
            )

        parts.append(f"lr_{self.learning_rate}_weight_decay_{self.weight_decay}")
        return os.path.join(*parts)
