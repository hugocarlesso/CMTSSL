import os
from data.dict_dataset import dict_dataset
import logging

logger = logging.getLogger(__name__)


class Config:
    def __init__(self, dataset: str = None):
        self.dataset = dataset if dataset else "hanchuan"

        self.training_strategy = "from_scratch"  # "from_scratch", "finetuning"

        # ---  Training parameters ---
        self.tile_size = 16
        self.num_workers = 4
        self.encoder_lr = dict_dataset[self.dataset]["encoder_lr"][
            self.training_strategy
        ]
        self.decoder_lr = dict_dataset[self.dataset]["decoder_lr"][
            self.training_strategy
        ]
        self.weight_decay = dict_dataset[self.dataset]["wd"][self.training_strategy]
        self.batch_size = dict_dataset[self.dataset]["batch_size"][
            self.training_strategy
        ]
        self.epochs = dict_dataset[self.dataset]["epochs"][self.training_strategy]
        self.num_runs = 3
        self.patience = 5
        self.earlystopping = False
        self.seed = 42
        self.set_seed = dict_dataset[self.dataset]["set_seed"]
        self.metric_reference = "average_accuracy"
        self.metrics_segmentation = ["average_accuracy", "pixel_accuracy", "kappa"]
        self.optimizer = "AdamW"
        self.scheduler = "ReduceLROnPlateau"
        self.scheduler_patience = 5
        self.logging_freq = 100
        self.model_save_freq = 10
        self.model_name = "2D_CUNet_PP_Reduced_PixelWise"
        self.replace_batch_norm = False
        self.apply_pca = False
        self.pca_channels = None
        self.patch_size = None

        # ------  Finetuning Curriculum config ---
        self.curriculum_finetuning = False
        # self.nbr_stages = 3
        # self.epoch_first_stage_finetunning = 32
        # self.threshold_percentile = 10

        # Pretraining placeholders
        self.pretraining = None
        self.pretraining_data_portion = None
        self.curriculum_pretraining = None
        self.epoch_first_stage_pretraining = None
        self.nbr_stages_pretraining = None
        self.theshold_percentile_pretraining = None
        self.factor_curri = None
        self.checkpoint_path = None
        self.pretraining_param_path = None
        self.ablation_param = None

        # ---  Data parameters ---
        self.onthefly = dict_dataset[self.dataset]["on_the_fly"]
        self.pixelwise = True
        self.from_scratch = True
        self.stride = 1
        self.portion = dict_dataset[self.dataset]["portion"][
            self.training_strategy
        ]  # Portion of training data to use (between 0 and 1)
        self.is_3D = False
        self.ignore_background = dict_dataset[self.dataset]["ignore_background"]
        self.nbr_channels = dict_dataset[self.dataset]["nbr_channels"]
        self.input_image_shape = (self.nbr_channels, self.tile_size, self.tile_size)
        self.nbr_classes = dict_dataset[self.dataset]["nbr_classes"]
        self.path_model_weights = dict_dataset[self.dataset]["path_model_weights"]
        self.path_to_data = dict_dataset[self.dataset]["path_to_data"]
        self.path_stats = dict_dataset[self.dataset]["path_stats"]
        self.nbr_tiles_training = dict_dataset[self.dataset]["nbr_tiles_training"]

    def log_config(self):
        """
        log all configuration parameters for logging/debugging.
        """
        logger.info("Configuration:")
        for key, value in vars(self).items():
            logger.info(f"{key}: {value}")

    def _set_model_name_folder(self):
        parts = [
            self.training_strategy,
            self.model_name,
            f"portion_{self.portion}",
        ]
        if self.ablation_param is not None:
            parts.append(f"ablation_{self.ablation_param}")
        if self.training_strategy == "from_scratch":
            if self.curriculum_finetuning:
                parts.extend(
                    [
                        "curriculum_finetunning",
                        f"epoch_first_stage_{self.epoch_first_stage_finetunning}",
                    ]
                )
            else:
                parts.append(f"no_curriculum_finetunning_epochs_{self.epochs}")
        else:
            parts.insert(1, f"pretraining_data_{self.pretraining_data_portion}")

            if self.curriculum_finetuning:
                parts.extend(
                    [
                        "curriculum_finetunning",
                        f"epoch_first_stage_{self.epoch_first_stage_finetunning}",
                    ]
                )
            else:
                parts.append(f"no_curriculum_finetunning_epochs_{self.epochs}")
            pretrain_status = (
                "curriculum_pretraining"
                f"nbr_epoch__first_stage_{getattr(self, 'epoch_first_stage_pretraining', 'NA')}"
                f"_threshold_{getattr(self, 'theshold_percentile_pretraining', 'NA')}"
                f"_nbr_stage_{getattr(self, 'nbr_stages_pretraining', 'NA')}"
                f"_factor_curri_{getattr(self, 'factor_curri', 'NA')}"
                if self.curriculum_pretraining
                else "no_curriculum_pretraining"
            )
            parts.append(self.pretraining)
            parts.append(pretrain_status)

            if getattr(self, "pretraining_param_path", None):
                parts.append(self.pretraining_param_path)

            parts.append(
                f"encoder_lr_{self.encoder_lr}"
                f"_decoder_lr_{self.decoder_lr}"
                f"_bs_{self.batch_size}"
                f"_wd_{self.weight_decay}"
            )
        parts = [str(p) for p in parts if p not in (None, "", "None")]
        self.model_name_folder = os.path.join(*parts)
        self.model_save_path = os.path.join(
            self.path_model_weights, self.model_name_folder
        )
        self.log_dir_path = os.path.join(self.model_save_path, "logs")
        return
