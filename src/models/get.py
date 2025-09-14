from typing import Dict, Tuple
from ast import Dict
import logging
import torch
import torch.nn as nn
from timm.layers import BatchNormAct2d

from models.Justo_2D import (
    Justo2DUNetSimple,
    Justo2DUNetPixelClassification,
    JustoReconstruction,
    JustoJigsaw,
    JustoMixed,
)
from models.Justo_1D import JustoLiuNet1D
from models.CUNetPP_R import (
    CUNetPP2DReducedPixelClassification,
    CUNetPPReducedReconstruction,
    CUNetPPReducedJigsaw,
    CUNetPPReducedMixed,
)
from models.CLOLN import (
    BaseNet2DPixelClassification,
    BaseNetJigsaw,
    BaseNetMixed,
    BaseNetReconstruction,
)

logger = logging.getLogger(__name__)


def validate_config(required_fields, config):
    missing = [field for field in required_fields if not hasattr(config, field)]
    if missing:
        raise AttributeError(
            f"Missing config fields for model '{config.model_name}': {', '.join(missing)}"
        )


def get_models(config: object, device: torch.device) -> torch.nn.Module:
    """
    Returns the model based on the provided configuration, after validating required fields.

    Args:
        config (object): Configuration object containing the model type and its
        parameters.

    Returns:
        torch.nn.Module: The model.
    """

    def build_cloln():
        validate_config(["nbr_channels", "nbr_classes"], config)
        return BaseNet2DPixelClassification(
            input_channels=config.nbr_channels, num_classes=config.nbr_classes
        )

    def build_justo_unet_simple():
        validate_config(["nbr_channels", "nbr_classes"], config)
        return Justo2DUNetSimple(
            input_channels=config.nbr_channels, num_classes=config.nbr_classes
        )

    def build_justo_liunet():
        validate_config(["nbr_channels", "nbr_classes"], config)
        return JustoLiuNet1D(
            input_channels=config.nbr_channels, num_classes=config.nbr_classes
        )

    def build_justo_unet_pixelwise():
        validate_config(["nbr_channels", "nbr_classes"], config)
        return Justo2DUNetPixelClassification(
            input_channels=config.nbr_channels, num_classes=config.nbr_classes
        )

    def build_hypersigma():
        model = SSFusionFramework(
            img_size=config.tile_size,
            in_channels=config.pca_channels,
            patch_size=config.patch_size,
            classes=config.nbr_classes,
            model_size="base",
        )
        spat_base_path = config.spat_base_path
        spec_base_path = config.spec_base_path
        model_params = model.state_dict()
        spat_net = torch.load(spat_base_path, weights_only=False)
        for k in list(spat_net["model"].keys()):
            if "patch_embed.proj" in k:
                del spat_net["model"][k]
        for k in list(spat_net["model"].keys()):
            if "spat_map" in k:
                del spat_net["model"][k]
        for k in list(spat_net["model"].keys()):
            if "spat_output_maps" in k:
                del spat_net["model"][k]
        for k in list(spat_net["model"].keys()):
            if "pos_embed" in k:
                del spat_net["model"][k]
        spat_weights = {}
        prefix = "spat_encoder."
        for key, value in spat_net["model"].items():
            new_key = prefix + key
            spat_weights[new_key] = value
        per_net = torch.load(spec_base_path, weights_only=False)
        model_params = model.state_dict()
        for k in list(per_net["model"].keys()):
            if "patch_embed.proj" in k:
                del per_net["model"][k]
            if "spat_map" in k:
                del per_net["model"][k]
            if "fpn1.0.weight" in k:
                del per_net["model"][k]
        spec_weights = {}
        prefix = "spec_encoder."
        for key, value in per_net["model"].items():
            new_key = prefix + key
            spec_weights[new_key] = value
        model_params = model.state_dict()
        for k in list(spec_weights.keys()):
            if "spec_encoder.patch_embed" in k:
                del spec_weights[k]
        merged_params = {**spat_weights, **spec_weights}
        same_parsms = {
            k: v for k, v in merged_params.items() if k in model_params.keys()
        }
        model_params.update(same_parsms)
        model.load_state_dict(model_params)
        return model

    def build_cunet_pp_reduced_pixelwise():
        validate_config(["nbr_channels", "nbr_classes"], config)
        return CUNetPP2DReducedPixelClassification(
            input_channels=config.nbr_channels, num_classes=config.nbr_classes
        )

    model_factory = {
        "2D_Justo_UNet_Simple": build_justo_unet_simple,
        "2D_Justo_UNet_PixelWise": build_justo_unet_pixelwise,
        "2D_CUNet_PP_Reduced_PixelWise": build_cunet_pp_reduced_pixelwise,
        "JustoLiunet": build_justo_liunet,
        "Hypersigma": build_hypersigma,
        "CLOLN": build_cloln,
    }

    if config.model_name in model_factory:
        model = model_factory[config.model_name]()
        if config.replace_batch_norm:
            replace_batchnorm_with_groupnorm(model)
        model = model.to(device)
        return model
    else:
        raise ValueError(f"Model '{config.model_name}' is not implemented.")


def get_models_pretraining(config: object, device: torch.device) -> torch.nn.Module:
    """
    Returns the appropriate pretraining model based on the configuration.

    Args:
        config (object): Configuration object containing model_name and pretraining type.

    Returns:
        torch.nn.Module: The pretraining model.
    """

    def build_justo_unet_pretrain():
        return {
            "mim": lambda: (
                validate_config(["nbr_channels"], config),
                JustoReconstruction(config.nbr_channels),
            )[1],
            "jigsaw": lambda: (
                validate_config(
                    ["nbr_channels", "nbr_spatial_piece", "nbr_spectral_piece"], config
                ),
                JustoJigsaw(
                    config.nbr_channels,
                    config.nbr_spatial_piece,
                    config.nbr_spectral_piece,
                ),
            )[1],
            "mixed": lambda: (
                validate_config(
                    ["nbr_channels", "nbr_spatial_piece", "nbr_spectral_piece"], config
                ),
                JustoMixed(
                    config.nbr_channels,
                    config.nbr_spatial_piece,
                    config.nbr_spectral_piece,
                ),
            )[1],
        }.get(config.pretraining)

    def build_cunet_pp_reduced_pretrain():
        return {
            "mim": lambda: (
                validate_config(["nbr_channels"], config),
                CUNetPPReducedReconstruction(config.nbr_channels),
            )[1],
            "jigsaw": lambda: (
                validate_config(
                    [
                        "nbr_channels",
                        "nbr_spatial_piece",
                        "nbr_spectral_piece",
                        "tile_size",
                    ],
                    config,
                ),
                CUNetPPReducedJigsaw(
                    input_channels=config.nbr_channels,
                    tile_size=config.tile_size,
                    num_spatial_patches=config.nbr_spatial_piece,
                    num_spectral_patches=config.nbr_spectral_piece,
                ),
            )[1],
            "mixed": lambda: (
                validate_config(
                    [
                        "nbr_channels",
                        "nbr_spatial_piece",
                        "nbr_spectral_piece",
                        "tile_size",
                    ],
                    config,
                ),
                CUNetPPReducedMixed(
                    input_channels=config.nbr_channels,
                    num_spatial_patches=config.nbr_spatial_piece,
                    num_spectral_patches=config.nbr_spectral_piece,
                    tile_size=config.tile_size,
                ),
            )[1],
        }.get(config.pretraining)

    def build_cloln_pretrain():
        return {
            "mim": lambda: (
                validate_config(["nbr_channels"], config),
                BaseNetReconstruction(config.nbr_channels),
            )[1],
            "jigsaw": lambda: (
                validate_config(
                    [
                        "nbr_channels",
                        "nbr_spatial_piece",
                        "nbr_spectral_piece",
                        "tile_size",
                    ],
                    config,
                ),
                BaseNetJigsaw(
                    input_channels=config.nbr_channels,
                    tile_size=config.tile_size,
                    num_spatial_patches=config.nbr_spatial_piece,
                    num_spectral_patches=config.nbr_spectral_piece,
                ),
            )[1],
            "mixed": lambda: (
                validate_config(
                    [
                        "nbr_channels",
                        "nbr_spatial_piece",
                        "nbr_spectral_piece",
                        "tile_size",
                    ],
                    config,
                ),
                BaseNetMixed(
                    input_channels=config.nbr_channels,
                    num_spatial_patches=config.nbr_spatial_piece,
                    num_spectral_patches=config.nbr_spectral_piece,
                    tile_size=config.tile_size,
                ),
            )[1],
        }.get(config.pretraining)

    # Registry of pretraining builders
    pretrain_factory = {
        "2D_Justo_UNet_PixelWise": build_justo_unet_pretrain,
        "2D_CUNet_PP_Reduced_PixelWise": build_cunet_pp_reduced_pretrain,
        "CLOLN": build_cloln_pretrain,
    }

    builder_dict = pretrain_factory[config.model_name]()
    if builder_dict is None:
        raise ValueError(f"Pretraining model '{config.model_name}' is misconfigured.")

    builder = builder_dict
    if builder is None:
        raise ValueError(
            f"Pretraining type '{config.pretraining}' is not supported for model '{config.model_name}'."
        )
    model = builder()
    if hasattr(config, "recovery_checkpoint_path") and hasattr(
        config, "recovery_epoch_num"
    ):
        logger.info(
            f"Recovering pretraining from {config.recovery_checkpoint_path} at epoch {config.recovery_epoch_num}"
        )
        checkpoint = torch.load(config.recovery_checkpoint_path, map_location=device)
        missing_keys, unexpected_keys = model.load_state_dict(
            checkpoint["model_state_dict"], strict=False
        )
        if missing_keys:
            logger.warning(f"Missing keys when loading weights: {missing_keys}")
        if unexpected_keys:
            logger.warning(f"Unexpected keys when loading weights: {unexpected_keys}")
        else:
            logger.info("All weights loaded successfully.")
    if config.replace_batch_norm:
        replace_batchnorm_with_groupnorm(model)
    model = model.to(device)
    return model


def filter_layers(
    model: nn.Module,
    model_state_dict: Dict,
    state_dict_layer_prefix: str,
    prefix: str = "",
    prefix_to_remove: str = "",
) -> Tuple[nn.Module, Dict]:
    """
    Filters and loads a subset of weights into the given model.

    Extracts parameters from a state dict using a specified prefix,
    optionally prepending a new prefix to the keys, and loads the result
    into the model.

    Args:
        model (nn.Module): Target model to load the filtered weights into.
        model_state_dict (Dict): Full pretrained state dictionary.
        state_dict_layer_prefix (str): Prefix used to select relevant keys
            from the state dict.
        prefix (str, optional): Prefix to prepend to the filtered keys
            before loading. Defaults to "".

    Returns:
        Tuple[nn.Module, Dict]: A tuple containing the model with loaded
        weights and the filtered state dictionary.
    """
    # Filter state_dict to load only relevant layers based on layer_prefix
    filtered_state_dict = {
        f"{prefix}{k}".replace(prefix_to_remove, ""): v
        for k, v in model_state_dict.items()
        if k.startswith(state_dict_layer_prefix)
    }
    logger.info(f"Filtered dict keys: {filtered_state_dict.keys()}")

    # Load the filtered state_dict into the model
    missing_keys, unexpected_keys = model.load_state_dict(
        filtered_state_dict, strict=False
    )
    if len(unexpected_keys) > 0:
        logger.info(f"Unexpected keys: {unexpected_keys}")
    if len(missing_keys) > 0:
        logger.info(f"Missing keys: {missing_keys}")
    return model, filtered_state_dict


def freeze_layers(model: nn.Module, filtered_state_dict: Dict):
    """
    Freezes pretrained layers in the model based on a filtered state dict.

    Parameters in the model matching the filtered state dict keys are
    frozen by setting `requires_grad` to False. Other parameters remain
    trainable.

    Args:
        model (nn.Module): The model whose parameters will be frozen or left
            trainable.
        filtered_state_dict (Dict): Dictionary of pretrained parameters
            used to identify which layers to freeze.

    Returns:
        Module: The model with updated parameter training flags.
    """
    pretrained_layers = []
    random_layers = []

    # Identify pretrained and randomly initialized layers
    for name, param in model.named_parameters():
        if any(name.endswith(k) for k in filtered_state_dict):
            param.requires_grad = False  # Freeze pretrained layer
            pretrained_layers.append(name)
        else:
            param.requires_grad = True
            random_layers.append(name)

    logger.info(f"Pretrained (frozen) layers: {pretrained_layers}")
    logger.info(f"Randomly initialized (trainable) layers: {random_layers}")

    return model


def get_models_to_be_finetuned(config: object, device: torch.device) -> nn.Module:
    """
    Get model to be finetuned and load its weights.

    Args:
        config (object): finetuning configuration.
        device (torch.device): device to put model.

    Returns:
        nn.Module: Model to be finetuned initialized with pretrained weights
    """
    # Load model checkpoint
    checkpoint = torch.load(config.checkpoint_path, map_location=device)
    model_state_dict = checkpoint["model_state_dict"]
    logger.info(f"Loaded model {config.model_name}")
    logger.info(f"Pretraining strategy was {config.pretraining}")
    logger.info(f"Pretraining run path {config.checkpoint_path}")

    model = get_models(config=config, device=device)

    if config.model_name.startswith("2D") or config.model_name == "CLOLN":
        if any("encoder" in k for k in model_state_dict):
            model, _ = filter_layers(
                model=model,
                model_state_dict=model_state_dict,
                state_dict_layer_prefix="encoder",
            )
        else:
            model, _ = filter_layers(
                model=model,
                model_state_dict=model_state_dict,
                state_dict_layer_prefix="conv",
                prefix="encoder.",
            )
    else:
        raise ValueError(
            f"Unknown model name {config.model_name}. No finetuned applied."
        )

    return model.to(device)


class GroupNormAct(nn.Module):
    def __init__(self, num_channels, num_groups=8, act_layer=nn.ReLU):
        super().__init__()
        self.gn = nn.GroupNorm(num_groups=num_groups, num_channels=num_channels)
        self.act = act_layer()

    def forward(self, x):
        return self.act(self.gn(x))


def compute_num_groups(num_channels, max_groups=8):
    """
    Computes the largest number of groups (up to `max_groups`) that evenly divides `num_channels`.
    """
    for g in reversed(range(1, max_groups + 1)):
        if num_channels % g == 0:
            return g
    return 1  # fallback (LayerNorm-like)


def replace_batchnorm_with_groupnorm(module, max_groups=8):
    for name, child in module.named_children():
        if isinstance(child, nn.BatchNorm2d):
            num_channels = child.num_features
            num_groups = compute_num_groups(num_channels, max_groups)
            logger.info(
                f"Replacing BatchNorm2d at {name} with GroupNorm({num_groups}, {num_channels})"
            )
            setattr(
                module,
                name,
                nn.GroupNorm(num_groups=num_groups, num_channels=num_channels),
            )
        elif BatchNormAct2d is not None and isinstance(child, BatchNormAct2d):
            num_channels = child.bn.num_features
            num_groups = compute_num_groups(num_channels, max_groups)
            act_layer = type(child.act)
            logger.info(
                f"Replacing BatchNormAct2d at {name} with GroupNormAct({num_groups}, {num_channels}) + {act_layer}"
            )
            setattr(
                module,
                name,
                GroupNormAct(
                    num_channels=num_channels,
                    num_groups=num_groups,
                    act_layer=act_layer,
                ),
            )
        else:
            replace_batchnorm_with_groupnorm(child, max_groups)
