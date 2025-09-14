import torch
import logging

logger = logging.getLogger(__name__)


def get_optimizer(model: torch.nn.Module, config: object) -> torch.optim.Optimizer:
    """
    Returns an optimizer with separate learning rates for encoder and decoder if specified.

    Args:
        model (torch.nn.Module): The model to optimize (should have encoder/decoder attributes for split LR).
        config (object): Config with optimizer type and LR(s).

    Returns:
        torch.optim.Optimizer
    """
    opt_cls = {"Adam": torch.optim.Adam, "AdamW": torch.optim.AdamW}.get(
        config.optimizer
    )
    if not opt_cls:
        raise ValueError(f"Unsupported optimizer type: {config.optimizer}")

    if (
        hasattr(config, "encoder_lr")
        and hasattr(model, "encoder")
        and hasattr(model, "decoder")
    ):
        params = [
            {"params": model.encoder.parameters(), "lr": config.encoder_lr},
            {"params": model.decoder.parameters(), "lr": config.decoder_lr},
        ]
        logger.info(
            f"Optimizer: {config.optimizer}, encoder_lr={config.encoder_lr}, decoder_lr={config.decoder_lr}"
        )
        optimizer = opt_cls(params, weight_decay=getattr(config, "weight_decay", 0))
    else:
        params = model.parameters()
        lr = getattr(config, "encoder_lr", 1e-3)
        logger.info(f"Optimizer: {config.optimizer}, lr={lr}")
        optimizer = opt_cls(
            params, lr=lr, weight_decay=getattr(config, "weight_decay", 0)
        )

    return optimizer


def get_scheduler(
    optimizer: torch.optim.Optimizer, config: object
) -> torch.optim.lr_scheduler._LRScheduler:
    """
    Returns a learning rate scheduler based on the provided configuration.

    Args:
        optimizer (torch.optim.Optimizer): The optimizer for which to schedule the
        learning rate.
        config (object): Configuration object containing the scheduler type and its
        parameters.

    Returns:
        torch.optim.lr_scheduler._LRScheduler: The learning rate scheduler.

    Supported schedulers:
        - "ReduceLROnPlateau": Reduces the learning rate when a metric has stopped
        improving.
        - "cosine": Cosine annealing learning rate scheduler.
    """
    if config.scheduler == "ReduceLROnPlateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, factor=0.9, patience=config.scheduler_patience
        )
    elif config.scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=50, eta_min=0, last_epoch=-1, verbose=False
        )
    elif config.scheduler == "step":
        step = 10
        if hasattr(config, "scheduler_patience"):
            step = config.scheduler_patience
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=step, gamma=0.9  # Decays LR every step epochs
        )
    logger.info(f"Scheduler set to {config.scheduler}")
    return scheduler
