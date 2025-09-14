import logging

logger = logging.getLogger(__name__)


class EarlyStopping:
    def __init__(self, patience=5, delta=0):
        self.patience = patience
        self.delta = delta
        self.best_loss = float("inf")
        self.counter = 0

    def update(self, val_loss):
        if val_loss < self.best_loss - self.delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1

    def __call__(self, epoch):
        if self.counter >= self.patience:
            logger.info(f"Early stopping triggered at epoch {epoch}")
            return True  # Stop training
        return False  # Continue training
