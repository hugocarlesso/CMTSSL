import torch
from configs.config_pretraining import Config
from utils.logger import setup_logger
from training.pretrainer import PreTrainer

if __name__ == "__main__":
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    config = Config()
    logger = setup_logger(config=config)
    config.log_config(logger)
    pretrainer = PreTrainer(config=config, device=device, logger=logger)
    history = pretrainer.fit()
