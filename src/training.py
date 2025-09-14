import torch
from configs.config_training import Config
from utils.logger import setup_logger
from training.trainer import Trainer

if __name__ == "__main__":
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    from configs.config_training import Config

    config = Config()
    config._set_model_name_folder()
    config.log_config()
    logger = setup_logger(config=config)
    trainer = Trainer(config=config, device=device, logger=logger)
    if config.num_runs > 1:
        trainer.fit_and_test_several_seed(num_runs=config.num_runs)
    else:
        trainer.fit()
        trainer.test_model()
