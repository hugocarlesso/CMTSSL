import logging
import os


def setup_logger(config) -> logging.Logger:
    """
    Set up the root logger. Should be called once (e.g., in main.py).
    Configures logging so that all modules using `getLogger(__name__)` will output.
    """
    log_dir = config.log_dir_path
    os.makedirs(log_dir, exist_ok=True)
    log_file_path = os.path.join(log_dir, "logger.log")
    handlers = [logging.StreamHandler()]

    file_handler = logging.FileHandler(log_file_path)
    handlers.append(file_handler)

    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=handlers,
        force=True,  # Overwrites any previous logging config
    )

    return logging.getLogger()  # Root logger
