def transform_history_format(history):
    """
    Transforms the history dictionary into the format required by plot_training_history.

    Args:
        history (dict): Dictionary containing metrics in the new format.

    Returns:
        dict: Transformed dictionary compatible with plot_training_history.
    """
    transformed_history = {}

    for key, values in history.items():
        if key.startswith("train_"):
            metric_name = key.replace("train_", "")  # e.g., 'train_loss' -> 'loss'
            if metric_name not in transformed_history:
                transformed_history[metric_name] = {"train": [], "val": []}
            transformed_history[metric_name]["train"] = values
        elif key.startswith("val_"):
            metric_name = key.replace("val_", "")  # e.g., 'val_loss' -> 'loss'
            if metric_name not in transformed_history:
                transformed_history[metric_name] = {"train": [], "val": []}
            transformed_history[metric_name]["val"] = values

    return transformed_history
