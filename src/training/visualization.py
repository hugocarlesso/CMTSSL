import matplotlib.pyplot as plt


def plot_training_history(history, save_path, epoch=None):
    """
    Plots all training and validation metrics in a single figure with subplots.

    Args:
        history (dict): Dictionary containing training and validation metrics.
        save_path (str): Path to save the plot.
    """
    num_metrics = len(history)
    fig, axes = plt.subplots(
        num_metrics, 1, figsize=(8, 4 * num_metrics)
    )  # One subplot per metric

    # If there's only one metric, make axes iterable
    if num_metrics == 1:
        axes = [axes]

    for ax, (metric, values) in zip(axes, history.items()):
        train_values = values["train"]
        val_values = values["val"]
        epochs = range(1, len(train_values) + 1)

        ax.plot(epochs, train_values, label=f"Training {metric}", marker="o")
        ax.plot(epochs, val_values, label=f"Validation {metric}", marker="s")
        ax.set_title(f"{metric.capitalize()} Over Epochs")
        ax.set_xlabel("Epochs")
        ax.set_ylabel(metric.capitalize())
        ax.legend()
        ax.grid(True)

    plt.tight_layout()
    # Save the plot
    if epoch != None:
        plot_path = f"{save_path}/training_history_plot_epoch_{epoch}.png"
    else:
        plot_path = f"{save_path}/training_history_plot.png"
    plt.savefig(plot_path)
    print(f"Saved combined plot at {plot_path}")
    plt.close()
