import torch
import torch.nn.functional as F


def compute_confusion_matrix(
    gt: torch.Tensor, pred: torch.Tensor, num_classes: int
) -> torch.Tensor:
    """
    Compute the confusion matrix for segmentation predictions.

    Args:
        gt (torch.Tensor): Ground truth labels, flattened (1D torch.Tensor).
        pred (torch.Tensor): Predicted labels, flattened (1D torch.Tensor).
        num_classes (int): Number of classes.

    Returns:
        torch.Tensor: Confusion matrix of shape (num_classes, num_classes).
    """
    indices = gt * num_classes + pred
    return torch.bincount(indices, minlength=num_classes**2).reshape(
        num_classes, num_classes
    )


def compute_basic_stats(
    cm: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Extract TP, FP, FN, and TN from a confusion matrix.

    Args:
        cm (torch.Tensor): Confusion matrix of shape (num_classes, num_classes).

    Returns:
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]: TP, FP, FN, TN for each class.
    """
    TP = torch.diag(cm)
    FP = cm.sum(dim=0) - TP
    FN = cm.sum(dim=1) - TP
    TN = cm.sum() - (TP + FP + FN)
    return TP, FP, FN, TN


def compute_pixel_accuracy(TP: torch.Tensor, total_pixels: int) -> float:
    """
    Compute overall pixel accuracy.

    Args:
        TP (torch.Tensor): True positives per class.
        total_pixels (int): Total number of pixels evaluated.

    Returns:
        float: Pixel accuracy score.
    """
    return (TP.sum() / max(1, total_pixels)).item()


def compute_average_accuracy(
    TP: torch.Tensor, FN: torch.Tensor, smooth: float = 1e-7
) -> float:
    """
    Compute average per-class accuracy.

    Args:
        TP (torch.Tensor): True positives per class.
        FN (torch.Tensor): False negatives per class.
        smooth (float, optional): Small constant to avoid division by zero.
        start_idx (int, optional): Class index to start from (e.g., skip background).

    Returns:
        float: Average class accuracy.
    """
    acc = (TP + smooth) / (TP + FN + smooth)
    return acc.mean().item()


def compute_dice(
    TP: torch.Tensor, FP: torch.Tensor, FN: torch.Tensor, smooth: float = 1e-7
) -> float:
    """
    Compute mean Dice coefficient across classes.

    Args:
        TP (torch.Tensor): True positives per class.
        FP (torch.Tensor): False positives per class.
        FN (torch.Tensor): False negatives per class.
        smooth (float, optional): Smoothing constant.
        start_idx (int, optional): Class index to start from.

    Returns:
        float: Mean Dice score.
    """
    dice = (2 * TP + smooth) / (2 * TP + FP + FN + smooth)
    return dice.mean().item()


def compute_miou(
    TP: torch.Tensor, FP: torch.Tensor, FN: torch.Tensor, smooth: float = 1e-7
) -> float:
    """
    Compute mean Intersection over Union (mIoU) across classes.

    Args:
        TP (torch.Tensor): True positives per class.
        FP (torch.Tensor): False positives per class.
        FN (torch.Tensor): False negatives per class.
        smooth (float, optional): Smoothing constant.
        start_idx (int, optional): Class index to start from.

    Returns:
        float: Mean IoU score.
    """
    iou = TP / (TP + FP + FN + smooth)
    return iou.mean().item()


def compute_kappa(cm: torch.Tensor, smooth: float = 1e-7) -> float:
    """
    Compute Cohen's Kappa coefficient.

    Args:
        cm (torch.Tensor): Confusion matrix of shape (num_classes, num_classes).
        smooth (float, optional): Smoothing constant.

    Returns:
        float: Kappa score.
    """
    total = cm.sum()
    po = torch.trace(cm) / (total + smooth)
    pe = (cm.sum(dim=0) * cm.sum(dim=1)).sum() / (total**2 + smooth)
    return ((po - pe) / (1 - pe + smooth)).item()


class VectorizedMetricCalculator:
    def __init__(self, num_classes, metrics_list=None, smooth=1e-7, device="cuda"):
        """
        Efficient metric computation for segmentation tasks using vectorized operations.

        Args:
            num_classes (int): Number of segmentation classes.
            metrics_list (list): List of metrics to compute (default: all).
            smooth (float): Smoothing constant to avoid division by zero.
            device (str): Device to perform calculations ("cuda" or "cpu").
        """
        self.num_classes = num_classes
        self.smooth = smooth
        self.device = device
        self.metrics_dict = (
            metrics_list
            if metrics_list
            else [
                "pixel_accuracy",
                "average_accuracy",
                "dice_coefficient",
                "kappa",
                "precision",
                "recall",
                "f1_score",
            ]
        )
        self.reset()

    def reset(self):
        """Reset all accumulators."""
        self.total_pixels = 0
        self.intersections = torch.zeros(self.num_classes, device=self.device)
        self.unions = torch.zeros(self.num_classes, device=self.device)
        self.confusion_matrix = torch.zeros(
            (self.num_classes, self.num_classes), device=self.device
        )

    @torch.no_grad()
    def update(self, batch_labels, batch_preds):
        """Update internal stats using a new batch of labels and predictions."""
        batch_labels = batch_labels.to(self.device)
        batch_preds = batch_preds.to(self.device)

        # Handle one-hot vs encoded ground truth
        if batch_labels.dim() == 3:  # [B, H, W]
            gt_encoded = batch_labels.long()
            gt_one_hot = (
                F.one_hot(gt_encoded, self.num_classes).permute(0, 3, 1, 2).float()
            )
        else:  # [B, C, H, W]
            gt_one_hot = batch_labels.float()
            gt_encoded = torch.argmax(batch_labels, dim=1)

        # Predictions: [B, H, W]
        if self.num_classes > 1:
            probs = F.softmax(batch_preds.float(), dim=1)
            preds = torch.argmax(probs, dim=1)
        else:
            probs = torch.sigmoid(batch_preds.float())
            preds = (probs > 0.5).long().squeeze(1)

        # Dice coefficient (soft)
        intersection = (gt_one_hot * probs).sum(dim=(0, 2, 3))
        union = gt_one_hot.sum(dim=(0, 2, 3)) + probs.sum(dim=(0, 2, 3))
        self.intersections += intersection
        self.unions += union

        # Confusion matrix (vectorized)
        flat_preds = preds.view(-1)
        flat_labels = gt_encoded.view(-1)
        self.total_pixels += flat_labels.numel()
        cm = compute_confusion_matrix(flat_labels, flat_preds, self.num_classes)
        self.confusion_matrix += cm

    def compute_metrics(self):
        cm = self.confusion_matrix
        TP, FP, FN, _ = compute_basic_stats(cm)

        results = {}
        if "pixel_accuracy" in self.metrics_dict:
            results["pixel_accuracy"] = compute_pixel_accuracy(TP, self.total_pixels)

        if "average_accuracy" in self.metrics_dict:
            results["average_accuracy"] = compute_average_accuracy(TP, FN, self.smooth)

        if "dice_coefficient" in self.metrics_dict:
            results["dice_coefficient"] = compute_dice(TP, FP, FN, self.smooth)

        if "miou" in self.metrics_dict:
            results["miou"] = compute_miou(TP, FP, FN, self.smooth)

        if "kappa" in self.metrics_dict:
            results["kappa"] = compute_kappa(cm, self.smooth)

        return results


class VectorizedMetricCalculatorPixelWise:
    def __init__(
        self,
        num_classes,
        metrics_list=None,
        smooth=1e-7,
        device="cuda",
        ignore_background=False,
    ):
        self.num_classes = num_classes
        self.smooth = smooth
        self.device = device
        self.metrics_dict = (
            metrics_list
            if metrics_list
            else [
                "average_accuracy",
                "pixel_accuracy",
                "dice_coefficient",
                "iou",
                "kappa",
            ]
        )
        self.ignore_background = ignore_background
        self.reset()

    def reset(self):
        self.total_pixels = 0
        self.confusion_matrix = torch.zeros(
            (self.num_classes, self.num_classes), device=self.device
        )

    @torch.no_grad()
    def update(self, batch_labels, batch_preds):
        batch_labels = batch_labels.to(self.device).long()
        batch_preds = batch_preds.to(self.device)

        batch_preds = torch.argmax(
            batch_preds, dim=1
        )  # Convert logits to class indices

        if self.ignore_background:
            valid_mask = batch_labels != -1
            batch_labels = batch_labels[valid_mask]
            batch_preds = batch_preds[valid_mask]

        self.total_pixels += batch_labels.numel()

        # Compute the confusion matrix using vectorized bincount
        cm = compute_confusion_matrix(batch_labels, batch_preds, self.num_classes)

        # Update the confusion matrix
        self.confusion_matrix += cm

    def compute_metrics(self):
        cm = self.confusion_matrix
        TP, FP, FN, _ = compute_basic_stats(cm)

        results = {}
        if "pixel_accuracy" in self.metrics_dict:
            results["pixel_accuracy"] = round(
                compute_pixel_accuracy(TP, self.total_pixels), 3
            )

        if "average_accuracy" in self.metrics_dict:
            results["average_accuracy"] = round(
                compute_average_accuracy(TP, FN, self.smooth), 3
            )

        if "dice_coefficient" in self.metrics_dict:
            results["dice_coefficient"] = round(
                compute_dice(TP, FP, FN, self.smooth), 3
            )

        if "miou" in self.metrics_dict:
            results["miou"] = round(compute_miou(TP, FP, FN, self.smooth), 3)

        if "kappa" in self.metrics_dict:
            results["kappa"] = round(compute_kappa(cm, self.smooth), 3)

        return results
