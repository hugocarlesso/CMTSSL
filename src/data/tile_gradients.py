import os
import json
from pathlib import Path
import torch
import time
from typing import Dict, List
from torch.utils.data import DataLoader
from data.get import get_dataset
import logging

logger = logging.getLogger(__name__)


def precompute_gradients_batched(
    config,
    batch_size: int = 64,
    num_workers: int = 4,
    split: str = "train",
    device: torch.device = None,
    return_records: bool = False,
):
    """
    Precompute gradient stats for every tile in `split` using PreSavedTilesDataset.

    Saves a JSON list of {"path": rel_path, "mean":…, "max":…, "std":…, "rms":…}
    to {path_data_folder}/tile_gradient_features_{split}_{tile_size}_{stride}.json
    """

    device = device or (
        torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    )
    ds = get_dataset(config=config, split=split, with_path=True, pretraining=True)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )
    root = Path(config.path_to_data).resolve()

    # 3) fonction de gradient (Sobel/Schar batched 3D: x,y + diff canal)
    def compute_gradient_batched(tiles: torch.Tensor):
        import torch.nn.functional as F

        schar_x = torch.tensor(
            [[-3, 0, 3], [-10, 0, 10], [-3, 0, 3]], dtype=torch.float32, device=device
        ).view(1, 1, 3, 3)
        schar_y = torch.tensor(
            [[-3, -10, -3], [0, 0, 0], [3, 10, 3]], dtype=torch.float32, device=device
        ).view(1, 1, 3, 3)

        B, C, H, W = tiles.shape
        gx = F.conv2d(tiles.view(-1, 1, H, W), schar_x, padding=1).view(B, C, H, W)
        gy = F.conv2d(tiles.view(-1, 1, H, W), schar_y, padding=1).view(B, C, H, W)
        gz = torch.diff(tiles, dim=1, prepend=tiles[:, :1])

        mag = torch.sqrt(gx * gx + gy * gy + gz * gz)
        return (
            mag.mean(dim=(1, 2, 3)),
            mag.amax(dim=(1, 2, 3)),
            mag.std(dim=(1, 2, 3)),
            torch.sqrt((mag**2).mean(dim=(1, 2, 3))),
        )

    records: List[Dict] = []
    t0 = time.time()

    with torch.no_grad():
        for idx0, (batch_tiles, _, batch_paths) in enumerate(loader):
            batch_tiles = batch_tiles.to(device, non_blocking=True)

            mean_g, max_g, std_g, rms_g = compute_gradient_batched(batch_tiles)

            # convert to CPU scalars
            mean_g = mean_g.cpu().tolist()
            max_g = max_g.cpu().tolist()
            std_g = std_g.cpu().tolist()
            rms_g = rms_g.cpu().tolist()

            # batch_paths est une liste de str (collate default)
            for p, m, M, s, r in zip(batch_paths, mean_g, max_g, std_g, rms_g):
                if config.dataset == "hypso":
                    p = str(Path(p).resolve().relative_to(root).as_posix())
                records.append(
                    {
                        "path": p,
                        "mean": float(m),
                        "max": float(M),
                        "std": float(s),
                        "rms": float(r),
                    }
                )

            if (idx0 + 1) * batch_size % 1000 < batch_size:
                elapsed = time.time() - t0
                print(
                    f"[{split}] processed {min((idx0 + 1) * batch_size, len(ds))}/{len(ds)} in {elapsed:.1f}s"
                )
    if not os.path.exists(config.path_stats):
        os.makedirs(config.path_stats)
    out_file = os.path.join(
        config.path_stats,
        f"tile_gradient_features_{split}_{config.tile_size}.json",
    )
    with open(out_file, "w") as f:
        json.dump(records, f, indent=2)

    print("Saved gradient features →", out_file)

    return records if return_records else None


if __name__ == "__main__":
    from configs.config_pretraining import Config

    config = Config()

    precompute_gradients_batched(
        config=config,
        split="train",
    )
    print("Done.")
