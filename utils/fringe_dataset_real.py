import logging
import pathlib
from typing import Literal, cast

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.utils.data as tdata
import zarr

logger = logging.getLogger(__name__)


def normalise_min_max(array: np.ndarray, array_min: np.ndarray, array_max: np.ndarray):
    return (array - array_min) / (array_max - array_min)


def normalise_zscore(array: np.ndarray, array_mean: np.ndarray, array_std: np.ndarray):
    return (array - array_mean) / (array_std + np.finfo(array.dtype).eps)


class fringe_dataset(tdata.Dataset):
    def __init__(
        self,
        root: pathlib.Path,
        images_store_name: str = "images",
        depths_store_name: str = "depths",
        masks_store_name: str = "masks",
        d_min_store_name: str = "depths_min",
        d_max_store_name: str = "depths_max",
        d_mean_store_name: str = "depths_mean",
        d_std_store_name: str = "depths_std",
        mode: str = "train",
        return_type: Literal["ndarray", "tensor"] = "ndarray",
        normalise_type: Literal["zscore", "minmax"] = "minmax",
    ):
        self.root = root
        self.mode = mode
        self.images_store_name = images_store_name
        self.depths_store_name = depths_store_name
        self.masks_store_name = masks_store_name
        self.d_min_store_name = d_min_store_name
        self.d_max_store_name = d_max_store_name
        self.d_mean_store_name = d_mean_store_name
        self.d_std_store_name = d_std_store_name
        self.normalise_type = normalise_type
        self.return_type = return_type

        temp_store = cast(zarr.Group, zarr.open(store=str(self.root), mode="r"))
        temp_group = temp_store[self.mode]

        self.dataset_length = temp_group[self.images_store_name].shape[0]

        # set the normalising function
        self.normalise_functor = lambda _depth, _index: normalise_min_max(
            _depth,
            self.d_min[_index],
            self.d_max[_index],
        )
        if normalise_type == "zscore":
            self.normalise_functor = lambda _depth, _index: normalise_zscore(
                _depth,
                self.d_mean[_index],
                self.d_std[_index],
            )

        logger.info(f"=----- fringe dataset -----=")
        logger.info(f"storage           := zarr {zarr.__version__}")
        logger.info(f"mode              := {mode}")
        logger.info(f"images_shape      := {temp_group[self.images_store_name].shape}")
        logger.info(f"depths_shape      := {temp_group[self.depths_store_name].shape}")
        logger.info(f"normalise_type    := {self.normalise_type}")
        logger.info(f"return_type       := {self.return_type}")
        logger.info(f"=---------------------------=")

        del temp_group
        del temp_store

        self.is_initialized = False

    def _init_zarr_workers(self):
        if not self.is_initialized:
            self.store = zarr.open(store=str(self.root), mode="r")
            self.group = self.store[self.mode]

            self.images = self.group[self.images_store_name]
            self.depths = self.group[self.depths_store_name]
            self.masks = self.group[self.masks_store_name]
            self.d_min = self.group[self.d_min_store_name]
            self.d_max = self.group[self.d_max_store_name]
            self.d_mean = self.group[self.d_mean_store_name]
            self.d_std = self.group[self.d_std_store_name]

            self.is_initialized = True

    def __len__(self):
        return self.dataset_length

    def __getitem__(self, index: int):
        self._init_zarr_workers()

        image: np.ndarray = self.images[index]
        depth: np.ndarray = self.depths[index]

        d_min: np.ndarray = self.d_min[index]
        d_max: np.ndarray = self.d_max[index]
        d_mean: np.ndarray = self.d_mean[index]
        d_std: np.ndarray = self.d_std[index]

        mask: np.ndarray = (depth < d_max).astype(np.float32)

        depth = self.normalise_functor(depth, index)

        return {
            "image": torch.from_numpy(image).to(torch.float32)[0].unsqueeze(0),
            "depth": torch.from_numpy(depth).unsqueeze(0).to(torch.float32),
            "mask": torch.from_numpy(mask).unsqueeze(0).to(torch.float32),
            "d_min": torch.from_numpy(d_min).to(torch.float32),
            "d_max": torch.from_numpy(d_max).to(torch.float32),
            "d_mean": torch.from_numpy(d_mean).to(torch.float32),
            "d_std": torch.from_numpy(d_std).to(torch.float32),
        }


if __name__ == "__main__":
    dataset = fringe_dataset(
        root=pathlib.Path("./data/real_fringe_dataset_zarr"), mode="test"
    )

    sample = dataset[0]

    plt.figure(figsize=(12, 4))

    plt.subplot(1, 3, 1)
    plt.imshow(sample["image"].permute(1, 2, 0).squeeze(), cmap="gray")
    plt.title("Image")

    plt.subplot(1, 3, 2)
    plt.imshow(sample["depth"].permute(1, 2, 0).squeeze())
    plt.title("Depth")

    plt.subplot(1, 3, 3)
    plt.imshow(sample["mask"].permute(1, 2, 0).squeeze(), cmap="gray")
    plt.title("Mask")

    plt.tight_layout()
    plt.savefig("mask.png")
