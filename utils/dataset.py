import pathlib

import h5py
import numpy as np
import torch
import torch.utils.data as data
from fringe_dataset import fringe_dataset  # your existing zarr dataset


class FPP1000Dataset(data.Dataset):
    def __init__(self, fringe_dir: pathlib.Path, depth_dir: pathlib.Path):
        self.fringes = sorted([file.absolute() for file in fringe_dir.glob("*.mat")])
        self.depths = sorted([file.absolute() for file in depth_dir.glob("*.mat")])
        print(f"[FPP1000] Initialized with {len(self.depths)} images")

    def __len__(self):
        return len(self.depths)

    def __getitem__(self, index: int):
        fringe = np.array(h5py.File(self.fringes[index])["LeftImage"])
        depth = np.array(h5py.File(self.depths[index])["Order"])

        fringe_tensor = (
            torch.from_numpy(fringe)
            .to(dtype=torch.float32)
            .unsqueeze(-1)
            .permute(2, 0, 1)
        )
        depth_tensor = (
            torch.from_numpy(depth)
            .to(dtype=torch.float32)
            .unsqueeze(-1)
            .permute(2, 0, 1)
        )

        valid_mask = (depth_tensor > 0.0).to(torch.float32)

        fringe_max = fringe_tensor.max()
        fringe_min = fringe_tensor.min()
        fringe_tensor = (fringe_tensor - fringe_min) / (fringe_max - fringe_min + 1e-9)

        d_max = depth_tensor.max()
        d_min = depth_tensor.min()
        depth_tensor = (depth_tensor - d_min) / (d_max - d_min + 1e-9)

        # Standardized dictionary output for the trainer
        return {
            "image": fringe_tensor,
            "depth": depth_tensor,
            "mask": valid_mask,
            "d_min": torch.tensor(d_min, dtype=torch.float32),
            "d_max": torch.tensor(d_max, dtype=torch.float32),
        }


class SIDODataset(data.Dataset):
    def __init__(
        self, fringe_file: pathlib.Path, depth_file: pathlib.Path, fo_file: pathlib.Path
    ):
        self.fringes = np.load(fringe_file)
        self.depths = np.load(depth_file)
        self.fo = np.load(fo_file)
        print(f"[SIDO] Initialized with {self.depths.shape[0]} images")

    def __len__(self):
        return self.fringes.shape[0]

    def __getitem__(self, index: int):
        fringe_tensor = (
            torch.from_numpy(self.fringes[index])
            .to(dtype=torch.float32)
            .permute(2, 0, 1)
        )
        depth_tensor = (
            torch.from_numpy(self.depths[index])
            .to(dtype=torch.float32)
            .permute(2, 0, 1)
        )
        fo_tensor = (
            torch.from_numpy(self.fo[index])
            .to(dtype=torch.float32)
            .permute(2, 0, 1)[0:1]
        )

        valid_shadow = 1.0 - fo_tensor
        valid_wall = (depth_tensor > 0.0).to(torch.float32)
        valid_mask = valid_shadow * valid_wall

        fringe_max = fringe_tensor.max()
        fringe_min = fringe_tensor.min()
        fringe_tensor = (fringe_tensor - fringe_min) / (fringe_max - fringe_min + 1e-9)

        d_max = depth_tensor.max()
        d_min = depth_tensor.min()
        depth_tensor = (depth_tensor - d_min) / (d_max - d_min + 1e-9)

        # Standardized dictionary output for the trainer
        return {
            "image": fringe_tensor,
            "depth": depth_tensor,
            "mask": valid_mask,
            "d_min": torch.tensor(d_min, dtype=torch.float32),
            "d_max": torch.tensor(d_max, dtype=torch.float32),
        }
