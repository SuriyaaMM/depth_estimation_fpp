import pathlib

import numpy as np
import torch
import torch.utils.data as data
import torchvision.transforms.v2.functional as tvf


class sido_single_phase_dataset(data.Dataset):
    def __init__(
        self,
        fringe_file: pathlib.Path = pathlib.Path(
            "/mnt/DATA/EE23B054/BTP/fpp/data/SIDO_3Dreconstruction/data_npy/f1_80.npy"
        ),
        depth_file: pathlib.Path = pathlib.Path(
            "/mnt/DATA/EE23B054/BTP/fpp/data/SIDO_3Dreconstruction/data_npy/Z.npy"
        ),
        fo_file: pathlib.Path = pathlib.Path(
            "/mnt/DATA/EE23B054/BTP/fpp/data/SIDO_3Dreconstruction/data_npy/FO.npy"
        ),
    ):
        self.fringes: np.ndarray = np.load(fringe_file)
        self.depths: np.ndarray = np.load(depth_file)
        self.fo: np.ndarray = np.load(fo_file)

        print("=" * 30)
        print("SIDO 3D Dataset")
        print("=" * 30)
        print(f"total images : {self.depths.shape[0]}")

    def __len__(self):
        return self.fringes.shape[0]

    def __getitem__(self, index: int):
        fringe = self.fringes[index]
        depth = self.depths[index]
        fo = self.fo[index]

        fringe_tensor = (
            torch.from_numpy(fringe).to(dtype=torch.float32).permute(dims=(2, 0, 1))
        )
        depth_tensor = (
            torch.from_numpy(depth).to(dtype=torch.float32).permute(dims=(2, 0, 1))
        )

        fo_tensor = (
            torch.from_numpy(fo).to(dtype=torch.float32).permute(dims=(2, 0, 1))[0:1]
        )

        valid_shadow = 1.0 - fo_tensor
        valid_wall = (depth_tensor > 0.0).to(dtype=torch.float32)
        valid_mask = valid_shadow * valid_wall

        fringe_max = fringe_tensor.max()
        fringe_min = fringe_tensor.min()
        fringe_tensor = (fringe_tensor - fringe_min) / (fringe_max - fringe_min + 1e-9)

        d_max = depth_tensor.max()
        d_min = depth_tensor.min()
        depth_tensor = (depth_tensor - d_min) / (d_max - d_min + 1e-9)

        return fringe_tensor, depth_tensor, d_min, d_max, valid_mask
