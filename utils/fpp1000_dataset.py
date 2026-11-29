import pathlib

import h5py
import numpy as np
import torch
import torch.utils.data as data
import torchvision.transforms.v2.functional as tvf


class fpp1000_single_phase_dataset(data.Dataset):
    def __init__(
        self,
        fringe_dir: pathlib.Path = pathlib.Path(
            "/mnt/DATA/EE23B054/BTP/fpp/data/fpp1000/Input of CNN2(fringe images of 1000 scenes)"
        ),
        depth_dir: pathlib.Path = pathlib.Path(
            "/mnt/DATA/EE23B054/BTP/fpp/data/fpp1000/Output of CNN2"
        ),
    ):
        self.fringes = [file.absolute() for file in fringe_dir.glob("*.mat")]
        self.depths = [file.absolute() for file in depth_dir.glob("*.mat")]

        self.fringes.sort()
        self.depths.sort()

        print("=" * 30)
        print("FPP1000 Dataset")
        print("=" * 30)
        print(f"total images : {len(self.depths)}")

    def __len__(self):
        return len(self.depths)

    def __getitem__(self, index: int):
        fringe = np.array(h5py.File(self.fringes[index])["LeftImage"])
        depth = np.array(h5py.File(self.depths[index])["Order"])

        fringe_tensor = (
            torch.from_numpy(fringe)
            .to(dtype=torch.float32)
            .unsqueeze(-1)
            .permute(dims=(2, 0, 1))
        )
        depth_tensor = (
            torch.from_numpy(depth)
            .to(dtype=torch.float32)
            .unsqueeze(-1)
            .permute(dims=(2, 0, 1))
        )

        valid_mask = depth_tensor > 0.0

        fringe_max = fringe_tensor.max()
        fringe_min = fringe_tensor.min()
        fringe_tensor = (fringe_tensor - fringe_min) / (fringe_max - fringe_min + 1e-9)

        d_max = depth_tensor.max()
        d_min = depth_tensor.min()
        depth_tensor = (depth_tensor - d_min) / (d_max - d_min + 1e-9)

        return fringe_tensor, depth_tensor, d_min, d_max, valid_mask
