import argparse
import datetime
import logging
import os
import pathlib
from dataclasses import dataclass, field
from typing import List

import numpy as np
import tifffile
import zarr

logger = logging.getLogger(__name__)


@dataclass
class to_zarr_args:
    fringe_dataset_root: pathlib.Path
    output_dataset_root: pathlib.Path
    eps: float
    chunk_size: int = 4
    modes: List[str] = field(default_factory=lambda: ["train", "test", "val"])
    images_dir_name: str = "images"
    depths_dir_name: str = "depths"
    log_root: pathlib.Path = pathlib.Path("./logs")


def main(args: to_zarr_args):
    if not args.log_root.exists():
        os.makedirs(args.log_root)

    log_file = args.log_root / (
        datetime.date.today().strftime("%d_%m_%y") + "_to_zarr.log"
    )
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(filename=log_file, mode="w"),
            logging.StreamHandler(),
        ],
    )
    main_group = zarr.create_group(store=args.output_dataset_root, overwrite=True)

    for mode in args.modes:
        mode_group = main_group.create_group(name=mode)
        subroot_dir = args.fringe_dataset_root / pathlib.Path(mode)
        images_paths = []
        depths_paths = []
        images = []
        depths = []
        depths_min = []
        depths_max = []
        depths_mean = []
        depths_std = []

        n_objects = 0

        logger.info(f"searching in subroot_dir = {subroot_dir}")

        for object_name in subroot_dir.glob("*"):
            # check if it is directory
            if not object_name.is_dir():
                logger.warning(f"skipping {object_name}, it is not a directory")

            # make the image directory path & depth directory path
            image_path = object_name / pathlib.Path(args.images_dir_name)
            if not image_path.is_dir():
                logger.warning(f"skipping {image_path}, it is not a directory")
            logger.info(f"image_path extracted := {image_path}")

            depth_path = object_name / pathlib.Path(args.depths_dir_name)
            if not depth_path.is_dir():
                logger.warning(f"skipping {image_path}, it is not a directory")
            logger.info(f"depth_path extracted := {depth_path}")

            # depth_X_0.npy
            for depth_npy_file in depth_path.rglob("*.npy"):
                if not depth_npy_file.is_file():
                    logger.warning(f"skipping {depth_npy_file}, it is not a file")
                if depth_npy_file.suffix != ".npy":
                    logger.error(
                        f"skipping {depth_npy_file}, it is not a valid numpy file"
                    )

                # extracts X_0 from this name
                stripped_path = str(depth_npy_file.name)[6:][:-4]

                logger.info(f"depth_npy_file = {depth_npy_file}")
                logger.info(f"stripped_path = {stripped_path}")

                # make the image path
                image_dir = image_path / pathlib.Path(stripped_path)
                if not image_dir.exists():
                    logger.warning(f"{image_dir} doesn't exist")
                    continue

                # get the image tiff files
                image_tiff_files = sorted(list(image_dir.rglob("*.tif")))
                images_paths.append(image_tiff_files)
                depths_paths.append(depth_npy_file)

                logger.info(f"image_dir = {image_dir}")
                logger.info(f"image_tiff_files = {image_tiff_files}")

                # stack the images & load depth
                image: np.ndarray = np.stack(
                    [
                        tifffile.imread(image_tiff_file)
                        for image_tiff_file in image_tiff_files
                    ]
                )
                depth: np.ndarray = np.load(depth_npy_file).astype(np.float32)

                depth_min = depth.min().item()
                depth_max = depth.max().item()
                depth_mean = depth.mean().item()
                depth_std = depth.std().item()

                logger.info(f"image (shape & dtype) := {image.shape}, {image.dtype}")
                logger.info(f"depth (shape & dtype) := {depth.shape}, {depth.dtype}")
                logger.info(f"depth_min     := {depth_min}")
                logger.info(f"depth_max     := {depth_max}")
                logger.info(f"depth_mean    := {depth_mean}")
                logger.info(f"depth_std     := {depth_std}")

                images.append(image)
                depths.append(depth)
                depths_min.append(depth_min)
                depths_max.append(depth_max)
                depths_mean.append(depth_mean)
                depths_std.append(depth_std)

            n_objects += 1
            logger.info("-" * 30)
            logger.info("=------ Phase Shifted Dataset ------=")
            logger.info("-" * 30)
            logger.info(f"total images: {len(images_paths)}")
            logger.info(f"total depths: {len(depths_paths)}")
            logger.info(f"total objects: {n_objects}")
            logger.info(f"number of phases per image: {len(images_paths[0])}")

        images_np = np.array(images, dtype=np.float32)
        depths_np = np.array(depths, dtype=np.float32)
        depths_min_np = np.array(depths_min, dtype=np.float32)
        depths_max_np = np.array(depths_max, dtype=np.float32)
        depths_mean_np = np.array(depths_mean, dtype=np.float32)
        depths_std_np = np.array(depths_std, dtype=np.float32)

        n_samples, n_phases, h, w = images_np.shape

        images_zarr = mode_group.create_array(
            name=args.images_dir_name,
            shape=images_np.shape,
            dtype=np.float32,
            chunks=(args.chunk_size, n_phases, h, w),
        )
        images_zarr[:] = images_np

        depths_zarr = mode_group.create_array(
            name=args.depths_dir_name,
            shape=depths_np.shape,
            dtype=np.float32,
            chunks=(args.chunk_size, h, w),
        )
        depths_zarr[:] = depths_np

        depths_min_zarr = mode_group.create_array(
            name=args.depths_dir_name + "_min",
            shape=depths_min_np.shape,
            dtype=np.float32,
            chunks=(args.chunk_size,),
        )
        depths_min_zarr[:] = depths_min_np

        depths_max_zarr = mode_group.create_array(
            name=args.depths_dir_name + "_max",
            shape=depths_max_np.shape,
            dtype=np.float32,
            chunks=(args.chunk_size,),
        )
        depths_max_zarr[:] = depths_max_np

        depths_mean_zarr = mode_group.create_array(
            name=args.depths_dir_name + "_mean",
            shape=depths_mean_np.shape,
            dtype=np.float32,
            chunks=(args.chunk_size,),
        )
        depths_mean_zarr[:] = depths_mean_np

        depths_std_zarr = mode_group.create_array(
            name=args.depths_dir_name + "_std",
            shape=depths_std_np.shape,
            dtype=np.float32,
            chunks=(args.chunk_size,),
        )
        depths_std_zarr[:] = depths_std_np


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--fringe_dataset_root",
        default="data/phase_data",
        type=str,
        required=False,
    )
    parser.add_argument(
        "--output_dataset_root",
        default="data/fringe_dataset_zarr",
        type=str,
        required=False,
    )

    parser = parser.parse_args()

    args = to_zarr_args(
        fringe_dataset_root=parser.fringe_dataset_root,
        output_dataset_root=parser.output_dataset_root,
        eps=np.finfo("float32").eps,
    )

    main(args)
