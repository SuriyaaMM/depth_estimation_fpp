import argparse
import datetime
import logging
import os
import pathlib
from dataclasses import dataclass, field
from typing import List

import numpy as np
import OpenEXR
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
    images_dir_name: str = "images1"
    depths_dir_name: str = "depths1"
    masks_dir_name: str = "masks1"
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

        if not subroot_dir.exists():
            continue

        logger.info(f"searching in subroot_dir = {subroot_dir}")

        # 1. Initialize Zarr arrays with 0 length along the batch dimension
        # Assuming fixed spatial dimensions of 640x640 and 4 phases
        H, W, PHASES = 640, 640, 4

        images_zarr = mode_group.create_array(
            name=args.images_dir_name,
            shape=(0, PHASES, H, W),
            dtype=np.float32,
            chunks=(args.chunk_size, PHASES, H, W),
        )
        depths_zarr = mode_group.create_array(
            name=args.depths_dir_name,
            shape=(0, H, W),
            dtype=np.float32,
            chunks=(args.chunk_size, H, W),
        )
        masks_zarr = mode_group.create_array(
            name=args.masks_dir_name,
            shape=(0, H, W),
            dtype=np.float32,
            chunks=(args.chunk_size, H, W),
        )

        depths_min_zarr = mode_group.create_array(
            name=args.depths_dir_name + "_min",
            shape=(0,),
            dtype=np.float32,
            chunks=(args.chunk_size,),
        )
        depths_max_zarr = mode_group.create_array(
            name=args.depths_dir_name + "_max",
            shape=(0,),
            dtype=np.float32,
            chunks=(args.chunk_size,),
        )
        depths_mean_zarr = mode_group.create_array(
            name=args.depths_dir_name + "_mean",
            shape=(0,),
            dtype=np.float32,
            chunks=(args.chunk_size,),
        )
        depths_std_zarr = mode_group.create_array(
            name=args.depths_dir_name + "_std",
            shape=(0,),
            dtype=np.float32,
            chunks=(args.chunk_size,),
        )

        n_objects = 0
        total_samples = 0

        for object_name in subroot_dir.glob("*"):
            if not object_name.is_dir():
                logger.warning(f"skipping {object_name}, it is not a directory")
                continue

            images_path = object_name / pathlib.Path(args.images_dir_name)
            depths_path = object_name / pathlib.Path(args.depths_dir_name)
            masks_path = object_name / pathlib.Path(args.masks_dir_name)

            if not (
                images_path.is_dir() and depths_path.is_dir() and masks_path.is_dir()
            ):
                logger.warning(
                    f"skipping {object_name}, missing required subdirectories"
                )
                continue

            image_paths = sorted([image for image in images_path.rglob("*.tiff")])
            depth_paths = sorted([depth for depth in depths_path.rglob("*.exr")])
            mask_paths = sorted([mask for mask in masks_path.rglob("*.exr")])

            count_images = len(image_paths)
            count_depths = len(depth_paths)
            count_masks = len(mask_paths)

            if count_depths != count_masks or count_images != 4 * count_depths:
                logging.warning(
                    f"for {object_name} counts aren't equal (img:{count_images}, depth:{count_depths}, mask:{count_masks}). Skipping."
                )
                continue

            # Accumulators for the current object ONLY
            obj_images, obj_depths, obj_masks = [], [], []
            obj_d_min, obj_d_max, obj_d_mean, obj_d_std = [], [], [], []

            j = 0
            for i in range(count_depths):
                image_path_0, image_path_1, image_path_2, image_path_3 = image_paths[
                    j : j + 4
                ]
                depth_path = depth_paths[i]
                mask_path = mask_paths[i]

                image = np.vstack(
                    [
                        np.asarray(tifffile.imread(image_path_0)).astype(np.float32)[
                            np.newaxis, :
                        ],
                        np.asarray(tifffile.imread(image_path_1)).astype(np.float32)[
                            np.newaxis, :
                        ],
                        np.asarray(tifffile.imread(image_path_2)).astype(np.float32)[
                            np.newaxis, :
                        ],
                        np.asarray(tifffile.imread(image_path_3)).astype(np.float32)[
                            np.newaxis, :
                        ],
                    ]
                )

                with OpenEXR.File(str(depth_path.absolute())) as depth_file_handle:
                    depth = np.asarray(
                        depth_file_handle.channels()["Depth.V"].pixels
                    ).astype(np.float32)
                with OpenEXR.File(str(mask_path.absolute())) as mask_file_handle:
                    mask = np.asarray(
                        mask_file_handle.channels()["Mask.V"].pixels
                    ).astype(np.float32)

                # Assuming OpenEXR returns flattened arrays, reshape them to H, W
                # Remove this if your EXR reading logic already outputs 2D arrays
                if depth.ndim == 1:
                    depth = depth.reshape(H, W)
                    mask = mask.reshape(H, W)

                obj_images.append(image)
                obj_depths.append(depth)
                obj_masks.append(mask)
                obj_d_min.append(depth.min().item())
                obj_d_max.append(depth.max().item())
                obj_d_mean.append(depth.mean().item())
                obj_d_std.append(depth.std().item())

                j += 4

            # 2. Append the current object's batch directly to disk
            if obj_images:
                images_zarr.append(np.array(obj_images, dtype=np.float32))
                depths_zarr.append(np.array(obj_depths, dtype=np.float32))
                masks_zarr.append(np.array(obj_masks, dtype=np.float32))
                depths_min_zarr.append(np.array(obj_d_min, dtype=np.float32))
                depths_max_zarr.append(np.array(obj_d_max, dtype=np.float32))
                depths_mean_zarr.append(np.array(obj_d_mean, dtype=np.float32))
                depths_std_zarr.append(np.array(obj_d_std, dtype=np.float32))

            total_samples += len(obj_depths)
            n_objects += 1

            logger.info(
                f"Processed object {n_objects}: {object_name.name} ({len(obj_depths)} samples)"
            )

        logger.info("-" * 30)
        logger.info(f"=------ {mode} Split Complete ------=")
        logger.info(f"total objects written: {n_objects}")
        logger.info(f"total samples written: {total_samples}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--fringe_dataset_root",
        default="data/fringe_dataset_blender_emulation_added_noisy_environment",
        type=str,
    )
    parser.add_argument(
        "--output_dataset_root",
        default="data/fringe_dataset_blender_emulation_added_noisy_environment_zarr",
        type=str,
    )
    parser = parser.parse_args()

    args = to_zarr_args(
        fringe_dataset_root=pathlib.Path(parser.fringe_dataset_root),
        output_dataset_root=pathlib.Path(parser.output_dataset_root),
        eps=np.finfo("float32").eps,
    )
    main(args)
