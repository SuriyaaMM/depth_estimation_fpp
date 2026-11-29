import argparse
import datetime
import logging
import os
import pathlib
from dataclasses import dataclass

import cv2
import numpy as np
import zarr

# Enable OpenEXR support in OpenCV
os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"

logger = logging.getLogger(__name__)


@dataclass
class real_data_to_zarr_args:
    real_dataset_root: pathlib.Path
    output_dataset_root: pathlib.Path
    chunk_size: int = 4
    images_dir_name: str = "images1"
    depths_dir_name: str = "depths1"
    phases_per_sample: int = 4
    log_root: pathlib.Path = pathlib.Path("./logs")


def main(args: real_data_to_zarr_args):
    if not args.log_root.exists():
        os.makedirs(args.log_root)

    log_file = args.log_root / (
        datetime.date.today().strftime("%d_%m_%y") + "_real_to_zarr.log"
    )
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(filename=log_file, mode="w"),
            logging.StreamHandler(),
        ],
    )

    # Create Zarr store (putting everything in 'test' mode group since it's real inference data)
    main_group = zarr.create_group(store=args.output_dataset_root, overwrite=True)
    mode_group = main_group.create_group(name="test")

    images = []
    depths = []
    depths_min = []
    depths_max = []
    depths_mean = []
    depths_std = []

    n_objects = 0

    logger.info(f"Searching in root_dir = {args.real_dataset_root}")

    # Iterate over objects (adiyogi, bowl, cylinder, etc.)
    for object_dir in args.real_dataset_root.glob("*"):
        if not object_dir.is_dir():
            continue

        image_path = object_dir / args.images_dir_name
        depth_path = object_dir / args.depths_dir_name

        if not image_path.exists() or not depth_path.exists():
            logger.warning(
                f"Skipping {object_dir.name}, missing {args.images_dir_name} or {args.depths_dir_name}"
            )
            continue

        img_files = sorted(list(image_path.glob("*.tiff")))

        if len(img_files) % args.phases_per_sample != 0:
            logger.warning(
                f"Object {object_dir.name} has {len(img_files)} images, which is not a multiple of {args.phases_per_sample}."
            )

        # Group images by phases_per_sample (4)
        for i in range(0, len(img_files), args.phases_per_sample):
            chunk_files = img_files[i : i + args.phases_per_sample]

            if len(chunk_files) < args.phases_per_sample:
                continue

            # 1. Read and stack the 4 phase images
            phase_images = []
            for img_file in chunk_files:
                img = cv2.imread(str(img_file), cv2.IMREAD_GRAYSCALE)
                img = img.astype(np.float32) / 255.0
                phase_images.append(img)

            img_stack = np.stack(phase_images, axis=0)  # Shape: (4, H, W)

            # 2. Map to the corresponding depth file using the first image in the chunk
            first_img_file = chunk_files[0]
            num_str = first_img_file.name.replace("deformed_", "").replace(".tiff", "")
            depth_file = depth_path / f"depth_{num_str}.exr"

            if not depth_file.exists():
                logger.warning(f"Missing matching depth file for {first_img_file}")
                continue

            # 3. Read Depth EXR
            depth = cv2.imread(
                str(depth_file), cv2.IMREAD_ANYCOLOR | cv2.IMREAD_ANYDEPTH
            )
            if len(depth.shape) == 3:
                depth = depth[:, :, 0]  # Take first channel if multichannel
            depth = depth.astype(np.float32)

            # 4. Compute stats on the whole depth array
            d_min = depth.min().item()
            d_max = depth.max().item()
            d_mean = depth.mean().item()
            d_std = depth.std().item()

            images.append(img_stack)
            depths.append(depth)
            depths_min.append(d_min)
            depths_max.append(d_max)
            depths_mean.append(d_mean)
            depths_std.append(d_std)

        n_objects += 1

    logger.info("-" * 30)
    logger.info("=------ Real Dataset Processing Complete ------=")
    logger.info(
        f"total samples (each with {args.phases_per_sample} phases): {len(images)}"
    )
    logger.info(f"total objects: {n_objects}")

    # Convert to numpy arrays
    images_np = np.array(images, dtype=np.float32)
    depths_np = np.array(depths, dtype=np.float32)
    depths_min_np = np.array(depths_min, dtype=np.float32)
    depths_max_np = np.array(depths_max, dtype=np.float32)
    depths_mean_np = np.array(depths_mean, dtype=np.float32)
    depths_std_np = np.array(depths_std, dtype=np.float32)

    n_samples, n_phases, h, w = images_np.shape

    # Write to Zarr
    logger.info("Writing arrays to Zarr store...")

    images_zarr = mode_group.create_array(
        "images",
        shape=images_np.shape,
        dtype=np.float32,
        chunks=(args.chunk_size, n_phases, h, w),
    )
    images_zarr[:] = images_np

    depths_zarr = mode_group.create_array(
        "depths",
        shape=depths_np.shape,
        dtype=np.float32,
        chunks=(args.chunk_size, h, w),
    )
    depths_zarr[:] = depths_np

    mode_group.create_array(
        "depths_min",
        shape=depths_min_np.shape,
        dtype=np.float32,
        chunks=(args.chunk_size,),
    )[:] = depths_min_np
    mode_group.create_array(
        "depths_max",
        shape=depths_max_np.shape,
        dtype=np.float32,
        chunks=(args.chunk_size,),
    )[:] = depths_max_np
    mode_group.create_array(
        "depths_mean",
        shape=depths_mean_np.shape,
        dtype=np.float32,
        chunks=(args.chunk_size,),
    )[:] = depths_mean_np
    mode_group.create_array(
        "depths_std",
        shape=depths_std_np.shape,
        dtype=np.float32,
        chunks=(args.chunk_size,),
    )[:] = depths_std_np

    logger.info(f"Successfully created Zarr dataset at {args.output_dataset_root}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--real_dataset_root", default="data/Collected_RealData12", type=str
    )
    parser.add_argument(
        "--output_dataset_root", default="data/real_fringe_dataset_zarr", type=str
    )
    parser.add_argument("--phases_per_sample", default=4, type=int)

    parsed = parser.parse_args()

    args = real_data_to_zarr_args(
        real_dataset_root=pathlib.Path(parsed.real_dataset_root),
        output_dataset_root=pathlib.Path(parsed.output_dataset_root),
        phases_per_sample=parsed.phases_per_sample,
    )

    main(args)
