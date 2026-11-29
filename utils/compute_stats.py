import argparse
import logging
import pathlib

import numpy as np
import zarr

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s | %(name)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description="Compute global depth stats from Zarr dataset"
    )
    parser.add_argument("--data_root", type=str, default="data/fringe_dataset_zarr")
    parser.add_argument("--mode", type=str, default="test")
    parser.add_argument(
        "--is_masked",
        type=int,
        default=1,
        choices=[0, 1],
        help="Use valid mask for stats",
    )
    parser.add_argument(
        "--batch_size", type=int, default=16, help="Processing batch size"
    )

    args = parser.parse_args()
    data_path = pathlib.Path(args.data_root)

    if not data_path.exists():
        logger.error(f"Dataset not found at {data_path}")
        return

    store = zarr.open(str(data_path), mode="r")
    if args.mode not in store:
        logger.error(f"Mode '{args.mode}' not found in Zarr store.")
        return

    group = store[args.mode]
    depths_zarr = group["depths"]

    # Check if we should (and can) use the generated masks
    has_masks = args.is_masked == 1 and "masks" in group
    if args.is_masked == 1 and not has_masks:
        logger.warning(
            "'masks' array not found in Zarr! Falling back to assuming valid depth is > 1e-5."
        )

    n_samples = depths_zarr.shape[0]

    global_min = np.inf
    global_max = -np.inf
    total_sum = 0.0
    total_sum_sq = 0.0
    total_count = 0

    logger.info(f"Computing stats for {n_samples} samples...")

    # Process in batches to avoid OOM errors on large datasets
    for i in range(0, n_samples, args.batch_size):
        end_idx = min(i + args.batch_size, n_samples)

        # Load just this chunk into RAM
        depth_batch = depths_zarr[i:end_idx]

        if has_masks:
            mask_batch = group["masks"][i:end_idx]
            valid_pixels = depth_batch[mask_batch > 0]
        else:
            # Fallback valid threshold
            valid_pixels = depth_batch[depth_batch > 1e-5]

        if valid_pixels.size == 0:
            continue

        # Update Min & Max
        batch_min = valid_pixels.min()
        batch_max = valid_pixels.max()

        if batch_min < global_min:
            global_min = batch_min
        if batch_max > global_max:
            global_max = batch_max

        # Accumulate sums for Mean and StdDev (cast to float64 to avoid overflow)
        total_sum += np.sum(valid_pixels, dtype=np.float64)
        total_sum_sq += np.sum(valid_pixels.astype(np.float64) ** 2)
        total_count += valid_pixels.size

        logger.info(f"Processed {end_idx}/{n_samples} samples")

    if total_count == 0:
        logger.error("No valid pixels found across the entire dataset!")
        return

    # Final calculations
    global_mean = total_sum / total_count
    global_variance = (total_sum_sq / total_count) - (global_mean**2)
    # max(..., 0) handles tiny floating point inaccuracies that could make variance slightly negative
    global_std = np.sqrt(max(global_variance, 0.0))

    print("\n" + "=" * 50)
    print("GLOBAL DEPTH STATISTICS".center(50))
    print("=" * 50)
    print(f"Dataset Path       : {args.data_root}")
    print(f"Split Mode         : {args.mode}")
    print(f"Valid Pixels Count : {total_count:,}")
    print("-" * 50)
    print(f"Global Minimum     : {global_min:.6f}")
    print(f"Global Maximum     : {global_max:.6f}")
    print(f"Global Mean        : {global_mean:.6f}")
    print(f"Global Std Dev     : {global_std:.6f}")
    print("=" * 50)


if __name__ == "__main__":
    main()
