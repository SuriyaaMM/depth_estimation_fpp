import logging
import pathlib

import cv2
import matplotlib.pyplot as plt
import numpy as np
import rembg
import zarr
from fringe_dataset import fringe_dataset
from torch.utils.data import DataLoader

logger = logging.getLogger(__name__)


def generate_mask(model, image_array: np.ndarray):
    image_avg = image_array.mean(axis=0)
    print(image_array.shape)

    image_avg_u8 = cv2.normalize(
        src=image_avg,
        dst=None,
        alpha=0,
        beta=255,
        norm_type=cv2.NORM_MINMAX,
    ).astype(np.uint8)

    image_avg_u8 = cv2.cvtColor(
        src=image_avg_u8,
        code=cv2.COLOR_GRAY2RGB,
    )

    image_mask = rembg.remove(image_avg_u8, session=model)
    image_mask = (image_mask[:, :, 3] > 0).astype(np.float32)

    plt.figure()
    plt.imshow(image_avg)
    plt.show()

    return image_mask


def main():
    dataset_path = pathlib.Path("./data/real_fringe_dataset_zarr")
    mode = "test"

    dataset = fringe_dataset(
        root=dataset_path,
        mode=mode,
    )

    store = zarr.open(store=str(dataset_path), mode="a")
    group = store[mode]

    n_samples, _, h, w = group["images"].shape

    loader = DataLoader(dataset, batch_size=4, num_workers=8)

    masks_zarr = group.create_array(
        name="masks",
        shape=(n_samples, h, w),
        dtype=np.float32,
        chunks=(4, h, w),
        overwrite=True,
    )

    logger.info(f"created masks array in zarr store with shape {masks_zarr.shape}")

    model = rembg.new_session()

    current_idx = 0
    for tensors in loader:
        images = tensors.get("image", None)
        images_np = images.numpy()

        batch_masks = []
        for image in images_np:
            mask = generate_mask(model, image)
            batch_masks.append(mask)

        batch_masks_np = np.stack(batch_masks)

        batch_len = len(batch_masks_np)
        masks_zarr[current_idx : current_idx + batch_len] = batch_masks_np

        current_idx += batch_len
        logger.info(f"processed and wrote masks: {current_idx}/{n_samples}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
