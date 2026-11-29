import argparse
import datetime
import logging
import os
import pathlib
from dataclasses import dataclass

import pandas as pd
import torch
import torch.nn as nn
import torch.optim as toptim
import torch.utils.data as data
import trainer_aprnet

# Import Model Builders
import trainer_efficientnet_b0
import trainer_lunet
import trainer_mobilenet_v2
import trainer_swinformer
import trainer_trinet
import trainer_ttfdnet
import trainer_uhrnet
import trainer_unet_mit_b3
import trainer_unet_resnet34

# Import Unified Datasets
from dataset import FPP1000Dataset, SIDODataset, fringe_dataset
from fringe_be_dataset import fringe_dataset_be
from piq.ssim import SSIMLoss
from trainer_utils import (
    evaluate_absolute,
    multi_resolution_loss,
    single_resolution_loss,
    train,
    train_function_args,
    trinet_loss,
)

logger = logging.getLogger(__name__)


def get_model_map():
    return {
        "unet_mit_b3": trainer_unet_mit_b3.get,
        "unet_efficientnet_b0": trainer_efficientnet_b0.get,
        "uhrnet": trainer_uhrnet.get,
        "swinformer": trainer_swinformer.get,
        "unet_resnet34": trainer_unet_resnet34.get,
        "unet_mobilenet_v2": trainer_mobilenet_v2.get,
        "lunet": trainer_lunet.get,
        "trinet": trainer_trinet.get,
        "ttfdnet": trainer_ttfdnet.get,
        "aprnet": trainer_aprnet.get,
    }


def get_dataloaders(args):
    """Factory function for composable datasets. Handles deterministic splits."""
    generator = torch.Generator().manual_seed(42)

    train_ds, val_ds, test_ds = None, None, None

    # 1. Synthetic Fringe (Zarr) - Used for Training & Testing
    if args.dataset_name == "fringe":
        if args.do_train == 1:
            full_train = fringe_dataset(
                args.data_root, mode="train", return_type="tensor"
            )
            train_size = int(args.split_size * len(full_train))
            val_size = len(full_train) - train_size
            train_ds, val_ds = data.random_split(
                full_train, [train_size, val_size], generator=generator
            )

        test_ds = fringe_dataset(args.data_root, mode="test", return_type="tensor")

    # 2. Real Fringe (Zarr) - Typically Evaluation Only
    elif args.dataset_name == "real_fringe":
        logger.info("Loading real_fringe dataset (Evaluation Mode)")

        if args.do_train == 1:
            # If you ever DO have a training split for real data, it goes here.
            # Otherwise, we warn the user or fallback gracefully.
            try:
                full_train = fringe_dataset(
                    args.real_data_root, mode="train", return_type="tensor"
                )
                train_size = int(args.split_size * len(full_train))
                val_size = len(full_train) - train_size
                train_ds, val_ds = data.random_split(
                    full_train, [train_size, val_size], generator=generator
                )
            except KeyError:
                logger.warning(
                    "No 'train' group found in real_fringe Zarr. Forcing do_train=0."
                )
                args.do_train = 0

        test_ds = fringe_dataset(args.real_data_root, mode="test", return_type="tensor")

    # 3. FPP1000 & SIDO (MAT/NPY)
    elif args.dataset_name in ["fpp1000", "sido"]:
        if args.dataset_name == "fpp1000":
            full_ds = FPP1000Dataset(args.fpp_fringe_dir, args.fpp_depth_dir)
        else:
            full_ds = SIDODataset(
                args.sido_fringe_file, args.sido_depth_file, args.sido_fo_file
            )

        total_size = len(full_ds)
        test_size = int(0.1 * total_size)
        train_val_size = total_size - test_size

        train_val_ds, test_ds = data.random_split(
            full_ds, [train_val_size, test_size], generator=generator
        )

        if args.do_train == 1:
            train_size = int(args.split_size * train_val_size)
            val_size = train_val_size - train_size
            train_ds, val_ds = data.random_split(
                train_val_ds, [train_size, val_size], generator=generator
            )

    elif args.dataset_name == "gmm":
        if args.do_train == 1:
            train_ds = fringe_dataset(
                args.cad_gmm_data_root, mode="train", return_type="tensor"
            )
            val_ds = fringe_dataset(
                args.cad_gmm_data_root, mode="val", return_type="tensor"
            )
        test_ds = fringe_dataset(
            args.cad_gmm_data_root, mode="test", return_type="tensor"
        )
    elif args.dataset_name == "fringe_be":
        if args.do_train == 1:
            full_train = fringe_dataset_be(
                args.be_data_root, mode="train", return_type="tensor"
            )
            train_size = int(args.split_size * len(full_train))
            val_size = len(full_train) - train_size
            train_ds, val_ds = data.random_split(
                full_train, [train_size, val_size], generator=generator
            )
        test_ds = fringe_dataset_be(
            args.be_data_root, mode="test", return_type="tensor"
        )
    else:
        raise ValueError(f"Unknown dataset_name: {args.dataset_name}")

    # Build Loaders
    kwargs = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "persistent_workers": True,
    }

    train_loader = (
        data.DataLoader(train_ds, shuffle=True, **kwargs) if train_ds else None
    )
    val_loader = data.DataLoader(val_ds, shuffle=False, **kwargs) if val_ds else None
    test_loader = data.DataLoader(test_ds, shuffle=False, **kwargs) if test_ds else None

    return train_loader, val_loader, test_loader


def main(args):
    # Create directories
    for path in [
        args.log_root,
        args.model_root,
        args.predictions_root,
        args.metrics_root,
    ]:
        path.mkdir(parents=True, exist_ok=True)

    date_string = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    common_file = f"{date_string}_{args.model_name}_{args.dataset_name}"

    log_file_path = args.log_root / f"{common_file}.log"
    model_file_path = args.model_root / f"{common_file}.pth"
    prediction_dir_path = args.predictions_root / common_file
    metrics_dir_path = args.metrics_root / f"{common_file}.csv"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
        handlers=[logging.FileHandler(log_file_path), logging.StreamHandler()],
    )

    device = torch.device("cuda")
    model = get_model_map()[args.model_name]().to(device)

    # Automatically infer masking if running SIDO or FPP (unless manually overridden)
    is_masked = 1 if args.dataset_name in ["fpp1000", "sido"] else args.is_masked

    logger.info(
        f"Targeting Dataset: {args.dataset_name} | Masked Output: {bool(is_masked)}"
    )

    train_loader, val_loader, test_loader = get_dataloaders(args)

    criterion = nn.HuberLoss()
    ssim_loss = SSIMLoss()
    optimizer = toptim.AdamW(model.parameters(), lr=args.lr)

    loss_function_map = {
        "multi_resolution_loss": multi_resolution_loss,
        "single_resolution_loss": single_resolution_loss,
        "trinet_loss": trinet_loss,
    }
    loss_functor = loss_function_map[args.loss_function_name]

    t_args = train_function_args(
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        ssim_loss=ssim_loss,
        train_loader=train_loader,
        val_loader=val_loader,
        model_savefile=model_file_path,
        test_loader=test_loader,
        loss_function=loss_functor,
        epochs=args.epochs,
        batch_size=args.batch_size,
        device=device,
    )

    if args.do_train == 1:
        train(t_args, is_masked)

    if args.do_evaluate == 1:
        if args.pretrained_weights and args.pretrained_weights.exists():
            state_dict = torch.load(
                args.pretrained_weights, map_location=device, weights_only=True
            )
            model.load_state_dict(state_dict)

        eval_data = evaluate_absolute(t_args, str(prediction_dir_path), is_masked)
        df = pd.DataFrame([eval_data])
        df.to_csv(metrics_dir_path, index=False)
        logger.info(f"Metrics saved to {metrics_dir_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    # Core Directories
    parser.add_argument("--log_root", default="logs", type=pathlib.Path)
    parser.add_argument("--model_root", default="models", type=pathlib.Path)
    parser.add_argument("--predictions_root", default="predictions", type=pathlib.Path)
    parser.add_argument("--metrics_root", default="metrics", type=pathlib.Path)
    parser.add_argument("--pretrained_weights", default=None, type=pathlib.Path)

    # Dataset Specific Paths
    parser.add_argument(
        "--data_root",
        default="data/fringe_dataset_zarr",
        type=pathlib.Path,
        help="Zarr root for synthetic fringe",
    )
    parser.add_argument(
        "--real_data_root",
        default="data/real_fringe_dataset_zarr",
        type=pathlib.Path,
        help="Zarr root for real fringe",
    )
    parser.add_argument(
        "--fpp_fringe_dir",
        default="/mnt/DATA/EE23B054/BTP/fpp/data/fpp1000/Input of CNN2(fringe images of 1000 scenes)",
        type=pathlib.Path,
    )
    parser.add_argument(
        "--fpp_depth_dir",
        default="/mnt/DATA/EE23B054/BTP/fpp/data/fpp1000/Output of CNN2",
        type=pathlib.Path,
    )
    parser.add_argument(
        "--sido_fringe_file",
        default="/mnt/DATA/EE23B054/BTP/fpp/data/SIDO_3Dreconstruction/data_npy/f1_80.npy",
        type=pathlib.Path,
    )
    parser.add_argument(
        "--sido_depth_file",
        default="/mnt/DATA/EE23B054/BTP/fpp/data/SIDO_3Dreconstruction/data_npy/Z.npy",
        type=pathlib.Path,
    )
    parser.add_argument(
        "--sido_fo_file",
        default="/mnt/DATA/EE23B054/BTP/fpp/data/SIDO_3Dreconstruction/data_npy/FO.npy",
        type=pathlib.Path,
    )
    parser.add_argument(
        "--cad_gmm_data_root",
        default="data/cad_gmm_fringe_dataset_zarr",
        type=pathlib.Path,
    )
    parser.add_argument(
        "--be_data_root",
        default="data/fringe_dataset_blender_emulation_added_noisy_environment_zarr",
        type=pathlib.Path,
    )

    # Experiment Configuration
    parser.add_argument(
        "--model_name",
        type=str,
        required=True,
        choices=[
            "unet_mit_b3",
            "unet_efficientnet_b0",
            "uhrnet",
            "swinformer",
            "unet_resnet34",
            "unet_mobilenet_v2",
            "lunet",
            "trinet",
            "ttfdnet",
            "aprnet",
        ],
    )
    parser.add_argument(
        "--dataset_name",
        type=str,
        required=True,
        choices=["fringe", "real_fringe", "fpp1000", "sido", "gmm", "fringe_be"],
    )
    parser.add_argument(
        "--loss_function_name",
        type=str,
        required=True,
        choices=["multi_resolution_loss", "single_resolution_loss", "trinet_loss"],
    )

    # Hyperparameters
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument(
        "--split_size",
        type=float,
        default=0.8,
        help="Train ratio of the train_val split",
    )

    # Flags
    parser.add_argument(
        "--is_masked",
        type=int,
        default=0,
        help="Override mask mode (auto-infers 1 for fpp1000/sido)",
    )
    parser.add_argument("--do_train", type=int, default=1)
    parser.add_argument("--do_evaluate", type=int, default=1)

    args = parser.parse_args()
    main(args)
