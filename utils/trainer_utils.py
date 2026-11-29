import logging
import pathlib
from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as toptim
import torch.utils.data as tdata
from piq.ssim import SSIMLoss
from tqdm import tqdm

logger = logging.getLogger(__name__)

import math

import torch.nn.functional as F


def trinet_loss(
    preds: tuple,
    target_abs_depth: torch.Tensor,
    d_min: torch.Tensor,
    d_max: torch.Tensor,
    mask: torch.Tensor = None,
    w_ce: float = 0.7,
    w_mse: float = 0.3,
):
    out_phase, out_wrap_logits = preds

    # 1. Un-normalize back to absolute phase
    scale = d_max - d_min
    abs_phase = target_abs_depth * scale + d_min

    # 2. Extract Ground Truth Wrap Count (k) and Wrapped Phase (psi)
    # k = floor(Phi / 2*pi)
    wrap_count_gt = torch.floor(abs_phase / (2 * math.pi))

    # psi = Phi mod 2*pi
    wrapped_phase_gt = abs_phase - (wrap_count_gt * 2 * math.pi)

    # Normalize target wrapped phase to [0, 1] to match the Sigmoid output of Decoder 1
    wrapped_phase_norm = wrapped_phase_gt / (2 * math.pi)

    # Prepare targets for loss functions
    wrap_count_gt = wrap_count_gt.long().squeeze(1)  # CE expects [B, H, W]
    wrap_count_gt = torch.clamp(wrap_count_gt, 0, 24)  # Clip to max 24 (C=25 classes)

    # 3. Compute Multi-Task Loss
    if mask is not None:
        # Masked MSE for Phase
        mse_loss = F.mse_loss(
            out_phase * mask, wrapped_phase_norm * mask, reduction="sum"
        ) / (mask.sum() + 1e-8)

        # Masked Cross Entropy for Wrap Count (reduction='none' preserves spatial dims HxW)
        ce_loss_map = F.cross_entropy(out_wrap_logits, wrap_count_gt, reduction="none")
        ce_loss = (ce_loss_map * mask.squeeze(1)).sum() / (mask.squeeze(1).sum() + 1e-8)
    else:
        mse_loss = F.mse_loss(out_phase, wrapped_phase_norm)
        ce_loss = F.cross_entropy(out_wrap_logits, wrap_count_gt)

    return w_ce * ce_loss + w_mse * mse_loss


def spatial_gradient_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Computes 1st-order (slope) and 2nd-order (ripple/curvature) spatial gradient L1 loss.
    Weights x-gradients higher because vertical FPP fringes leak along the x-axis.
    """
    # 1st-order finite differences: dy has shape (B, C, H-1, W), dx has shape (B, C, H, W-1)
    dy_pred = pred[:, :, 1:, :] - pred[:, :, :-1, :]
    dy_target = target[:, :, 1:, :] - target[:, :, :-1, :]

    dx_pred = pred[:, :, :, 1:] - pred[:, :, :, :-1]
    dx_target = target[:, :, :, 1:] - target[:, :, :, :-1]

    # 2nd-order horizontal finite difference (d2x) specifically targets periodic vertical stripes
    # Shape: (B, C, H, W-2)
    d2x_pred = pred[:, :, :, 2:] - 2 * pred[:, :, :, 1:-1] + pred[:, :, :, :-2]
    d2x_target = target[:, :, :, 2:] - 2 * target[:, :, :, 1:-1] + target[:, :, :, :-2]

    if mask is not None:
        # Ensure we only compute gradients where BOTH adjacent pixels are inside the valid mask
        # This prevents the 0-background cliff from exploding the gradient loss
        mask_y = mask[:, :, 1:, :] * mask[:, :, :-1, :]
        mask_x = mask[:, :, :, 1:] * mask[:, :, :, :-1]
        mask_2x = mask[:, :, :, 2:] * mask[:, :, :, 1:-1] * mask[:, :, :, :-2]

        loss_y = (torch.abs(dy_pred - dy_target) * mask_y).sum() / (mask_y.sum() + 1e-8)
        loss_x = (torch.abs(dx_pred - dx_target) * mask_x).sum() / (mask_x.sum() + 1e-8)
        loss_2x = (torch.abs(d2x_pred - d2x_target) * mask_2x).sum() / (
            mask_2x.sum() + 1e-8
        )
    else:
        loss_y = F.l1_loss(dy_pred, dy_target)
        loss_x = F.l1_loss(dx_pred, dx_target)
        loss_2x = F.l1_loss(d2x_pred, d2x_target)

    # Weight x-direction + 2nd-order x-curvature more heavily to kill vertical fringe print-through
    return 1.5 * loss_x + 1.0 * loss_y + 1.5 * loss_2x


def single_resolution_loss(
    arg_1: torch.Tensor,
    arg_2: torch.Tensor,
    criterion: nn.Module,
    ssim_loss: SSIMLoss,
    lambda_1: float,
    lambda_2: float,
    lambda_grad: float = 0.5,
    mask: Optional[torch.Tensor] = None,
):
    arg_1_ssim = torch.clamp(arg_1, min=0.0, max=1.0)
    base_loss = lambda_1 * criterion(arg_1, arg_2) + lambda_2 * ssim_loss(
        arg_1_ssim, arg_2
    )
    grad_loss = spatial_gradient_loss(arg_1, arg_2, mask=mask)
    return base_loss + lambda_grad * grad_loss


def multi_resolution_loss(
    arg_1: Tuple[torch.Tensor],
    arg_2: torch.Tensor,
    criterion: nn.Module,
    ssim_loss: SSIMLoss,
    lambda_1: float,
    lambda_2: float,
):
    total_loss = torch.zeros_like(criterion(arg_1[0], arg_2))

    for i in range(len(arg_1)):
        arg_1_ssim = torch.clamp(arg_1[i], min=0.0, max=1.0)
        loss = lambda_1 * criterion(arg_1[i], arg_2) + lambda_2 * ssim_loss(
            arg_1_ssim, arg_2
        )
        total_loss += loss

    return total_loss


@dataclass
class train_function_args:
    model: nn.Module
    optimizer: toptim.Optimizer
    criterion: nn.Module
    ssim_loss: SSIMLoss
    loss_function: Callable
    train_loader: tdata.DataLoader
    val_loader: tdata.DataLoader
    test_loader: tdata.DataLoader
    model_savefile: pathlib.Path
    device: torch.device = torch.device("cuda")
    lambda_1: float = 0.50
    lambda_2: float = 0.25
    tqdm_colour: str = "Magenta"
    tqdm_leave: bool = False
    epochs: int = 1
    batch_size: int = 4


def train_one_epoch(args: train_function_args, is_masked: int):
    args.model.train()
    train_loss = 0.0
    loop = tqdm(
        args.train_loader,
        desc="training",
        leave=args.tqdm_leave,
        colour=args.tqdm_colour,
    )

    for batch in loop:
        images = batch["image"].to(args.device)
        depths = batch["depth"].to(args.device)
        masks = batch.get("mask").to(args.device) if is_masked else None

        args.optimizer.zero_grad()
        outputs = args.model(images)

        if args.loss_function.__name__ == "trinet_loss":
            d_min = batch["d_min"].to(args.device).view(-1, 1, 1, 1)
            d_max = batch["d_max"].to(args.device).view(-1, 1, 1, 1)

            loss = args.loss_function(
                preds=outputs,
                target_abs_depth=depths,
                d_min=d_min,
                d_max=d_max,
                mask=masks,
                w_ce=0.7,
                w_mse=0.3,
            )
        else:
            if is_masked:
                depths = depths * masks
                if isinstance(outputs, tuple):
                    if args.loss_function.__name__ == "single_resolution_loss":
                        outputs = outputs[-1] * masks
                    else:
                        outputs = tuple(out * masks for out in outputs)
                else:
                    outputs = outputs * masks
            else:
                if (
                    isinstance(outputs, tuple)
                    and args.loss_function.__name__ == "single_resolution_loss"
                ):
                    outputs = outputs[-1]

            loss = args.loss_function(
                outputs,
                depths,
                args.criterion,
                args.ssim_loss,
                args.lambda_1,
                args.lambda_2,
            )

        loss.backward()
        args.optimizer.step()

        train_loss += loss.item()
        loop.set_postfix(loss=loss.item())

    avg_loss = train_loss / len(args.train_loader)
    logger.info(f"training average loss = {avg_loss}")
    return avg_loss


def validate_one_epoch(args: train_function_args, is_masked: int):
    args.model.eval()
    val_loss = 0.0
    loop = tqdm(
        args.val_loader,
        desc="validation",
        leave=args.tqdm_leave,
        colour=args.tqdm_colour,
    )

    with torch.inference_mode():
        for batch in loop:
            images = batch["image"].to(args.device)
            depths = batch["depth"].to(args.device)
            masks = batch.get("mask").to(args.device) if is_masked else None

            outputs = args.model(images)

            if args.loss_function.__name__ == "trinet_loss":
                d_min = batch["d_min"].to(args.device).view(-1, 1, 1, 1)
                d_max = batch["d_max"].to(args.device).view(-1, 1, 1, 1)

                loss = args.loss_function(
                    preds=outputs,
                    target_abs_depth=depths,
                    d_min=d_min,
                    d_max=d_max,
                    mask=masks,
                    w_ce=0.7,
                    w_mse=0.3,
                )
            else:
                if is_masked:
                    depths = depths * masks
                    if isinstance(outputs, tuple):
                        if args.loss_function.__name__ == "single_resolution_loss":
                            outputs = outputs[-1] * masks
                        else:
                            outputs = tuple(out * masks for out in outputs)
                    else:
                        outputs = outputs * masks
                else:
                    if (
                        isinstance(outputs, tuple)
                        and args.loss_function.__name__ == "single_resolution_loss"
                    ):
                        outputs = outputs[-1]

                loss = args.loss_function(
                    outputs,
                    depths,
                    args.criterion,
                    args.ssim_loss,
                    args.lambda_1,
                    args.lambda_2,
                )

            val_loss += loss.item()
            loop.set_postfix(loss=loss.item())

    avg_loss = val_loss / len(args.val_loader)
    logger.info(f"validation average loss = {avg_loss}")
    return avg_loss


def train(args: train_function_args, is_masked: int):
    logger.info(Rf"""
    =----- training session -----=
        lambda_1    = {args.lambda_1} 
        lambda_2    = {args.lambda_2}
        device      = {args.device}
        masked      = {bool(is_masked)}
    """)

    best_val_loss = float("inf")

    for epoch in range(args.epochs):
        logger.info(f"epoch {epoch + 1}/{args.epochs}")

        _ = train_one_epoch(args, is_masked)
        val_loss = validate_one_epoch(args, is_masked)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(args.model.state_dict(), args.model_savefile)
            logger.info(
                f"model saved to {args.model_savefile} @validation loss = {best_val_loss}"
            )


def evaluate_absolute(
    args: train_function_args,
    prediction_savefile: str | None = None,
    is_masked: int = 0,
):
    args.model.eval()

    loss_mae_abs = 0.0
    loss_mse_abs = 0.0
    loss_psnr_abs = 0.0
    num_batches = len(args.test_loader)

    l1_criterion = nn.L1Loss()
    mse_criterion = nn.MSELoss()

    prediction_dir = None
    if prediction_savefile is not None:
        prediction_dir = pathlib.Path(prediction_savefile)
        prediction_dir.mkdir(parents=True, exist_ok=True)

    with torch.inference_mode():
        pbar = tqdm(
            args.test_loader,
            desc=f"evaluating test (masked={bool(is_masked)})",
            colour=args.tqdm_colour,
            leave=args.tqdm_leave,
        )

        for batch_idx, batch in enumerate(pbar):
            images = batch["image"].to(args.device)
            depths = batch["depth"].to(args.device)
            d_min = batch["d_min"].to(args.device).view(-1, 1, 1, 1)
            d_max = batch["d_max"].to(args.device).view(-1, 1, 1, 1)
            scale = d_max - d_min

            valid_mask = batch.get("mask").to(args.device) if is_masked else None

            outputs = args.model(images)
            if (
                isinstance(outputs, tuple)
                and len(outputs) == 2
                and outputs[1].shape[1] == 25
            ):
                out_phase, out_wrap_logits = outputs

                # 1. Get the predicted integer wrap count (argmax over the 25 classes)
                pred_wrap_count = torch.argmax(
                    out_wrap_logits, dim=1, keepdim=True
                ).float()

                # 2. Reconstruct the absolute phase
                # out_phase is a Sigmoid output [0,1], so out_phase * 2pi is the wrapped phase
                abs_phase = (out_phase * 2 * math.pi) + (pred_wrap_count * 2 * math.pi)

                # 3. Re-normalize to [0, 1] so it matches the expected scale for the rest of the eval loop
                outputs = (abs_phase - d_min) / (scale + 1e-9)

            elif isinstance(outputs, tuple):
                # Fallback for standard models that output multi-scale feature tuples
                outputs = outputs[-1]

            predicted_abs = outputs * scale + d_min
            depths_abs = depths * scale + d_min

            predicted_abs = (74.0 - predicted_abs) / 14.0
            depths_abs = (74.0 - depths_abs) / 14.0

            if is_masked:
                abs_err = torch.abs(predicted_abs - depths_abs) * valid_mask
                sq_err = ((predicted_abs - depths_abs) ** 2) * valid_mask

                mask_pixel_count = valid_mask.sum() + 1e-8
                batch_mae = (abs_err.sum() / mask_pixel_count).item()
                batch_mse = sq_err.sum() / mask_pixel_count

                valid_pixels = depths_abs[valid_mask.bool()]
                data_range = (
                    (valid_pixels.max() - valid_pixels.min()).item()
                    if valid_pixels.numel() > 0
                    else 1.0
                )
            else:
                batch_mae = l1_criterion(predicted_abs, depths_abs).item()
                batch_mse = mse_criterion(predicted_abs, depths_abs)
                data_range = (depths_abs.max() - depths_abs.min()).item()

            if is_masked:
                norm_sq_err = ((outputs - depths) ** 2) * valid_mask
                norm_mse = (norm_sq_err.sum() / (valid_mask.sum() + 1e-8)).item()
            else:
                norm_mse = mse_criterion(outputs, depths).item()

            print(
                f"Targets min: {depths.min().item():.3f}, max: {depths.max().item():.3f}"
            )
            print(f"Current Batch Norm MSE: {norm_mse:.5f}")

            # Since normalized depth range is strictly [0, 1], data_range = 1.0
            batch_psnr = 10.0 * np.log10(1.0 / (norm_mse + 1e-10))

            loss_mae_abs += batch_mae
            loss_mse_abs += batch_mse.item()
            loss_psnr_abs += batch_psnr

            if prediction_dir is not None:
                for i in range(len(images)):
                    sample_idx = batch_idx * args.batch_size + i

                    input_vis = images[i, 0].cpu().numpy()
                    img_min, img_max = input_vis.min(), input_vis.max()
                    if img_max > img_min:
                        input_vis = (input_vis - img_min) / (img_max - img_min)

                    pred_abs_np = predicted_abs[i].squeeze().cpu().numpy()
                    target_abs_np = depths_abs[i].squeeze().cpu().numpy()

                    if is_masked:
                        sample_mask = valid_mask[i].squeeze().cpu().numpy()
                        mask_bool = sample_mask.astype(bool)
                        diff_np = (pred_abs_np - target_abs_np) * sample_mask
                        valid_errors = np.abs(diff_np[mask_bool])
                        max_err = max(
                            (
                                np.percentile(valid_errors, 98)
                                if valid_errors.size > 0
                                else 0.02
                            ),
                            0.02,
                        )
                    else:
                        diff_np = pred_abs_np - target_abs_np
                        max_err = max(np.percentile(np.abs(diff_np), 98), 0.02)

                    fig, axes = plt.subplots(
                        1, 3 if is_masked else 2, figsize=(14 if is_masked else 10, 4)
                    )

                    axes[0].imshow(input_vis, cmap="gray")
                    axes[0].set_title("Input")
                    axes[0].axis("off")

                    if is_masked:
                        axes[1].imshow(sample_mask, cmap="gray")
                        axes[1].set_title("Valid Mask")
                        axes[1].axis("off")
                        ax_err = axes[2]
                    else:
                        ax_err = axes[1]

                    im = ax_err.imshow(
                        diff_np, cmap="coolwarm", vmin=-max_err, vmax=max_err
                    )
                    ax_err.set_title("Absolute Error")
                    ax_err.axis("off")

                    cbar = fig.colorbar(im, ax=ax_err, fraction=0.046, pad=0.04)
                    cbar.set_label("Absolute Depth Error")

                    plt.tight_layout()
                    plt.savefig(
                        prediction_dir / f"{sample_idx:06d}.png",
                        bbox_inches="tight",
                        dpi=150,
                    )
                    plt.close(fig)

    avg_mse_abs = loss_mse_abs / num_batches
    return {
        "split": "test",
        "n_batches": num_batches,
        "mae_abs": loss_mae_abs / num_batches,
        "rmse_abs": avg_mse_abs**0.5,
        "psnr_abs": loss_psnr_abs / num_batches,
    }
