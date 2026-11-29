# evaluate pretrained weights
uv run utils/trainer.py \
    --model_name lunet \
    --dataset_name fringe_be \
    --epochs 15 --do_train 0 --do_evaluate 1 --is_masked 1 \
    --pretrained_weights models/30_09_2026_Sep_09_1790706600_unet_mit_b3_fringe_dataset.pth \
    --loss_function single_resolution_loss

# train model
uv run utils/trainer.py \
    --model_name trinet \
    --dataset_name gmm \
    --loss_function_name trinet_loss \
    --do_train 1 \
    --do_evaluate 1 \
    --is_masked 1
