# Fringe Projection Profileometry 

## Data Generation
- Source files (get the [Dataset](https://huggingface.co/datasets/Suriyaa-MM/iittp_fpp))
```
data_utils/
├── generate_data_p1.py # generates p1 (fringe-projection-with-correction)
├── generate_data_e1.py # generates e1 (fringe-simulation-without-correction)
├── generate_data_gmm.py # generates gmm (gaussian-mixture-models)
```
## Installation Instructions 

### Pre-Requisites
- uv

Install dependencies
```bash
# create virtual environment
uv venv --python 3.12
# install dependencies
uv sync
```

### Project Structure

- Source files

```
utils/
├── compute_stats.py
├── dataset.py
├── depth_viewer.py
├── fpp1000_dataset.py
├── fringe_be_dataset.py
├── fringe_dataset.py
├── fringe_dataset_real.py
├── mask_generator.py
├── sido_dataset.py
├── to_zarr_fringe_dataset_noisy_emulation.py
├── to_zarr.py
├── to_zarr_real_data.py
├── trainer_aprnet.py
├── trainer_efficientnet_b0.py
├── trainer_lunet.py
├── trainer_mobilenet_v2.py
├── trainer.py
├── trainer_swinformer.py
├── trainer_trinet.py
├── trainer_ttfdnet.py
├── trainer_uhrnet.py
├── trainer_unet_mit_b3.py
├── trainer_unet_resnet34.py
└── trainer_utils.py
```

- `dataset.py` contains all the datasets required
- `trainer.py` is the orchestration script, just setups up the arguments and runs the script, see `commands.sh` for how to train & evaluate a pretrained model. NOTE: it is user's (or) developers responsibility to pass in the right arguments for right models, the trainer will simply not check for any compatibility and script will fail mid-way if something isn't right.
- `trainer_utils.py` contains all functions related to training
- `eval_utils.py` contains all functions related to evaluation

### Logs, Metrics, Predictions & Model Weights
- Every script is named automatically based on certain arguments, along with time in that, so most of the times it will automatically be unique and found in `logs/` directory in the root
- Similar instructions for Metrics, Predictions and Model Weights, they are found in `metrics/`, `predictions/` and `models/` directory in root

### Adding Additional Models, Loss Functions, Datasets etc..
- Adding an model is very straightforward, all you need to do is populate the `get_model_map()` function in `trainer.py`, you can check existing models on what they need to return in order for them to compatible with the existing system, simply add a `trainer_<model_name>.py` and then import it in `trainer.py` then update the `get_model_map()` and `argparse` arguments for `--model_name`, you should provide a `get()` function which initialises your model and prints debug info if required.
- Adding an loss function is also similar, just modify the `get_loss_function_map()`
- Adding an dataset is however done through `--data_root` argument, simply point to the right `zarr` store and things will run properly, `--dataset_name` argument is only to differentiate between different datasets as filename in logs, metrics, predictions & model weights, otherwise it simply has no use.

### Running Experiments

```bash
# evaluate pretrained weights
uv run utils/trainer.py \
    --model_name MODEL_NAME \
    --dataset_name DATASET_NAME \
    --epochs 15 --do_train 0 --do_evaluate 1 --is_masked 1 \
    --pretrained_weights MODEL_PTH_FILE_PATH \
    --loss_function LOSS_FUNCTION

# train model
uv run utils/trainer.py \
    --model_name MODEL_NAME \
    --dataset_name DATASET_NAME \
    --loss_function_name MODEL_PTH_FILE_PATH \
    --do_train 1 \
    --do_evaluate 1 \
    --is_masked 1
```