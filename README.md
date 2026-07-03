# PBCNet

PBCNet is a PyTorch implementation for fetal ultrasound segmentation and angle-of-progression evaluation. The model segments pubic symphysis (PS) and fetal head (FH), then evaluates segmentation metrics and AoP-related measurements on PSFHS1, PSFHS2, and IUGC test sets.

## Repository Structure

```text
.
|-- main.py                 # training entry point
|-- eval.py                 # evaluation entry point
|-- model/                  # PBCNet model and EMA checkpoint utilities
|-- utils/                  # dataloaders, losses, metrics, augmentations
|-- eval/                   # metric and AoP evaluation code
|-- checkpoints/            # trained checkpoints, created during training
|-- result/                 # evaluation CSV outputs, created during evaluation
`-- visualizations/         # optional AoP overlay outputs
```

## Installation

The code was tested with Python 3.10 and CUDA 12.1 PyTorch builds. 

Tested core package versions:

| Package | Version |
| --- | --- |
| Python | 3.10.20 |
| torch | 2.1.0+cu121 |
| torchvision | 0.16.0+cu121 |
| numpy | 1.26.4 |
| opencv-python | 4.13.0.92 |
| SimpleITK | 2.5.5 |
| timm | 1.0.22 |
| tensorboardX | 2.6.5 |
| batchgenerators | 0.25.2 |
| einops | 0.8.2 |
| pandas | 2.3.3 |
| pillow | 12.2.0 |
| tqdm | 4.65.2 |

OpenMMLab package versions used in the tested environment:

| Package | Version |
| --- | --- |
| mmcv | 2.1.0 |
| mmengine | 0.10.7 |
| mmdet | 3.3.0 |
| mmsegmentation | 1.2.2 |

Create an environment and install the tested package versions:

```bash
conda create -n pbcnet python=3.10 -y
conda activate pbcnet

pip install torch==2.1.0+cu121 torchvision==0.16.0+cu121 --index-url https://download.pytorch.org/whl/cu121
pip install numpy==1.26.4 opencv-python==4.13.0.92 SimpleITK==2.5.5 tqdm==4.65.2 timm==1.0.22 tensorboardX==2.6.5 batchgenerators==0.25.2 einops==0.8.2 pandas==2.3.3 pillow==12.2.0
```

If you need the same OpenMMLab package set, install:

```bash
pip install openmim==0.3.9
mim install mmcv==2.1.0
pip install mmengine==0.10.7 mmdet==3.3.0 mmsegmentation==1.2.2
```

Optional, only needed for `eval/icc.py`:

```bash
pip install pingouin==0.6.1
```

## Dataset

Download `data.tar.gz` from Zenodo:

https://zenodo.org/records/21148359

Place `data.tar.gz` in the project root and extract it:

```bash
tar -xzf data.tar.gz
```

After extraction, organize the dataset so the project root contains this layout:

```text
data/
|-- train/
|   |-- image_mha/
|   |-- label_mha/
|   |-- points/              # optional point JSON files for erase augmentation
|   `-- split/
|       |-- train_fold_0.txt
|       |-- val_fold_0.txt
|       |-- ...
|-- psfhs1/
|   |-- test.txt
|   `-- testdataset/
|       |-- image_mha/
|       |-- label/
|       `-- label_mha/
|-- psfhs2/
|   |-- test.txt
|   |-- img/
|   `-- label/
`-- iugc/
    |-- test.txt
    |-- img/
    `-- label/
```

If extraction creates an extra parent directory, move the inner `data` directory into the repository root. The training and evaluation scripts use relative paths such as `./data/train` and `./data/psfhs1/test.txt`.

## Training

Run training from the repository root:

```bash
python main.py
```

Default training settings are defined in `main.py`:
- batch size: `32`
- epochs: `150`
- optimizer: AdamW
- EMA decay: `0.999`

Training writes logs and checkpoints to:

```text
tsboardx/PBCNet/
checkpoints/PBCNet/
```

The best validation checkpoint is saved as:

```text
checkpoints/PBCNet/best_model.pt
```

You can monitor TensorBoard logs with:

```bash
tensorboard --logdir tsboardx
```

Note: `main.py` currently sets `CUDA_VISIBLE_DEVICES = "1"` near the top of the file. Change this value if you want to use a different GPU, or remove it to let PyTorch use the default visible CUDA device.

## Pretrained Checkpoint

The trained model used to verify the reported performance is available from Zenodo:

https://zenodo.org/records/21150000

Download `best_model.pt`, create the checkpoint directory, and place the file at:

```text
checkpoints/best_model.pt
```

Example:

```bash
mkdir -p checkpoints
# After downloading best_model.pt from Zenodo, move or copy it here:
cp /path/to/best_model.pt ./checkpoints/best_model.pt
```

Then run evaluation with the default checkpoint path:

```bash
python eval.py
```

## Evaluation

`eval.py` evaluates one checkpoint on the selected test datasets and writes one CSV file per dataset.

By default, it loads:

```text
checkpoints/best_model.pt
```

Run evaluation with the default checkpoint:

```bash
python eval.py
```

To evaluate a checkpoint produced by training, pass its path explicitly:

```bash
python eval.py --checkpoint ./checkpoints/PBCNet/best_model.pt
```

To evaluate only selected datasets:

```bash
python eval.py --checkpoint ./checkpoints/PBCNet/best_model.pt --datasets psfhs1 psfhs2 iugc
```

Available dataset names are:

```text
psfhs1 psfhs2 iugc
```

Evaluation outputs are saved under `result/` by default. For example:

```text
result/PBCNet_best_model_psfhs1.csv
result/PBCNet_best_model_psfhs2.csv
result/PBCNet_best_model_iugc.csv
```

To save AoP overlay visualizations:

```bash
python eval.py --checkpoint ./checkpoints/PBCNet/best_model.pt --save-visualizations
```

Overlay images are written to `visualizations/`.

Useful evaluation options:

```bash
python eval.py --help
```

Common options include:

- `--checkpoint`: model checkpoint path
- `--result-dir`: output directory for CSV files
- `--visualization-dir`: output directory for overlays
- `--save-visualizations`: save predicted-mask and AoP overlays
- `--device`: device name, for example `cuda`, `cuda:0`, or `cpu`
- `--batch-size`: evaluation batch size
- `--num-workers`: dataloader workers
- `--datasets`: one or more of `psfhs1`, `psfhs2`, `iugc`
- `--skip-existing`: skip evaluation if all expected CSV files already exist
- `--skip-incompatible`: skip checkpoints that fail to load

