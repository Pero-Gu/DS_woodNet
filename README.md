# DS-WoodNet

PyTorch implementation of spectral-spatial fusion for wood taxon classification under simulated image degradation.

## Wood-46

Install the dependencies with Python 3.11 or 3.12. For GPU training, install the matching CUDA builds of PyTorch and torchvision first.

```bash
python -m pip install -r requirements.txt
python train.py --data Wood_46 --smoke --batch-size 4 --no-pretrained
```

Use the [macroscopic wood images](https://doi.org/10.17632/cc78ftcdf9.2) in ImageFolder layout: `Wood_46/<class>/<image>`. Keep class folder names and image filenames unchanged. The smoke test checks one training batch and one batch per evaluation condition in full precision. Its metrics are not benchmark results.

## Cross-validation

```bash
python train.py --data Wood_46
python train.py --data Wood_46 --model odia_only --seeds 42 --fold 0
```

The default run uses a pretrained ConvNeXt V2 Tiny backbone, a Fourier branch, cross-attention fusion, online image augmentation and center loss (weight 0.001). Pretrained weights are downloaded by timm on first use. Use `--no-amp` for full precision.

Training uses 50 epochs per fold, batch size 16 and five stratified image-level folds for each seed (42, 2026, 3407). Each validation fold is evaluated on clean images and under blur, brightness change, occlusion, impulse noise (`dust`) and combined degradation. The folds do not enforce specimen independence.

Use `python train.py --help` for baseline and ablation options. Each run writes the split manifest, training log, final weights, validation predictions, confusion matrices and metrics under `outputs/runs/`. Choose a new `--output` directory to repeat an existing run.

This repository covers the repeated Wood-46 experiment. It does not distribute images, trained weights or the separate DTD experiment.
