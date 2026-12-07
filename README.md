# C2Mamba

Reference PyTorch implementation of **C2Mamba: Cross-Timescale Consistent State-Space Models for Long-Sequence Modeling** (AAAI-27).

C2Mamba scans the same input sequence along parallel state trajectories with a shared continuous-time transition kernel. Branch-specific discretization gives the trajectories distinct memory horizons. Geometric fusion combines their outputs, and training-time consistency regularization aligns adjacent hidden states.

## Installation

Use Python 3.10 or later with a PyTorch build compatible with your platform.

```bash
git clone https://github.com/Fcam34/C2Mamba.git
cd C2Mamba
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python C2Mamba.py
```

The last command checks the MIL forward pass and the auxiliary-loss backward pass. Use `--device cpu` for a small run, or `--device cuda` for training on a CUDA device. The default `auto` selects CUDA when available and CPU otherwise.

## Pathology multiple-instance learning

`train_mil.py` trains the attention MIL classifier from `C2Mamba.py` on ordered, precomputed whole-slide patch embeddings. Store each slide as a float matrix of shape `[patches, channels]` in a NumPy `.npy` file or a PyTorch `.pt` file. PyTorch files can contain a tensor or a dictionary with a `features` tensor. Use the same channel count for every slide. The loader preserves the order of embedding rows and uses one slide per batch so that bags can have different lengths.

Create one manifest per train/validation/test fold. Feature paths are relative to the manifest directory unless given as absolute paths. Keep all slides from a patient in the same split. The optional `patient_id` column lets the loader check this automatically.

```csv
slide_id,patient_id,feature_path,label,split
train_001,patient_001,features/train_001.npy,IDC,train
train_002,patient_002,features/train_002.npy,ILC,train
val_001,patient_003,features/val_001.npy,IDC,val
val_002,patient_004,features/val_002.npy,ILC,val
test_001,patient_005,features/test_001.npy,IDC,test
test_002,patient_006,features/test_002.npy,ILC,test
```

```bash
python train_mil.py --manifest data/brca/fold_0.csv \
  --device cuda --output-dir runs/brca/fold_0

python train_mil.py --manifest data/brca/fold_0.csv \
  --checkpoint runs/brca/fold_0/best.pt \
  --output-dir runs/brca/fold_0_eval
```

The training defaults include Adamax, learning rate `1e-4`, weight decay `1e-5`, and 100 epochs. Run each cohort and fold separately. `metrics.json` records test cross-entropy, accuracy, AUROC, and macro precision and recall. `test_predictions.csv` records slide-level class probabilities. Class indices follow the alphabetically sorted training labels. Binary AUROC uses the second class as positive. Multiclass AUROC uses macro one-vs-rest averaging. The AUROC field is `null` if the test split omits a class.

The paper's MIL protocol uses frozen 512-dimensional ResNet-18 embeddings for TCGA-BRCA and TCGA-Lung. Prepare embeddings and patient-level folds separately. The example manifest above illustrates the format with fictional identifiers.

## Multivariate time-series forecasting

`train_forecasting.py` reads a chronologically ordered CSV. By default, it excludes the optional `date` column and predicts all other numeric columns. Use `--time-column` for a different timestamp header or `--columns` to select a subset of numeric series. Input windows have shape `[B, look_back, channels]`. The reference forecast head projects along the encoded time axis and then back to the observed channels, yielding `[B, horizon, channels]`.

```bash
python train_forecasting.py --csv data/ETTh2.csv \
  --seq-len 336 --pred-len 96 --train-ratio 0.6 --val-ratio 0.2 \
  --device cuda --output-dir runs/etth2_h96

python train_forecasting.py --csv data/ETTh2.csv \
  --checkpoint runs/etth2_h96/best.pt \
  --output-dir runs/etth2_h96_eval
```

The remaining rows form the test split. The standardizer is fit on training rows only and saved in the checkpoint. Each target horizon is contained entirely in its split. Validation and test windows can use earlier observed rows as history. `metrics.json` reports test MSE and MAE in training-standardized units. Checkpoint evaluation restores the original columns, scaling, splits, look-back, and horizon.

The manuscript uses the following look-backs and split proportions, with horizons of 96, 192, 336, and 720.

| Dataset | Look-back | Train / validation / test |
| --- | ---: | --- |
| ETTh2, ETTm2 | 336 | 60% / 20% / 20% |
| Weather | 512 | 70% / 10% / 20% |
| Electricity | 96 | 70% / 10% / 20% |

## Runs and checkpoints

Both entry points save the checkpoint with the lowest validation task loss as `best.pt` and evaluate that checkpoint on the test split. The training objective adds the consistency and orthogonality terms with configurable `--lambda-cts` and `--lambda-ortho`. Run `python train_mil.py --help` or `python train_forecasting.py --help` for model dimensions, device settings, and optimization options. Use a separate output directory for each experiment.

These runners provide runnable reference configurations. Exact replication of the paper's results requires the experimental patch ordering, fold assignments, preprocessing, and training configurations. The backbone uses an explicit PyTorch recurrence, so large bags and long windows can require substantial training time and memory. Reduce `--d-model`, `--layers`, and `--timescales` for a small test run.

## Citation

```bibtex
@inproceedings{fang2027c2mamba,
  author = {Fang, Shenglei},
  title = {{C2Mamba}: Cross-Timescale Consistent State-Space Models for Long-Sequence Modeling},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year = {2027}
}
```
