# Neural Operators for Lithium-Ion Battery Simulation

**CEE 292 — Scientific Machine Learning, final project**

Authors: Anis Turki ; Alexandre Buendia

We train neural operators that replace a physics-based battery simulator. Given an applied discharge current profile I(t), the operator predicts the terminal voltage V(t) of a lithium-ion cell, about 20 to 800 times faster than the PyBaMM solver it learns from. We compare three architectures on the same data: a **standard DeepONet**, a **Fourier-feature DeepONet**, and a **Fourier Neural Operator (FNO)**.

![Out-of-distribution predictions on pulsed current profiles](figures/fno_ood_predictions.png)

*Pulsed current profiles were never seen during training. The FNO (purple) follows the PyBaMM reference (black); both DeepONets miss the voltage jumps.*

---

## 1. Problem

Physics-based battery models such as the Single Particle Model (SPM) are accurate but slow to solve repeatedly, for example inside a battery management system, an optimization loop or a large parametric study. We learn the solution operator

$$\mathcal{G}: I(t) \mapsto V(t), \qquad t \in [0, 30\ \text{min}]$$

from simulations, then evaluate it on:

- held-out profiles from the training distribution (**in-distribution test**),
- a new family of current profiles never seen in training (**out-of-distribution, OOD**),
- the same OOD family after fine-tuning on a few examples (**few-shot transfer learning**),
- time grids different from the training grid (**zero-shot change of resolution**, FNO).

## 2. Dataset

| | |
|---|---|
| Physical model | PyBaMM SPM, Chen2020 parameters (5 Ah cell), 25 °C, initial SOC 80 % |
| Simulation | 30-minute discharge, 128 time points |
| Training distribution | 1,000 profiles: constant, step, sinusoidal, random dynamic (250 each) |
| Split | 800 train / 100 validation / 100 test (stratified by family) |
| OOD set | 100 **pulsed** profiles, excluded from training and model selection |
| Solver cost | 255 ms per trajectory on average |

The dataset is versioned with a SHA-256 hash that every notebook checks before use, and all models share the same splits and normalization (`data/normalization.json`).

<p align="center">
<img src="figures/current_profile_examples.png" width="48%"> <img src="figures/dataset_overview.png" width="48%">
</p>

## 3. Models

| Model | Idea | Parameters |
|---|---|---|
| Standard DeepONet | Branch net encodes I(t) at 128 sensors, trunk net encodes t; output is their dot product | 66 k |
| Fourier DeepONet | Same, with 16 Fourier features of t in the trunk to capture fast variations | 70 k |
| FNO | Lifts (I(t), t) to 32 channels, 4 Fourier layers (16 modes) + pointwise paths, projection to V(t) | 140 k |
| FNO (small) | Same FNO with width 16, used to check the effect of model size | 36 k |

All models are trained with the same protocol: MSE on normalized voltages, Adam (lr 1e-3), batch 32, 500 epochs, ReduceLROnPlateau and early stopping on the validation set, seed 42. Physics enters through the PyBaMM training data; no PDE residual is used.

## 4. Results

All errors are RMSE on the physical voltage, in mV, over all trajectories and time points.

### In-distribution test set (100 trajectories)

| Profile family | Standard DeepONet | Fourier DeepONet | **FNO** |
|---|---:|---:|---:|
| constant | 3.75 | 1.29 | **0.37** |
| step | 18.45 | 6.30 | **0.77** |
| sinusoidal | 13.39 | 2.28 | **0.37** |
| random dynamic | 23.32 | 7.68 | **0.74** |
| **all** | 16.41 | 5.14 | **0.60** |

![Test error by profile family](figures/fno_test_family_comparison.png)

### Out-of-distribution (pulsed profiles) and few-shot transfer

| | Standard DeepONet | Fourier DeepONet | **FNO** |
|---|---:|---:|---:|
| OOD RMSE, zero-shot (100 profiles) | 54.33 | 47.98 | **3.31** |
| Held-out OOD RMSE after fine-tuning on N = 5 | 47.34 | 41.33 | **3.00** |
| N = 10 | 48.29 | 39.27 | **2.96** |
| N = 20 | 44.26 | 37.37 | **2.68** |
| N = 40 | 43.79 | 34.49 | **2.38** |

The transfer split (seed 442) uses 40 adaptation, 10 validation and 50 held-out test trajectories from the OOD set; the zero-shot value on those 50 held-out trajectories is 55.28 / 50.60 / 3.23 mV.

![Few-shot transfer learning](figures/fno_transfer_learning.png)

### Is it just model size?

| Model | Parameters | Test RMSE | OOD RMSE |
|---|---:|---:|---:|
| Standard DeepONet | 66 k | 16.41 | 54.33 |
| Fourier DeepONet | 70 k | 5.14 | 47.98 |
| FNO | 140 k | 0.60 | 3.31 |
| **FNO (small)** | **36 k** | **0.69** | **3.29** |

An FNO with fewer parameters than either DeepONet keeps almost the same accuracy.

### Zero-shot change of temporal resolution

The FNO, trained only on 128 points, is evaluated on 64, 256 and 512 points against new PyBaMM references computed on those grids. The DeepONets can be queried at new times through their trunk net, but their branch net always needs the 128 original sensors, so they cannot take a 64-point input.

| Time points | 64 | 128 (training) | 256 | 512 |
|---|---:|---:|---:|---:|
| Standard DeepONet | — | 16.41 | 16.22 | 16.19 |
| Fourier DeepONet | — | 5.14 | 5.03 | 5.04 |
| **FNO** | **1.71** | **0.60** | **0.95** | **1.23** |

![Resolution study](figures/fno_resolution_study.png)

### Computational cost

Mean inference time on CPU (Colab, 2 threads), same machine for all models:

| | PyBaMM SPM | Standard DeepONet | Fourier DeepONet | FNO |
|---|---:|---:|---:|---:|
| 1 trajectory | 255 ms | 0.33 ms | 0.40 ms | 11.5 ms |
| 100 trajectories (batch) | 25.5 s | 0.60 ms | 0.72 ms | 46 ms |
| Speed-up vs PyBaMM (batch) | 1× | ≈ 42,000× | ≈ 36,000× | ≈ 550× |

![Runtime comparison](figures/fno_runtime_comparison.png)

## 5. Conclusions

1. **The FNO is the most accurate surrogate by a wide margin**: about 9× lower error than the Fourier DeepONet in distribution (0.60 vs 5.14 mV) and about 15× lower out of distribution (3.3 vs 48 mV), with no adaptation.
2. **The gain comes from the architecture, not the size.** A 36 k-parameter FNO, smaller than both DeepONets, reaches 0.69 mV in test and 3.3 mV OOD. A likely explanation: Fourier layers act as learned convolutions in time, applied identically at every time step, so a current step produces the same kind of voltage response (an instantaneous ohmic jump followed by a slower relaxation) wherever it occurs in the profile. The DeepONet instead compresses the whole current history into 64 coefficients, which smooths out these jumps and does not transfer to new profile shapes.
3. **Fourier features help the DeepONet but do not close the gap.** They divide the in-distribution error by three, but both DeepONets fail on pulsed profiles (R² ≈ 0.5–0.6), and few-shot fine-tuning only reduces their OOD error by 21–32 %. The FNO is already below the DeepONets' best fine-tuned error without any OOD data.
4. **The FNO is discretization-flexible**: it runs on coarser and finer time grids without retraining, with errors that stay below 2 mV.
5. **All surrogates are much faster than the solver.** The DeepONets are the fastest (~40,000× in batch); the FNO is slower because of its FFTs but still ~550× faster than PyBaMM in batch and ~20× for a single trajectory.

**Limitations.** Results come from a single training seed; the standard DeepONet and the FNO were still improving slightly at epoch 500 (all models had the same 500-epoch budget); inference times depend on the hardware; and the study covers one cell, one temperature and one initial state of charge.

## 6. Repository structure

```
├── notebooks/
│   ├── DataSetGeneration.ipynb   # 1. PyBaMM simulations, splits, normalization
│   ├── DeepONet.ipynb            # 2. Standard and Fourier DeepONet: training, evaluation, transfer
│   └── FNO.ipynb                 # 3. FNO, three-model comparison, resolution study, ablation
├── data/        # battery_dataset.npz (I, V, splits), normalization, metadata
├── models/      # trained checkpoints (*_best.pt, *_last.pt) and configs
│   └── transfer_learning/        # fine-tuned models, N = 5, 10, 20, 40
├── results/     # metrics (CSV), predictions (NPZ), training histories, runtimes
│   └── transfer_learning/
├── figures/     # all figures
├── config.json, environment.json # dataset configuration and software versions
├── requirements.txt              # minimal dependencies
└── requirements_colab_freeze.txt # full environment used on Colab
```

Files are prefixed by model: `deeponet_*` and `fourier_deeponet_*` (DeepONet notebook), `fno_*` (FNO notebook), `comparison_*` (all three models side by side).

## 7. How to run

All trained models are included, so **the notebooks reload them instead of retraining** (a few minutes in total). Deleting a model's `*_last.pt` checkpoint retrains it from scratch.

**Locally**

```bash
git clone https://github.com/alexbuend18/SciML-battery-neural-operators.git
cd SciML-battery-neural-operators
pip install -r requirements.txt
jupyter notebook notebooks/
```

**On Google Colab**: copy the repository to `MyDrive/SciML_Battery_Project/` in Google Drive and open the notebooks from Colab; they detect Colab and mount Drive automatically.

Run the notebooks in order: `DataSetGeneration` → `DeepONet` → `FNO`. The first one reloads the existing dataset; it only needs PyBaMM if the dataset is regenerated.
