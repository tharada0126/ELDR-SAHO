# ELDR / fELDR: Pairwise ranking surrogate model for SAEAs

This repository contains the MATLAB code used for the experiments in the following two papers.

| Short name | Paper |
|---|---|
| **CAIS** | T. Harada, "A pairwise ranking estimation model for surrogate-assisted evolutionary algorithms," *Complex & Intelligent Systems*, 2023. [doi:10.1007/s40747-023-01113-4](https://doi.org/10.1007/s40747-023-01113-4) |
| **EI** | T. Harada, "Fast implementation of extreme learning machine-based directRanker for surrogate-assisted evolutionary algorithms," *Evolutionary Intelligence*, 18:19, 2025. [doi:10.1007/s12065-024-01005-7](https://doi.org/10.1007/s12065-024-01005-7) |

## Requirements

- MATLAB (the experiments in the papers used R2019a)
- Statistics and Machine Learning Toolbox (`lhsdesign`, `corr`, `tiedrank`, `ranksum`)
- Parallel Computing Toolbox (for `parfor`; without it, the loops run sequentially)
- RankSVM MEX file. `RankSVM.mexw64` (Windows) and `RankSVM.mexmaci64` (macOS) are included. On other platforms, build it with `mex RankSVM.cpp`.

## Setup

The CEC 2005 benchmark functions (F10, F16, F19) `load` their shift vectors and rotation matrices from the `.mat` files in `test function matlab files/`. Add this folder to the MATLAB path before running any experiment:

```matlab
addpath("test function matlab files");
```

Problem names in the code map to the papers as follows:

| Name in the code | Name in the papers |
|---|---|
| `"Ellipsoid"`, `"Rosenbrock"`, `"Ackley"`, `"Griewank"`, `"Rastrigin"` | Same |
| `"cec05_func-10"` / `"cec05_func-16"` / `"cec05_func-19"` | CEC 2005 F10 / F16 / F19 |

## Files

| Category | File | Description |
|---|---|---|
| Surrogate models | `ELDR.m` | Original ELDR (trained on all expanded pairs, O(N²L²)) |
| | `fELDR.m` | Fast ELDR. `Train` implements Eq. (4) of the EI paper (O(NL²)); `CalcScore` implements the pointwise score of Eq. (5) |
| | `ActivationFunction.m` | Activation functions (sigmoid / gaussian / multiquadric) |
| | `RBF.m`, `RBF_eval.m` | RBF (cubic) for comparison |
| | `GetSVMRank_FAST.m`, `RankSVM.cpp`, `RankSVM.mex*` | RankSVM for comparison |
| | `wELDR.m` | ELDR variant used by `ELDR_SAHO.m` (not used in the papers; see Note 1) |
| SAEAs | `SAHO.m` | SAHO with an RBF surrogate (compared method) |
| | `ELDR_SAHO_CAIS.m` | **ELDR-SAHO of the CAIS paper** (Algorithms 2–4) |
| | `fELDR_SAHO_only_train.m` | "fELDR-SAHO (only training)" in the EI paper |
| | `fELDR_SAHO.m` | "fELDR-SAHO" in the EI paper (fast training + pointwise score) |
| | `ELDR_SAHO.m` | Later revision made after the CAIS paper; its settings differ from the paper (see Note 1) |
| Benchmarks | `FITNESS.m` | Ellipsoid, Rosenbrock, Ackley, Griewank, Rastrigin |
| | `benchmark_func_mod.m`, `test function matlab files/` | CEC 2005 benchmark functions |
| | `variable_domain.m` | Search domain of each problem |
| Utilities | `kendall_tau.m` | Kendall's rank correlation coefficient τ |

## Mapping between experiments and programs

### CAIS paper (ELDR / ELDR-SAHO)

| Experiment in the paper | Program | Output |
|---|---|---|
| Generation of the training/test datasets (20 sets, LHS) | `SurrogatePerformance.m` (first part) | `global_train_data/` |
| Preliminary experiment: hyperparameter comparison (3 activation functions × C = 2⁻⁵ to 2⁵ × L = d+1 to 10d+1, d = 20, 100, N_train = 2d, 5d) | `SurrogatePerformance.m` | `global_surrogate_performance_time/*.mat`, `Time-global/Accuracy-*.csv` |
| Fig. 3: performance metric PM(s_i) (Eq. (10)) | `calc_performance_metric.m` | `PerformanceMetric-*.csv` (see Note 3) |
| Table 2: Kendall's τ of ELDR, RBF, and RankSVM | `summarize_accuracy.m` | `acc_result.csv` (see Note 2) |
| Fig. 4: training time | `SurrogatePerformance.m` (recorded in `*_time.mat`) | `Time-global/Time-*.csv` |
| Table 3 / Fig. 5: comparison of ELDR-SAHO with other SAEAs (20 runs) | `Exp_ELDR_SAHO.m` → `ELDR_SAHO_CAIS.m` (see Note 1) | `../results/ELDR_SAHO/` |
| Compared method SAHO | `Exp_SAHO.m` → `SAHO.m` | `../results/SAHO_acc/` |
| Compared methods GORS-SSLPSO, FSAPSO, SHPSO, CA-LLSO | Not included (the public implementations in footnotes 1–4 of the paper were used) | — |

The model selection of ELDR-SAHO (Algorithm 4) is at about lines 270–320 of `ELDR_SAHO_CAIS.m`. The neighboring samples are split 80:20. The surrogate with the higher Kendall's τ on the validation data is used: either Gaussian (L = 10d+1, C = 2⁻³) or Multiquadric (L = 2d+1, C = 2⁻⁵).

### EI paper (fELDR)

| Experiment in the paper | Program | Output |
|---|---|---|
| Fast training method (Eq. (4)) and pointwise score (Eq. (5)) | `fELDR.m` | — |
| Experiment 1 / Table 1, Figs. 1–4: training time, RR, and MR of ELDR and fELDR | `fELDR_eval.m` (reads `global_train_data/`) | `fELDR_test/*.csv`. The summary `fELDR_test/table.tex` matches Table 1 (see Note 4) |
| Experiment 2 / Table 2: execution time of the whole SAEA | `Test_ELDR_SAHO.m` (see Note 5) | Standard output |
| &nbsp;&nbsp;└ ELDR-SAHO column | `ELDR_SAHO_CAIS.m` | |
| &nbsp;&nbsp;└ fELDR-SAHO (only training) column | `fELDR_SAHO_only_train.m` (only `ELDR` is replaced with `fELDR`) | |
| &nbsp;&nbsp;└ fELDR-SAHO column | `fELDR_SAHO.m` (additionally, pairwise `Predict` calls are replaced with differences of `CalcScore`) | |

## How to run

```matlab
addpath("test function matlab files");

% CAIS: preliminary experiments (data generation, accuracy, training time)
% Create the output folders first
mkdir global_train_data; mkdir global_surrogate_performance_time; mkdir Time-global; mkdir global_plot;
SurrogatePerformance
calc_performance_metric   % Fig. 3 (see Note 3)
summarize_accuracy        % Table 2 (see Note 2)

% CAIS: comparison of SAEAs (Table 3)
% Create ../results/ELDR_SAHO/ and ../results/SAHO_acc/ first
Exp_ELDR_SAHO
Exp_SAHO

% EI: Experiment 1 (Table 1); requires global_train_data/
fELDR_eval

% EI: Experiment 2 (Table 2)
Test_ELDR_SAHO
```

`global_train_data/` is generated with LHS and uniform random sampling, so regenerating it produces data that differ from those used in the papers. It is not included in this repository because it is about 670 MB.

## Notes: differences between the papers and the current code

1. **`Exp_ELDR_SAHO.m` calls `ELDR_SAHO.m`, but `ELDR_SAHO.m` was modified after the CAIS paper.** It now uses `wELDR` (L = number of training samples, C = 2⁵ for Gaussian), which is not the setting of the CAIS paper. To reproduce Table 3, change the call in `Exp_ELDR_SAHO.m` to `ELDR_SAHO_CAIS(problem, d, maxfe)`.
2. **`summarize_accuracy.m` was later modified for a different experiment.** It now reads the `ELDR2-*` results (L = N_train − 1) and writes `acc_result_ELDR2.csv`. `acc_result.csv`, which matches Table 2, was written by the earlier version. Its columns are: problem, d, N_train, ELDR (GAU), ELDR (MQ), RBF, two test symbols, RankSVM, two test symbols. The ELDR (SIG) column of Table 2 is not in this file.
3. **`calc_performance_metric.m` reads `global_surrogate_performance_cec05/`.** This folder was produced by running `SurrogatePerformance.m` with a different output folder (`dname`). The remaining `PerformanceMetric-*.csv` values do not match Fig. 3. The (Python) scripts used to draw Figs. 3–5 are not included in this repository.
4. **`fELDR_eval.m` differs from the EI paper as follows.**
   - The regularization coefficient is `C = 2^-3` in the code, whereas the paper states C = 2⁰.
   - In the paper, MR is the match ratio of the trained output weights β. The code instead computes the match ratio of the predicted rankings of the test data (`Diff-*.csv`).
   - The values in Table 1 (`table.tex`) are medians over 20 runs, although the paper says "average".
5. **`Test_ELDR_SAHO.m` needs a fix before rerunning.** `problems1` is finally overwritten with `["Ellipsoid", "Ackley", "Griewank"]`. Edit it to run all five problems.

## Third-party code

The following files are third-party code or are based on it. Check the respective licenses before redistribution.

- `SAHO.m`: implementation of SAHO provided by Pan et al. `ELDR_SAHO*.m` and `fELDR_SAHO*.m` are based on it.
- `RBF.m`, `RBF_eval.m`: surrogate model toolbox by Juliane Mueller (Copyright (c) 2012).
- `benchmark_func_mod.m`, `test function matlab files/`: CEC 2005 benchmark by J. J. Liang and P. N. Suganthan. `benchmark_func_mod.m` is modified to return a function handle.
- `RankSVM.cpp`, `GetSVMRank_FAST.m`: RankSVM implementation (source not stated).

## Acknowledgments

This work was supported by JSPS KAKENHI Grant Number 21K17826.
