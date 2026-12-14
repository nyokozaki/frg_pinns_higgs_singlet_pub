# FRG–PINN for the Higgs–singlet model

Code accompanying *Nonperturbative functional renormalization group for Higgs–singlet models with physics-informed neural networks* by Norimi Yokozaki.

The benchmarks solve the Wetterich flow for the effective potential of the $Z_2$-symmetric real-singlet extension and its Higgs-only reduction. Both the grid and PINN solvers use the matched spatial-Litim UV boundary, with the finite-cutoff vacuum shifts of the mass and quartic couplings and the finite-temperature shell integral. The `lpa-prime` option uses the local static spatial projections of the scalar anomalous dimensions. The `lpa` option sets them to zero. The default UV scale is $k_{\rm UV}=150e^2$ GeV, and the examples use finite IR endpoints of 150 or 100 GeV.

| Directory | Entry point |
| --- | --- |
| `frg_pinns_higgs_singlet/` | Two-field PINN training, stitched potentials, axis cuts and the $O(3)$ bounce |
| `frg_pinns_higgs_only/` | Higgs-only PINN training and diagnostics |
| `frg_discrete/` | Grid benchmarks, including the SciPy and Julia Crank–Nicolson solvers and the Julia Chebyshev cross-check |
| `tests/` | Numerical and symbolic checks of the UV matching and Litim kernels |

## Installation

Keep the directory structure so the PINNs can import the Litim routines shared with the grid solvers. Use Python 3.11 or later.

```bash
python -m pip install -r requirements.txt
```

The PINN training examples use CUDA. Install a CUDA-enabled PyTorch build for GPU training or pass `--device cpu` to use the CPU. The Julia benchmark commands require `julia` on `PATH` and use Julia standard libraries. The bounce plot requires `cosmoTransitions`, which can be installed with `python -m pip install cosmoTransitions`.

## Trained models

Download the model weights, run settings, and loss histories from the [v2.0 release](https://github.com/nyokozaki/frg_pinns_higgs_singlet_pub/releases/tag/v2.0). Extract the ZIP archives from the repository root. The plot commands below use the extracted run directories and can be run directly with the downloaded weights.

## Grid benchmarks

Run these commands from the repository root. A small SciPy example generates a solution array and a PDF.

```bash
python frg_discrete/plot_matched_benchmarks.py higgs --temperature 200 \
    --n-field 21 --n-t 40 --figure-dir figures
```

For the four-panel grid benchmarks, generate both IR endpoints first. The Julia marching outputs are saved in `frg_discrete/results_appendix_def/julia_march/`. The 100 GeV endpoint uses 91 points in each field direction and 97 time steps by default.

```bash
for model in higgs singlet; do
    for temperature in 100 200; do
        python frg_discrete/plot_matched_benchmarks.py "$model" \
            --julia --temperature "$temperature" --n-field 41 --n-t 80
        python frg_discrete/plot_matched_benchmarks.py "$model" \
            --julia --temperature "$temperature" --k-ir 100
    done
done
python frg_discrete/plot_matched_benchmarks.py higgs --julia --k-ir 100 \
    --compare --figure-dir figures
for temperature in 100 200; do
    python frg_discrete/plot_matched_benchmarks.py singlet --julia \
        --temperature "$temperature" --k-ir 100 --compare --figure-dir figures
done
```

The two-field global Newton solve is in `frg_discrete/frg_discrete4_main/sciml/solve.jl`. Use `prepare_case.py --out` in the same directory to export a SciPy marching result and `check_results.py --out` to compare the Julia output against it. The tensor-product Chebyshev comparison uses the 100 GeV-temperature Julia marching output at $k_{\rm IR}=150$ GeV as its reference. Run the following after generating the grid benchmarks.

```bash
mkdir -p figures
python frg_discrete/frg_discrete4_main/sciml/spectral.py \
    --out frg_discrete/results_appendix_def/chebyshev_T100 \
    --case 25 80 --plot-case 25 80 --figure figures/chebyshev_vs_cn_T100.pdf
```

## Higgs-only PINN

The benchmark PINN objective combines the PDE residual, derivative consistency, UV and inter-block boundary conditions, and overlap losses. This objective is used for both PINN models below.

The examples use 6,000 epochs per block, uniform RG-time sampling and four Higgs field windows at $k_{\rm IR}=150$ GeV or eight at $100$ GeV. Each model has two RG-time blocks.

```bash
cd frg_pinns_higgs_only
for ir in 150 100; do
    blocks=4
    if [ "$ir" = 100 ]; then blocks=8; fi
    for temperature in 100 200; do
        tag="litim_kIR${ir}_T${temperature}"
        python train_networks.py rho --k-ir "$ir" --temperature "$temperature" \
            --truncation lpa-prime --n-rho-blocks "$blocks" --t-sampling uniform \
            --epochs 6000 --device cuda --tag "$tag"
        MPLBACKEND=Agg python show_UV1D.py --device cpu --tag "$tag"
    done
done
cd ..
```

Each `data_UV_<tag>/` contains a `run_config.json`, model weights, checkpoints and loss histories. The plotting command writes `potential.png`, `losses.png`, `residual.png` and `residual_slices.png` there. Resume training with the same tag and run settings.

`--no-loss-ext` is accepted for compatibility with earlier training commands. The matched Higgs-only solver always omits the extra coupling penalties.

## Higgs–singlet PINN and bounce

The two-field benchmarks use two RG-time blocks, uniform RG-time sampling and $k_{\rm IR}=150$ GeV. The $4\times4$ grid uses 6,000 FRG steps per block. The $3\times3$ grid uses 2,000 steps of perturbative pretraining followed by 5,000 FRG steps per block.

```bash
cd frg_pinns_higgs_singlet
for temperature in 100 200; do
    direct_dir="data_UV_2D_litim_T${temperature}.0_lpa-prime_4x4_tuniform"
    pretrain_dir="data_UV_2D_litim_T${temperature}.0_lpa-prime_3x3_tuniform_pretrain2000"
    python train_networks.py 2D --k-ir 150 --temperature "$temperature" \
        --truncation lpa-prime --n-rho-blocks 4 --n-sigma-blocks 4 \
        --t-sampling uniform --epochs 6000 --device cuda --out-dir "$direct_dir"
    python train_networks.py 2D --k-ir 150 --temperature "$temperature" \
        --truncation lpa-prime --n-rho-blocks 3 --n-sigma-blocks 3 \
        --t-sampling uniform --pretrain-epochs 2000 --epochs 5000 \
        --device cuda --out-dir "$pretrain_dir"
    for data_dir in "$direct_dir" "$pretrain_dir"; do
        MPLBACKEND=Agg python show_UV2D.py --device cpu --data-dir "$data_dir" \
            --out-dir "../figures/$data_dir"
    done
done
cd ..
```

The `litim_settings.json` records the temperature, truncation, IR endpoint, field grid, RG-time sampling and pretraining settings. Repeat the training command with the same settings and epoch count to resume. Use a fresh output directory for a new run. To inspect pretraining by itself, run the $3\times3$ command with `--epochs 0` and a separate `--out-dir`. Run `python compare_pretrained_potential.py --data-dir <run-directory>` from `frg_pinns_higgs_singlet/` to save the comparison PDF and error CSV in that directory.

The $T=100$ GeV continuation in the paper runs another 5,000 FRG steps per block, with a new SOAP schedule starting at $3\times10^{-4}$. Additional training uses a POSIX file lock. Run these commands from the repository root.

```bash
first_run=frg_pinns_higgs_singlet/data_UV_2D_litim_T100.0_lpa-prime_3x3_tuniform_pretrain2000
continued_run="${first_run}_add5000"
python frg_pinns_higgs_singlet/train_networks.py 2D \
    --continue-from "$first_run" --out-dir "$continued_run" \
    --epochs 5000 --continue-lr 3e-4 --device cuda
MPLBACKEND=Agg python frg_pinns_higgs_singlet/show_UV2D.py \
    --data-dir "$continued_run" --device cpu --out-dir figures/pinn_T100_add5000
```

The continuation writes its checkpoints and settings to the output directory. Repeat the same command to resume an interrupted continuation.

The paper's two-field infrared potential and bounce use the $T=100$ GeV $4\times4$ run trained without pretraining. Run the following from the repository root.

```bash
python frg_pinns_higgs_singlet/plot_litim_bounce.py \
    --data-dir frg_pinns_higgs_singlet/data_UV_2D_litim_T100.0_lpa-prime_4x4_tuniform \
    --out figures/pinn_bounce_T100_litim_kIR150.pdf \
    --potential-out figures/pinn_potential_T100_litim_kIR150.pdf
```

The bounce script refines the PINN trajectory by solving the coupled radial equations and reports the barrier height and $S_3/T$ for the PINN and Arnold–Espinosa potentials.

## Verification

```bash
python -m pip install sympy mpmath
python tests/verify_vacuum_matching.py
python tests/verify_thermal_cutoffs.py
python tests/verify_discrete_appendix_def.py
python tests/verify_2d_pretraining.py
```

## License

MIT. See [LICENSE](LICENSE) for the terms and the SOAP optimizer attribution.
