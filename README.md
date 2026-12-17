# How much label does minibatch OT lose?

Code and results for a mini-project in 430.758 (002) Generative Diffusion Models, Track D (couplings and straightness).

Minibatch optimal-transport (OT) coupling straightens flow-matching paths. If the OT plan ignores the class, the training noise becomes dependent on the class, while sampling draws the noise independently of it. Cheng and Schwing ("The Curse of Conditions", ICCV 2025) identified this prior skew and fixed it with class-wise OT (C2OT). This project reproduces their two-moons table, measures how much conditioning the skew costs, tests whether it is the whole cause by changing only the sampling noise of trained models, and repairs a class-blind OT model at sampling time without retraining.

## Layout

```
experiments/   one script per experiment; each writes a JSON file to results/
results/       the JSON files behind every number in the report
figures/       make_figures.py (figures and tables) and text_numbers.py (numbers quoted in the text)
data/          MNIST, downloaded on first use (not committed)
```

## Setup

Python 3.11. All commands are run from the repository root.

```
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

The 2-D experiments and the two-moons reproduction run on CPU. The MNIST experiments need a GPU (4 GB is enough); install a CUDA build of PyTorch for them.

## Figures and tables from the committed results

These commands read `results/` and take a few seconds. Outputs are written to `figures/`.

| Item in the report | Command | Output |
|---|---|---|
| Figure 1 (wrong-class mass in 2-D) | `python figures/make_figures.py fig1` | `figures/fig1.pdf` |
| Figure 2 (quality against Euler steps) | `python figures/make_figures.py fig2` | `figures/fig2.pdf` |
| Table 1 (reproduction) and Table 2 (noise intervention) | `python figures/make_figures.py tables` | `figures/tab_*.tex` |
| Every number quoted in the text | `python figures/text_numbers.py` | printed, grouped by section |

## Re-running the experiments

Every script fixes its seeds and writes its result file in `results/`. `c2ot_repro.py`, `explore.py`, `fix.py`, `mnist_prior.py` and `mnist_fix.py` save after each run and skip runs that are already in their result file, so delete that file first to recompute it; the other scripts always recompute.

| Result | Command | Result file | Used in |
|---|---|---|---|
| Lecture 11, Fig. 2 | `python experiments/lecture_repro.py` | `lecture_repro.json` | Sec. 3 |
| Table 1 of Cheng and Schwing | `python experiments/c2ot_repro.py --seeds 0 1 2 3 4 5 6 7 8 9` | `c2ot_repro.json` | Table 1 |
| Same, OT batch split in order | `python experiments/c2ot_repro.py --seeds 0 1 2 --methods ot --no_shuffle` | `c2ot_repro.json` | Sec. 5 |
| 2-D sweeps over OT batch size, label noise, number of classes | `python experiments/explore.py` | `explore.json` | Fig. 1, Sec. 4.1 |
| Same with 20 000 training steps | `python experiments/explore.py --steps 20000 --core` | `explore_20000steps.json` | Sec. 4.1 |
| 2-D noise intervention, KL analysis, network width | `python experiments/causes.py --parts prior kl width` | `causes.json` | Table 2, Sec. 4.2, Sec. 5 |
| 2-D sampling-time repair | `python experiments/fix.py` | `fix.json` | Fig. 2 (a, b), Sec. 4.3, Sec. 5 |
| MNIST, three couplings | `python experiments/mnist.py`<br>`python experiments/mnist.py --seeds 1 --tag _seed1`<br>`python experiments/mnist.py --seeds 2 --tag _seed2` | `mnist.json`, `mnist_seed1.json`, `mnist_seed2.json` | Sec. 4.1 |
| MNIST, class-blind OT over 32 and 512 images | `python experiments/mnist.py --modes ot --pools 32 512 --tag _pool`<br>`python experiments/mnist.py --modes ot --seeds 1 2 --pools 32 512 --tag _pool_s12` | `mnist_pool.json`, `mnist_pool_s12.json` | Sec. 4.1 |
| MNIST, class-wise OT over 512 images | `python experiments/mnist.py --modes classwise --seeds 0 1 2 --pools 512 --tag _cw512` | `mnist_cw512.json` | Sec. 4.1 |
| MNIST, class predicted from the paired noise | `python experiments/mnist_skew.py` | `mnist_skew.json` | Sec. 4.1 |
| MNIST noise intervention | `python experiments/mnist_prior.py --seeds 0 1 2` | `mnist_prior.json` | Table 2, Sec. 4.2 |
| MNIST sampling-time repair | `python experiments/mnist_fix.py --seeds 0 1 2` | `mnist_fix.json` | Fig. 2 (c), Sec. 4.3, Sec. 5 |

Two numbers in Sec. 5 are printed by `mnist_fix.py` and not stored in its JSON file: the norm of the per-class noise mean (1.2) and the feature distance of 2000 real training images (11.8).

## Configuration

The defaults in the scripts are the settings of the report; the table above lists every non-default flag.

| Experiment | Settings |
|---|---|
| 2-D target | 8 Gaussian modes (std 0.3) on a ring of radius 3, K contiguous classes, label noise rho |
| 2-D model and training | MLP, 3 hidden layers of 256 units; 5000 Adam steps, batch 256, learning rate 1e-3 with cosine decay; seeds 0, 1, 2 |
| 2-D evaluation | 20 000 samples per class; 1, 4 and 100 Euler steps; KL on a 40 x 40 grid |
| Two-moons reproduction | official C2OT settings: 20 000 Adam steps, learning rate 3e-4, batch 256, OT over 1024 pairs; 10 000 evaluation samples; seeds 0 to 9 |
| MNIST model and training | 32 x 32, `diffusers` `UNet2DModel` with channels 32/64/64; 3000 steps, batch 128, learning rate 5e-4, EMA; seeds 0, 1, 2 |
| MNIST evaluation | 1, 4 and 50 Euler steps; 100 samples per class (200 in `mnist_fix.py`); a CNN classifier trained with seed 0 (98.7% test accuracy) |

## Runtime

Measured on an Intel i5-10400 and a GTX 1050 Ti (4 GB).

- Two-moons reproduction: about 50 minutes per seed on CPU for the three methods together.
- MNIST: 13 to 18 minutes per trained model on the GPU.
- `mnist_fix.py` saves its nine models to `results/ckpt/` (not committed) and reuses them.

## Known differences from the reproduced sources

- The adaptive solver is SciPy's RK45, not torchdyn's dopri5, so the number of function evaluations is not exactly comparable with the paper.
- Each 1024-pair OT batch is shuffled before it is split into four training batches; `--no_shuffle` gives the official behaviour.
- The lecture slide does not state the scale and noise of its two moons; `lecture_repro.py` uses values chosen to match the slide's independent and full-OT costs.
- The MNIST "feature distance" is a Fréchet distance in the features of the project's own classifier. It is a relative score and not FID.

## Use of generative AI

Claude Code (Anthropic) wrote the experiment and plotting code and drafted the report. The report states this in its own disclosure paragraph.

## References

- H. K. Cheng, A. Schwing. The curse of conditions: analyzing and improving optimal transport for conditional flow-based generation. ICCV, 2025. Official code: https://github.com/hkchengrex/C2OT
- A. Tong et al. Improving and generalizing flow-based generative models with minibatch optimal transport. TMLR, 2024.
- A.-A. Pooladian et al. Multisample flow matching: straightening flows with minibatch couplings. ICML, 2023.
- Y. Lipman et al. Flow matching for generative modeling. ICLR, 2023.
