# FRCO / FRCO-PC vs model-heterogeneous FL baselines (v5 draft)

This replaces `FRCO/code`. It compares **FRCO** (Algorithm 1, v5) and **FRCO-PC(ζ)**
(Algorithm 2) with 12 baselines for model-heterogeneous FL. It measures convergence,
**participation gain (PG)**, accuracy, fairness, communication and compute, and robustness.
It logs everything needed to answer reviewer questions **without re-running**.

```bash
pip install -r requirements.txt
python -m pytest -q tests/                                  # ~10 min on CPU
python run_sweep.py configs/sweeps/smoke.yaml --jobs 2      # every method/option on fake data
python run_sweep.py configs/sweeps/calibrate.yaml --jobs 4 --gpus 0,1,2,3   # pick lr / lambda first
python run_sweep.py configs/sweeps/main.yaml --jobs 4 --gpus 0,1,2,3
python -m analysis.aggregate results/main                   # tables (md + LaTeX) and figures
python -m synthetic.run_synthetic                           # exact checks of the theory (~3 min CPU)
```

## Methods (`frco/algorithms/`)

| family | method | shares | reference |
|---|---|---|---|
| ours | `frco` | θ_i up (server evaluates φ_i on A), ψ down | Alg. 1 |
| | `frco_pc` (ζ; safeguard `none` / `certified` = Alg. 2 line 8, with ablations `gate` / `backtrack`) | same | Alg. 2 |
| none | `local_only` | nothing; the solo reference of every PG | |
| parameter sharing | `tier_fedavg` | FedAvg inside each architecture group | McMahan et al. 2017 |
| | `fml` | a small shared "meme" model, mutual learning | Shen et al. 2020 |
| public data: logits | `feddf` | group FedAvg + ensemble distillation on A | Lin et al., NeurIPS 2020 |
| | `fedmd` | logits on A, digest (L1) + revisit | Li & Wang 2019 |
| | `dsfl` | soft labels, entropy-reduction aggregation | Itahara et al., TMC 2021 |
| | `ktpfl` | personalised soft labels via a coefficient matrix\* | Zhang et al., NeurIPS 2021 |
| public data: representations | `fedhenn` | normalised representation kernels (CKA-type) | Makhija et al., ICML 2022 |
| class statistics (no public data) | `fd` | per-class mean logits | Jeong et al. 2018 |
| | `fedproto` | per-class feature prototypes | Tan et al., AAAI 2022 |
| | `fedgh` | prototypes → server-trained global header | Yi et al., ACM MM 2023 |
| | `fedtgp` | trainable global prototypes, adaptive margin | Zhang et al., AAAI 2024 |

\*Each docstring states its simplifications. The main ones:
* KT-pFL updates its coefficient matrix with a server-side objective rather than the
  clients' post-distillation gradients.
* FedHeNN uses a constant weight instead of the paper's increasing schedule.
* FedMD skips the labelled public pre-training stage, because A is unlabelled for every method.

Fairness choices:
* Every method takes the same local step: risk direction `(1/K)(∇CE + wd·θ)` with step η, as
  in Theorem 9's matched comparison. Public-data distillation steps use their own Adam
  optimiser, as in the original papers.
* All runs use the same Θ⁰ and the same minibatch sequence.
* `main.yaml` sets `feature_dim: 128`, so every method trains identical architectures and
  FedProto, FedGH and FedTGP can share feature-space objects, as in HtFLlib.

HeteroFL / FedRolex (nested width sub-models) need architectures from one width family, so they
don't fit the ResNet / MobileNet / ShuffleNet setting. They are not included.

## Comparisons that strengthen the paper (`configs/sweeps/`)

| sweep | runs | what it shows | claim it supports or tests |
|---|---|---|---|
| `main` | 228 | 19 configurations (14 methods; 4 FRCO-PC variants; solo at 3 step sizes) on CIFAR-10/100, α ∈ {0.1, 0.5}, 3 seeds | headline accuracy, convergence, PG (matched and tuned solo), fairness, comm/compute |
| `pathological` | 90 | 2-classes-per-client shards and IID control | gains are not specific to Dirichlet skew; IID is the "nothing to learn" case (Prop 5a) |
| `zeta`, `zeta_paper` | 108 + 48 | ζ ∈ [0, 1], safeguards, EMA projection, **FRCO at λ(1−ζ)** paired runs | Thm 7 (same endpoint), the transient benefit of projection (open question in §6.6), Prop 4 (projection bias) |
| `lambda` | 96 | coupling strength for FRCO and FRCO-PC | Thm 6 window of beneficial coupling; Cor 2 (safeguard never below solo) |
| `scaling_K` | 96 | K ∈ {5, 10, 20, 50}, fixed λ vs fixed Γ = Kλ | §5.5: λ ∝ 1/K keeps the gain |
| `local_steps` | 63 | E ∈ {1, 5, 20} | Remark 3 (finite optimal E, stale-target mismatch) |
| `participation` | 99 | 20 clients, 20 / 50 / 100 % per round (solo clients also train only when sampled, so compute is matched) | practicality; not covered by the analysis |
| `byzantine` | 210 | 0 / 20 / 40 % malicious clients; corrupted uploads or label flips | **Cor 2**: FRCO-PC with the safeguard keeps solo progress for any target. Metrics are on honest clients only. |
| `reference_set` | 216 | A in-distribution vs OOD (CIFAR-100 images) vs noise, m ∈ {100, 500, 2000} | Prop 3 / Thm 6: the reference set is a design variable (visibility of soft directions) |
| `calibrate` | 40 | (lr, λ) stability grid | run first: FRCO needs η ≤ 1/β, and β grows with λ·m |

Metrics in every run:
* **Convergence:** local risk R_i(θ_iᵗ) every round; L̃; ‖∇L̃‖² and ‖∇L̃_ζ‖² (Thm 1/7 quantities); consensus gap Σ‖φ_i − ψ̄‖²; ψ drift (eq. consensus, O(1/T)); cos(u_i, w_i) (Lemma 6); per-step conflict fraction, α and removed norm.
* **PG:** client-wise PG_i via rounds-to-target, worst-client PG (paper definition), horizon and fit exponents, PG on accuracy; against both matched-step and tuned solo.
* **Accuracy:** personalised (re-weighted to each client's label mix), global, balanced, own-class, worst-class, ensemble.
* **Fairness:** min, 10th percentile and std of client accuracy; Jain's index; % of clients at least as good as solo (individual rationality); per-tier accuracy.
* **Calibration:** ECE.
* **Cost:** cumulative upload/download bytes (FRCO also logs the bytes it would have sent with
  prediction upload, FRCO-P, which gives the same iterates; with parameter upload, FRCO sends
  far more than the logit/prototype methods, so report both); client GFLOPs (MAC-counted forward + backward, including FRCO's pass on A and FML's meme model); server GFLOPs; wall time per round; peak GPU memory. Plus rounds, bytes and FLOPs to reach 95% of solo accuracy.

## Logging, checkpoints and resuming (`frco/logger.py`)

Long runs can be interrupted, and reviewers ask for statistics nobody tabulated. Every run
directory therefore holds:

| file | content | written |
|---|---|---|
| `rounds.jsonl`, `clients.jsonl`, `steps.jsonl` | global / per-client / per-local-step statistics | every round, flushed + fsync'ed |
| `events.jsonl` | start, checkpoint, resume, diverged, preempted, finished | on event |
| `dumps/rXXXXX.npz` | per-client test confusion matrices, calibration histograms, test predictions + confidences, predictions on A, local risks; full test logits at the end | every test round (`test_every`) |
| `ckpt/latest.pt` | models, momentum, method state, cost/comm counters, RNG states | every `ckpt_every` rounds, atomically |
| `ckpt/rXXXXX.pt`, `final_models.pt` | fp16 model snapshots | milestones (`keep_milestones`) and the end |
| `meta.json`, `config.yaml` | config, config hash, host, GPU, torch, git commit | at start |
| `progress.json` | heartbeat with ETA and last metrics | every evaluation |
| `*.csv`, `final.json` | CSV copies; completion marker and summary | at checkpoints / end |

* **Resume:** re-running the same command (or the same sweep) continues from the last
  checkpoint. Rows logged after it are dropped, so nothing is duplicated.
  * Batches and augmentation are derived from (seed, client, round), so the resumed run sees
    exactly the batches it would have seen. Tested: `kill -9` and SIGTERM in the middle of a
    run both give bit-identical final metrics to an uninterrupted run (CPU).
  * SIGTERM / SIGINT / SIGUSR1, e.g. from SLURM preemption, checkpoint after the current
    round and exit with code 143; resubmitting resumes.
  * A changed config refuses to resume (config-hash check). Increasing `num_rounds` extends a
    finished run.
* **Partial results:** `python -m analysis.aggregate <dir> --include-partial` analyses runs
  that are still going or were killed.
* **New statistics during a rebuttal:**
  * `analysis/from_dumps.py` recomputes metrics from the raw dumps: any re-weighted or
    balanced accuracy, ECE with any binning, pairwise client agreement on test, ensembles of
    any client subset, consensus gap.
  * `analysis/eval_checkpoint.py` reloads saved models and evaluates a new metric, for
    example noise corruption or OOD confidence. Add new functions to its `METRICS`.

Disk: about 0.1–0.5 MB per test round per run for CIFAR-10 (more with CIFAR-100 logits), plus
model snapshots (~200 MB fp16 for the paper architectures, K = 10). Set
`dump_test_preds: false` or drop `keep_milestones` if space is tight.

## Analysis (`analysis/aggregate.py`)

`table_{matched,tuned}.{md,tex}` gives one row per method and setting with mean ± std over
seeds, using the columns above. The LaTeX uses booktabs. Figures:
* `fig_convergence_*`: one row per method family, with Solo and FRCO as dashed references, so
  no panel exceeds 8 colours.
* `fig_efficiency_*`: accuracy vs round, vs communicated GB and vs client TFLOP.
* `fig_pg_{matched,tuned}`
* `fig_fairness_*`: per-client accuracy and gain over solo.
* `fig_vs_<param>_*`: auto-detected swept parameters, such as Byzantine fraction,
  participation, m, K, E and λ.
* `fig_zeta_*`
* `fig_conflict_*`

PG estimators (`analysis/pg.py`): v5 defines PG = log(1/q_alg)/log(1/q_solo). From a shared Θ⁰
this equals T_solo(ρ)/T_alg(ρ), the ratio of rounds to reduce the excess local risk to ρ·E₀.
Results are reported for several ρ, with censoring flags. The paper's worst-client PG is
max_i T_solo,i / max_i T_alg,i. Horizon and log-linear exponent ratios serve as robustness checks.

## Exact quadratic checks (`synthetic/`, from the previous version)

| check | result |
|---|---|
| Example 1 | PG = 16.0 (s = 10⁻²) and 157.9 (s = 10⁻³): exact, closed form and measured all agree with the draft |
| PG vs Γ, by structure of soft directions | complementary 11–21 > random 2.5–6.7 > overlapping ≈ 1.9 > invisible 1.0 > none 0 |
| scaling λ with 1/K | keeps the gain as K grows |
| FRCO-PC(ζ) endpoint | converges to argmin L̃_{(1−ζ)λ} (Thm 7c) |
| projection vs FRCO at λ(1−ζ) | projection reaches that same endpoint faster: joint PG 10.9 vs 5.4–6.2 at ζ = 0.5 |
| `certified` safeguard (Alg. 2 line 8, true L_R) | never increases any client's risk, even under adversarial targets (Cor 2); the `gate` ablation does not have this property |
| stochastic gradients, ζ > 0 | the error floor plateaus (Prop 4); an EMA projection removes most of the plateau |

## Step size (why a fixed lr diverges)

FRCO's analysis needs η ≤ 1/β with β = L_R/K + λL_φ² (Lemma 3), and η ≤ (1−ζ)/β_ζ for
FRCO-PC with ζ ∈ (0, 1) (Thm 7). The penalty is summed over m = 500 reference points, so
L_φ² is large. Measured at initialisation with λ = 10⁻³, λL_φ² is about 180 (ResNet-18),
230 (ShuffleNetV2) and 1400 (MobileNetV2). A fixed lr = 0.2 is therefore 35–280× too large and
diverges in the first round.

`lr_rule: auto_client` (default) bounds the step for the curvature the coupling adds. Every
`beta_every` rounds it estimates c_i = λL_φ,i² (top eigenvalue of the consensus term's
Hessian, by power iteration on `beta_ref_samples` points of A, running max) and sets
η_i = min(lr, lr_safety / c_i). The risk curvature L_R/K is not included: Solo and every
baseline train at the nominal lr without an L_R-based limit, and FRCO is treated the same on
its risk. For ζ ∈ (0, 1) the consensus part of Theorem 7's (1−ζ)/β_ζ is the same bound. v5's
"Fair step sizes" paragraph allows per-client steps; `auto_common` uses one η = min_i η_i, as in
Algorithm 1 as written, and `fixed` disables the rule. η_i and c_i (`lr_i`, `beta_i`) are
logged per client.

The default λ is now 10⁻⁵ (summed units), which leaves ResNet-18 and ShuffleNetV2 at the full
nominal step and MobileNetV2 at about 0.03. At λ = 10⁻³ MobileNetV2's allowed step is so small
(≈ 3·10⁻⁴) that it barely trains. Choose λ with `calibrate.yaml`, which logs which λ
leaves a usable step for every architecture. Under the matched comparison, Solo trains at the
nominal lr while FRCO clients may take smaller steps: that is the price of coupling noted in
Remark 6(i). The tuned-solo PG is unaffected.

## The safeguard (Algorithm 2, line 8)

`safeguard: certified` is the paper's rule, α = min{1, α*} with
α* = (K − L_R η)⟨u, Π_u(w)⟩ / (L_R η ‖Π_u(w)‖²), applied only when ζ = 1 (a
safeguard with ζ < 1 is rejected, as in Algorithm 2). L_R is unknown for deep nets, so
`L_R: auto` estimates it per client: Hessian power iteration on a minibatch (5 steps,
warm-started), times `L_R_safety` = 2, running maximum over the run. With an estimated
L_R the update is the paper's rule, but Corollary 2's certificate assumes the true
global constant and exact gradients, so report it as "safeguard with estimated L_R". If
η > K/L_R the certified bonus is empty and the rule switches the consensus off (logged
as `safeguard_infeasible`). Each round's estimate (`L_R_estimate`), the value in use
(`L_R`) and the fraction of steps with α < 1 (`alpha_lt1`) are logged in `steps.jsonl`.

`gate` (α ∈ {0, 1}, the L_R → 0 limit) and `backtrack` (minibatch line search,
Remark 6(iii)) are ablations, not the paper's rule. In the quadratic suite `gate`
increases client risk under adversarial targets.

## Defaults and caveats

* `lr = 0.2` (nominal) and `λ = 10⁻⁵` (summed penalty) were not tuned on CIFAR here. Run
  `calibrate.yaml` first. Runs whose iterates become non-finite stop and are marked
  `diverged`.
* PG on deep nets is an empirical proxy: the curves are not geometric. Report several ρ and
  the horizon estimator.
* FedProto falls back to per-tier prototypes when `feature_dim: 0`.
