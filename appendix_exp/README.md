# Appendix experiments

Scripts behind Fig. 8 (Appendix A.2.2) and Tables 8–12 (Appendix A.5–A.8). They import from
`src/` and `ablation/` without modifying them and write under `artifacts/appendix/`. Output
files, protocol decisions and statistics for each experiment are in the collapsed sections
under [Details](#details).

## Setup

Run from the repository root in the `sketch_intent` environment of the
[top-level README](../README.md). The inputs are `data/SketchIntent-292/`, the three prediction
folders in `model_outputs/` listed in [`src/eval/config.py`](../src/eval/config.py), and, for
Fig. 8 and Tab. 12, `ablation/out/motion_eval.csv` from `python ablation/run_motion.py`.

```bash
python -m pytest appendix_exp/tests -q   # tests needing FreeCAD or the data skip without them
```

## Experiments

| Paper | Question | Numbers in `artifacts/appendix/…` | Time |
|---|---|---|---|
| Fig. 8 (A.2.2) | How much do individual human pairs differ, beyond the best-reference aggregation? | `human_pairwise/`: `human_pairwise_summary.csv`, `figures/human_pairwise_vs_bestref.pdf` | 5 s |
| Tab. 8 (A.5) | Do the local metrics predict FreeCAD's behaviour under finite edits? | `finite_edit/`: `correlations.csv`, `failure_summary.csv` | 8 min |
| Tab. 9 (A.6) | Are the metrics stable under other primitive parameterizations? | `parameterization/`: `summary_by_setting.csv` | 8 min |
| Tab. 10 (A.7) | How far do the metrics move under other admissible responses than the minimum-norm one? | `pseudoinverse/`: `sensitivity_summary.csv` | 30 min |
| Tab. 11 (A.7) | Does FreeCAD's small-edit response match the minimum-norm prediction? | `pseudoinverse/`: `finite_anchor_table.csv` | 3 min |
| Tab. 12 (A.8) | Do the results hold when all metrics share one human reference? | `shared_reference/`: `exp4_table_independent_vs_shared.csv` | 25 s |

```bash
python appendix_exp/human_pairwise.py                                                    # Fig. 8
python appendix_exp/finite_edit_validation.py && python appendix_exp/analyze_finite_edit.py   # Tab. 8
python appendix_exp/parameterization_stress.py && python appendix_exp/analyze_parameterization.py  # Tab. 9
python appendix_exp/pseudoinverse_sensitivity.py && python appendix_exp/analyze_pseudoinverse.py   # Tab. 10
python appendix_exp/finite_anchor.py                                                     # Tab. 11
python appendix_exp/shared_reference.py                                                  # Tab. 12
```

Each run directory also records its config and environment, and a run refuses to reuse a
directory made with a different config. Fig. 8 and Tab. 12 abort if they do not reproduce the
paper's Fig. 8 and Table 1 statistics.

## Run-to-run variation

Re-runs do not reproduce the published numbers bit for bit: loading the sketches through
FreeCAD, and re-solving them for Tab. 8 and Tab. 11, varies at round-off level, which moves
borderline solves and near-degenerate SVD cutoffs. Measured on re-runs of this code:

| Paper | Variation between runs |
|---|---|
| Tab. 8 | success rate ±0.4 points, Spearman ρ ±0.01 (bootstrap CIs are about ±0.07) |
| Tab. 9 | same pair counts; cells differ in the third significant digit, more near the 1e-8 noise floor |
| Tab. 10 | same row counts; cells agree to the printed precision, up to one unit in the last digit |
| Tab. 11 | trial counts ±10; medians unchanged; model P90 of `1 − c` .110–.123 and of `e` .494–.539 over six runs (paper: .114, .508) |
| Fig. 8, Tab. 12 | exact for a given `motion_eval.csv`; two runs of `ablation/run_motion.py` moved no reported mean by more than 0.0003 |

## Details

<details>
<summary><b>A.2.2 — Direct pairwise human agreement (Fig. 8)</b></summary>

The held-out human distributions in the Sec. 5 aggregation take the `min` over the two references
for the angles and the `max` for `S_place`, so they are a best-of-2 statistic and never compare two
named annotations directly. Fig. 8 overlays that protocol with every within-sketch human pair on
its own.

Nothing is recomputed. `ablation/run_motion.py` enumerates `combinations(names, 2)` with the third
annotation held out and scores it against *each* reference separately, so with three annotations
per sketch the `variant=heldout` rows of `motion_eval.csv` are already all six ordered human pairs
per sketch — all three unordered pairs with both `theta_leak` directions. Re-reading that file
inherits the normalization, observable space, Jacobians, SVD thresholds, construction-geometry
handling and FreeCAD gating with the file itself.

#### Outputs

| file | contents |
|---|---|
| `human_pairwise_metrics.csv` | one row per unordered pair (858): both annotator initials and annotation filenames, `theta_full_motion`, `theta_rel_motion`, `s_place`, both `theta_dim_leak` directions, and the three `*_asym_abs` symmetry diagnostics, at full float precision |
| `human_pairwise_summary.csv` | per metric x protocol: `n`, `mean`, `median`, `q1`, `q3`, `iqr`, `p90`, `min`, `max`, and the near-zero / near-identical fractions. `protocol=all_pairs` is the direct comparison; `protocol=best_reference` is the Sec. 5 aggregation recomputed from the same rows |
| `human_pairwise_per_sketch.csv` | per sketch (286): max/mean pairwise `theta_full`, `theta_rel`, `theta_leak`, min/mean `S_place`, and a `consensus` / `mixed` / `divergent` label |
| `sanity_checks.json` | every sanity check with its measured value and a pass/fail |
| `cross_source_stability.csv` | only with `--cross-check-csv`: the same statistics recomputed from a second `motion_eval.csv` |
| `sample_counts.json` | row, group and sample counts with every exclusion, plus the agreement-label split |
| `figures/human_pairwise_distribution.{pdf,png}` | the all-pair distributions alone |
| `figures/human_pairwise_vs_bestref.{pdf,png}` | the two protocols overlaid as fractions, with mean and median per protocol per panel (Fig. 8) |

#### Numbers

286 valid sketches, 858 valid annotations, 858 unordered pairs, 1716 directional `theta_leak`
evaluations.

| metric | best-reference | all pairs |
|---|---|---|
| `theta_full` | mean 0.167, median 2.4e-8, Q3 0.408, P90 0.500 | mean 0.249, median 0.316, Q3 0.447, P90 0.577 |
| `theta_rel` | mean 0.177, median 2.6e-8, Q3 0.408 | mean 0.257, median 0.333, Q3 0.461 |
| `theta_leak` | N 858, mean 0.090, median 7.1e-15, Q3 1.2e-4 | N 1716, mean 0.125, median 1.0e-14, Q3 0.302, P90 0.464 |
| `S_place` | mean 0.823, median 0.831, Q1 0.703 | mean 0.760, median 0.759, Q1 0.609 |

- 44.2% of unordered pairs are below 1e-6 on `theta_full` (44.2% on `theta_rel`, 66.6% of
  directional `theta_leak` observations), against 57.9% / 57.9% / 74.1% under best-reference.
- Per sketch, 87 (30.4%) have all three pairs below 1e-6 on `theta_full`, 81 (28.3%) have none,
  and 118 (41.3%) are mixed.
- Exact-placement agreement (`S_place` = 1) drops from 30.1% under best-reference to 23.1% over
  all pairs.

#### Protocol decisions

- **Symmetry is asserted, not assumed.** `theta_full`, `theta_rel` and `S_place` are symmetric in
  (Hi, Hj) by construction — principal angles and a Hungarian matching of `|<u_i, u_j>|` do not
  care which side is called Pred. Each unordered pair therefore contributes exactly one value,
  taken from the canonical direction (annotator initials in sorted order), and the observed
  asymmetry is kept per row. Measured maxima are 1.9e-8, 2.4e-8 and 2.2e-16, all below the
  `RESOLVED_METRIC_FLOOR = 1e-6` that `common.py` documents as the sqrt(eps) floor of the
  padded angle. Anything above that floor aborts the run — an argument-order bug must not be
  averaged away.
- **`theta_leak` is not symmetrized.** It evaluates GT's relational constraints at Pred's state,
  so it is directional by definition, and on this data the two directions differ by up to 0.845.
  Both are written per row and both enter the summary; no new symmetrized metric is defined.
- **The two N differ on purpose.** The symmetric metrics have one observation per unordered pair
  (858); `theta_leak` has one per ordered pair (1716). The best-reference protocol also reports
  858 observations, but they are the *minimum* of two of these pairs rather than the pairs
  themselves — that is the whole difference between the protocols, so the overlay figure plots
  fractions, not counts.
- **The filtering rule is inherited, not reimplemented.** A sketch enters only with exactly three
  parseable annotations (`require_k=3`, `src/eval/manifest.py`), all three passing the
  `canonical_solid` base policy at `geometry_tol=5e-1` (`src/eval/file_bundle.py`, applied in
  `ablation/run_motion.py`, which is what drops 292 to 286), and both sides of a pair sharing
  the observable dimension `m_phi` (`src/eval/motion_metrics.py`). Construction geometry is
  outside the observable by `metric_base_eids`. Human annotations are not solver-gated; only model
  predictions are.
- **The Fig. 8 gate.** Re-applying `min`/`max` to the same parsed rows must reproduce the
  best-reference statistics of Fig. 8 before anything is written; a mismatch aborts unless
  `--allow-fig8-mismatch` is passed. Means are compared absolutely (2e-3); medians sit on the
  noise floor and are compared relatively (25%).
- **Full precision on disk.** Every metric cell is written with `repr(float)`, which round-trips
  exactly, so a 7.5e-15 leak angle is never flattened to `0` before the statistics are computed.

</details>

<details>
<summary><b>A.5 — Finite-edit behaviour (Tab. 8)</b></summary>

The motion metrics are computed from the tangent space at the original sketch, while a CAD
redesign applies finite edits through a nonlinear solver. For every ordered pair of annotations
(P, G) of the same sketch, each dimensional driver they both contain receives the **same signed
finite increment**, both sides are solved by FreeCAD from independently solved baselines, and the
exact nonlinear observable change of each side is compared. The pre-edit paper metrics are
computed once per pair and are never specialised to a driver.

#### Outputs

| file | contents |
|---|---|
| `pair_metrics.csv` | one row per directed annotation pair: θ_full, θ_rel, θ_leak, S_place, `placement_distance = 1 − S_place`, common-driver count, pair status |
| `driver_matches.csv` | every matched common driver with both baseline quantities |
| `baseline_solves.csv` | per-annotation baseline solve status, observable dimension, residual |
| `trials.csv` | one row per (pair, driver, sign, magnitude); the analysis unit |
| `correlations.csv` | Spearman ρ with sketch-cluster bootstrap CI, per analysis variant |
| `bootstrap_replicates.parquet` | raw bootstrap replicates of the primary analysis |
| `failure_summary.csv` | designed / invalid / success / failure counts per magnitude |
| `success_by_metric_quartile.csv` | written only when some magnitude drops below 95% success |
| `figures/` | ρ vs magnitude (length and angle), success rate vs magnitude, hexbin scatters |

#### Protocol decisions

- **Edit magnitude.** Length drivers use `alpha × bbox_diag(canonical sketch)`; the canonical
  sketch is annotation-independent, so P and G receive the same physical increment and edit
  solves can be cached across pairs. Angle drivers use degrees, converted to the radians the
  sketch representation stores internally. Both are recorded in `trials.csv`.
- **Baseline.** Each annotation is solved once, unedited, and every finite edit starts from a
  fresh copy of that solved baseline — never warm-started from the previous magnitude.
- **Id space.** `_solve_via_freecad` returns a sketch whose entity ids are renumbered and whose
  constraint ids become `c_<i>`. `solved_sketch.rebase_geometry` writes the solved geometry back
  onto the input sketch, so canonical `base_eids`, `constraint_signature` and cached constraint
  ids stay valid. A round trip that does not preserve the entity sequence is rejected, not truncated.
- **Observable.** `exact_observable` recomputes φ from geometry with the same landmark order,
  pair enumeration and trailing radii block as `pairwise_distance_observable`. `J_phi @ delta_x`
  is never used. Layout disagreement between P and G is recorded, not silently compared.
- **Success.** The existing FreeCAD rule is reused unchanged: solver converged, geometry finite,
  and `|achieved − target| / bbox_diag ≤ HistCADConfig().er_target_tol` (1e-3). The residual norm
  is reported but does not gate, matching the existing FreeCAD path.
- **Failures are never imputed.** Solver failures get no substitute distance; they appear only in
  `failure_summary.csv`. `near_zero_both_response` is derived in the analyser from the recorded
  response norms, which is what makes the 1e-12 / 1e-9 / 1e-8 threshold sensitivity free.
- **Pair kinds.** `human` is the primary analysis (Tab. 8); `model_human` is auxiliary and is
  always reported on separate rows, tables and curves. Model-model pairs are not generated.
- **Predictors** come from the bundle sketches, i.e. the same state the Sec. 5 table uses, and are
  the ordinary pair metrics — no driver-specific variant, no re-estimation from finite responses.

#### Statistics

The analysis unit is one trial row. Rows of one sketch are not independent, so every confidence
interval is a **sketch-cluster bootstrap** (2,000 replicates; whole sketches are resampled with
replacement and all their rows are kept). Replicates where Spearman is undefined are counted, not
dropped silently, and `ci_unstable` flags any interval built on fewer than 1,500 valid replicates.
`correlations.csv` separates the primary analysis from the sensitivity variants
(`median_aggregated`, `unordered_only`, `near_zero_<threshold>`) via its `analysis` column.
Tab. 8 counts directed pairs; each unordered pair appears twice with the same finite-edit
discrepancy.

#### Sharding

FreeCAD solves are cheap here (~20 ms), so a single process is enough. If needed, shards split
deterministically by sketch key, not by worker:

```bash
for i in 0 1 2 3; do
  python appendix_exp/finite_edit_validation.py --shard $i/4 \
      --out artifacts/appendix/finite_edit &
done; wait
```

Each shard writes to `<out>/shard_<i>_of_<n>/`.

</details>

<details>
<summary><b>A.6 — Primitive parameterization (Tab. 9)</b></summary>

Do the metrics stay the same under equivalent reparameterizations of the primitives? Two
representations that real CAD systems use are reproduced at Jacobian level. Both change the number
of variables, so `B = ∂g/∂y` is rectangular and is applied by right multiplication — no inverse of
`B` is ever formed:

```
C0  identity, B = I                                       integration gate, not a result
C1  Line  [point, direction, start, end] (6) -> [start point, end point]        (4)
C2  Arc   [center, radius, start, end angle] (5) -> [start, sweep midpoint, end] (6)
```

The response is recomputed from scratch as `R~ = -pinv(J_x B) J_p` under the native
singular-value cutoff. Pushing the existing `R` through `B` would hide precisely what the
experiment measures: the parameterization dependence of the minimum-norm solution.

```bash
# optional: the C0 identity gate on 20 sketches
python appendix_exp/parameterization_stress.py --scenarios native,C0 --limit 20 \
    --out artifacts/appendix/parameterization_c0
python appendix_exp/analyze_parameterization.py --in artifacts/appendix/parameterization_c0
```

#### Outputs

| file | contents |
|---|---|
| `transformed_pair_metrics.parquet` | one row per (rid, variant, reference, scenario): the four metrics, their subspace ranks (including `rank(R)` for `theta_leak`), `n_y` |
| `transform_diagnostics.parquet` | per line/arc block: `rank_H`, `rank_B`, left-inverse error, dimensional/wrapped-angle/point round-trip errors, span, circumcircle condition, chosen 2π branch, gauge residuals |
| `skip_summary.csv` | designed / skipped counts by reason |
| `identity_gate.csv`, `identity_gate_ranks.csv` | the C0 gate |
| `summary.csv`, `summary_by_setting.csv`, `summary_by_variant.csv` | paired \|d'−d\| mean/median/P90/max, moved-record counts split by whether a subspace dimension also changed, Spearman with bootstrap CI; Tab. 9 is the `by_setting` split |
| `ranking_changes.csv` | full and method-only variant ordering, per-sketch winner flip rate |
| `worst_cases.csv` | worst 20 per metric with the sketch's chart diagnostics alongside |

#### Protocol decisions

- **Analysis unit** is the Sec. 5 row structure (`ablation/run_motion.py`): held-out human,
  dimensional/relational dropout controls, and each model run against two human references.
  Dropout variants use the same `stable_seed`, so all scenarios see identical variant
  sketches and the comparison is paired.
- **Reference aggregation** reuses `ablation.aggregate.aggregate` and is applied
  independently within each scenario; no reference id is carried across scenarios.
- **Paired populations.** A transformed scenario only covers sketches holding its target
  primitive, so every comparison — deltas *and* orderings — is restricted to the records
  both scenarios produced. Comparing an ordering over all sketches with one over the
  arc-bearing subset would measure the sample, not the chart.
- **Charts must earn their use.** Each block reports `rank(H)`, `rank(B)`, `H B ≈ I` (line)
  or `B H ≈ I` (arc), and a round-trip check; the arc's 2π branch integer is fixed at the
  baseline and never differentiated. Blocks failing the documented thresholds are skipped
  as `degenerate_line_span` / `ill_conditioned_arc_three_point` / `arc_reconstruction_failed`.
  Arc angle reconstruction is compared modulo 2π, and the arc's one-dimensional
  `ker(B)` (sliding the through-point along the same arc) is kept rather than squared away.
- **Gauge.** `ker(H_line)` is the native gauge the endpoint chart cannot see. An annotation
  whose `J_x`, `J_R` or `J_φ` still sees it above `1e-8` is excluded as
  `line_gauge_not_annihilated`; its residuals are still written to the diagnostics.
- **The C0 gate is split by magnitude.** `θ = sqrt(1 − cos²/max)` has a sqrt(machine eps)
  noise floor wherever two subspaces coincide, so resolved values must match to machine
  precision while near-zero values only have to stay inside that band. Both are reported.
- **Numerics vs dependence.** The null-space and range cutoffs are absolute, so a chart that
  rescales singular values can push a borderline direction across them. The summaries
  therefore split moved records by whether a subspace dimension also changed.

</details>

<details>
<summary><b>A.7 — Minimum-norm response (Tab. 10 and Tab. 11)</b></summary>

Whenever `ker(J_x)` is non-trivial, every `R0 + N Z` solves `J_x R = -J_p` just as well, and the
pseudoinverse picks the minimum-norm one. Tab. 10 measures how far the metrics move under other
admissible responses; Tab. 11 compares the minimum-norm prediction with FreeCAD's own response to
a small finite edit.

#### Tab. 10: response perturbations

Only the **Pred** side is perturbed, so the variance has a single source, and one scheme samples
the freedom:

```
n_j        uniform on the unit sphere of ker(J_x), one draw per driver column
discard    if ||J_phi n_j|| < 1e-9   (below that floor the quotient below is roundoff)
Delta_j    = eta * ||(J_phi R0)_j|| * n_j / ||J_phi n_j||
           -> ||J_phi Delta_j|| = eta ||(J_phi R0)_j|| exactly; eta is an observable-space size
```

`eta` is normalised in observable space because raw state coordinates mix millimetres,
radians and Line direction components, so a Gaussian coefficient there would not mean the
same thing across sketches.

The experiment has **two halves that must be read together**:

- **Responses that cannot move.** `ker(J_x)` is largely invisible to `J_phi`: it contains
  global rigid motion (`phi` is a complete rigid invariant), the two-per-Line
  parameterisation gauge of `(pnt, dir, startParam, endParam)`, and every coordinate of an
  entity outside `base_eids`. When *all* of it is invisible — `sigma_max(J_phi N) < 1e-9`,
  reported as `exactly_invariant` — then `J_phi R = J_phi R0` for every admissible `R`, so
  `theta_full`, `theta_rel` and `S_place` are identical whichever response is chosen. Those
  responses are not sampled; `invariance_coverage.csv` counts them (97% of human and 69% of
  model responses), so Tab. 10 summarises only the responses that can move.
- **Responses that can.** Everything else is sampled over the `eta` sweep, and
  `sensitivity_summary.csv` reports how far each metric moves.

`theta_leak` is response-dependent in both halves: it compares `range(R)` in raw state
space, so unlike the other three it also responds to the gauge component a draw carries.

```bash
# optional: the eta = 0 gate (the sampling path must reproduce pair_paper_metrics exactly)
python appendix_exp/pseudoinverse_sensitivity.py --etas 0 --limit 20 \
    --out artifacts/appendix/pseudoinverse_eta0
python appendix_exp/analyze_pseudoinverse.py --in artifacts/appendix/pseudoinverse_eta0
```

#### Tab. 11: FreeCAD's small-edit response

Each driving dimension of a held-out human annotation or a model prediction is edited by
`±0.001 L_s` (`L_s`: canonical bounding-box diagonal), the sketch is re-solved by FreeCAD, and
the finite observable response is compared with the minimum-norm tangent `J_phi R0[:, q]` by
cosine `c` and relative error `e`. Tab. 11 keeps the length drivers; angle drivers are in
`finite_anchor.csv` as well. It writes into the same directory as Tab. 10 but does not depend on
that run.

#### Outputs

| file | contents |
|---|---|
| `native_pair_metrics.parquet` | the unperturbed `pair_paper_metrics` row per (rid, variant, gt): the delta baseline and the gate |
| `perturbation_metrics.parquet` | one row per valid (rid, variant, gt, eta, sample): the four metrics, subspace ranks, `raw_perturbation_ratio`, `min_observable_gain`, `n_columns_guarded`, and post-perturbation constraint/nullspace residuals |
| `response_metadata.csv` | per annotation: `label_kind`, `raw_null_dim`, `observable_free_rank`, `observable_gain_max`, `exactly_invariant`, `consistency_residual`, driver count |
| `eta0_gate.csv` | the eta = 0 gate |
| `invariance_coverage.csv` | per population: how often `J_phi N = 0`, i.e. the response choice provably cannot move the observable metrics |
| `guard_summary.csv` | discarded draws per eta, and how many draws each candidate floor from `1e-12` to `1e-5` would have discarded |
| `floor_sensitivity.csv` | the reported median/Q90 recomputed under each candidate floor: what the threshold choice actually costs |
| `sensitivity_summary.csv` | \|d_eta − d_0\| median/Q90/Q95/max, signed quantiles, within-record sd and range, Spearman across samples and its bootstrap CI (Tab. 10) |
| `sensitivity_by_observable_free_rank.csv` | the same split by how many observable directions the response is free in |
| `ranking_changes.csv` | per eta: fraction of samples preserving the variant ordering, winner flip rate |
| `worst_cases.csv` | worst 20 per metric with the response's null dimensions and draw gain alongside |
| `finite_anchor.csv` | one row per (annotation, driver, sign): cosine and relative error between FreeCAD's small finite response and `J_phi R0[:, q]` |
| `finite_anchor_table.csv` | Tab. 11: length drivers, per source, median and P90 of `1 − c` and `e` |

#### Protocol decisions

- **Pred only.** GT keeps the paper's definition. Both-sides perturbation is not run.
- **One cutoff convention.** `ker(J_x)` and `rank(J_phi N)` use `compute_native_response`'s
  `eps_eff = max(1e-9, 1e-6 σ_max)`, and the draw guard is that rule's **absolute floor**
  applied to a single sampled direction — `sigma_max(J_phi N)` is literally the supremum of
  the quantity each draw is compared against, so the response-level and draw-level tests are
  one concept at two scales. The null space comes from a **full** SVD: the economy SVD of a
  wide matrix returns only `m` right singular vectors and would silently truncate it.
- **The floor is measured, not asserted.** There is no clean gap around it: over the full
  run the draw gains thin out continuously, and `guard_summary.csv`'s ladder shows each
  decade from `1e-10` to `1e-5` discarding a few hundred more draws of 1.29 million
  (`1e-9`: 28, `1e-7`: 491, `1e-5`: 697). What makes the choice harmless is the
  consequence rather than a gap, so `floor_sensitivity.csv` re-derives the reported
  statistics under each candidate floor — moving it four orders up to `1e-5` shifts every
  reported median and Q90 by under 0.5% relative. Only floors at or above the run's own
  floor can be checked this way; a lower one cannot be simulated from a finished run.
- **A guarded column is skipped, not resampled.** Retrying with a fresh seed would replace
  the uniform distribution on `ker(J_x)` with a conditioned one. The measured rejection rate
  does not justify that: once the exactly-invariant responses are set aside, the full run
  guarded 30 columns out of 1.29 million draws. The sampler stays a pure function and the
  counts are reported instead.
- **Exactly-invariant responses are excluded from the sensitivity tables, not hidden.** A row
  of zeros at every eta would pull the reported medians toward a movement the response cannot
  have; `invariance_coverage.csv` carries that population instead.
- **No metric formula is duplicated.** A.6 had to copy `SketchMotion`'s assembly to inject `B`;
  here only `R` changes, so `motion_with_response` rebuilds exactly the `R`-dependent fields and
  `pair_paper_metrics` is reused. `PairEvaluator` caches the GT relation Jacobian at the Pred
  state (it does not depend on `R`) and `PredResponseState` is computed once per sample for both
  GT references; agreement with the paper path is asserted by unit tests and by the eta = 0 gate.
- **Mutation guard.** Each Pred's `native.R`, state vector and `U_rel` are fingerprinted
  before and after its sampling loop. `theta_rel` must be invariant across eta; the real content
  of that check is that no cache was mutated, and recomputing a quantity that does not depend on
  `R` would not test it.
- **Edge cases are categories, not silent drops.** `not_underconstrained`,
  `inconsistent_linear_system` (‖J_x R0 + J_p‖_F / max(‖J_p‖_F, 1) > 1e-6) and
  `no_nonzero_observable_response` are recorded per response; columns with
  ‖(J_phi R0)[:, j]‖ below 1e-12 receive no noise and are not counted as guarded draws
  (there is no size to scale to). Every sampled response is checked again after perturbation;
  a sample with ‖J_x R_eta + J_p‖_F / max(‖J_p‖_F, 1) > 1e-6 is counted and excluded.
- **Paired populations.** The run skips the responses it cannot perturb, so the ordering of
  each draw is compared against a native ordering rebuilt on exactly the records that draw
  produced.
- **Ties are ties.** An ordering is scored by counting inverted variant pairs *among the
  pairs the baseline separates by more than 1e-6*. theta_leak's aggregate median is exactly
  zero for many variants, and comparing sorted lists would report a reshuffle of ties as a
  broken ordering. The same tolerance gates the winner flip rate.
- **Single-threaded.** The per-sample matrices are small; intra-op threading costs more than
  it saves.

#### Statistics

The analysis unit is one (record, eta, sample) row. Spearman is reported as a distribution
over sample indices (median and minimum); the bootstrap CI is built on one fixed sample
index with a sketch-cluster bootstrap, and the spread across the other draws is reported
separately rather than folded into that interval.

</details>

<details>
<summary><b>A.8 — Shared-reference evaluation (Tab. 12)</b></summary>

Sec. 5 lets each metric pick its own most favourable human reference, so a prediction could match
the relational behaviour of one annotator and the dimensional placement of another. This
experiment checks how coherent those per-metric choices are, and what the Sec. 5 table looks like
when all metrics share one reference. Nothing is recomputed: `ablation/out/motion_eval.csv`
already holds one row per `(rid, variant, reference)` — the per-reference scores *before* the
min/max aggregation in `ablation/aggregate.py` — so the convergence, geometry-preservation and
leave-one-out filtering are inherited with the file, and `independent(all)` reproduces Table 1
exactly.

#### Outputs

| file | contents |
|---|---|
| `per_reference_scores.csv` | long form: one row per (rid, variant, reference) with the four metrics, their ranks, best-set membership, rank sum, `is_k_joint` |
| `per_sample.csv` | one row per (rid, variant): per-reference values and best sets (JSON cells, any K), coherent flag, the four incompatibility flags, rank sums, `k_joint` or `ambiguous_joint_selection`, per-metric regret and envelope |
| `exp1_best_reference_consistency.csv` | coherent/incoherent rates with cluster-bootstrap CIs, pairwise incompatibility rates, unique-best agreement split, ambiguity rate |
| `exp3_regret_stats.csv` | per variant x metric: zero fraction, median, mean, p75/p90/p95, max |
| `exp4_table_independent_vs_shared.csv` | independent(all) / independent(unique) / shared(unique) / envelope worst / envelope best, with the paired median-difference CI (Tab. 12) |
| `exp4_subset_diagnostic.csv` | how different the unique-`k_joint` subset is from the ambiguous one, both scored independently |
| `exp4_paired_tests.csv` | Wilcoxon under both protocols: held-out vs each model, and Base vs Solver-RL |
| `secondary_model_flips.csv` | per-sketch Base-vs-Solver-RL verdict flips between the two protocols |
| `tolerance_sweep.csv` | the headline statistics at atol in {0, 1e-9, 1e-6, 1e-3} |
| `sample_counts.json` | row, group and sample counts with every exclusion, per variant |

#### Protocol decisions

- **Tie tolerance.** Best-reference sets are `|s - best| <= atol`, absolute, `rtol = 0`: the
  question is whether two references differ by more than the metric's own numerical resolution,
  which does not scale with the value. The primary `atol` is `RESOLVED_METRIC_FLOOR = 1e-6`,
  already documented in `common.py` as the sqrt(eps) floor of the padded angle. It matters:
  held-out human angles sit at ~1e-8, so exact equality splits references that are numerically
  tied and reports coherence 0.32 instead of 0.81. `tolerance_sweep.csv` carries
  {0, 1e-9, 1e-6, 1e-3}.
- **Ranks only.** A shared reference is chosen by the rank sum over the four metrics
  (ascending for the angles, descending for `S_place`, average ranks for ties). The rank sum is a
  selection device and is never reported as a CAD metric; no raw metric values are averaged or
  normalised across metrics.
- **Rank-sum ties are not broken.** With K = 2 a 2-2 metric split leaves both references
  rank-optimal, and rank information alone cannot decide. Those samples are flagged
  `ambiguous_joint_selection` — never resolved by reference index or by any numerical tie-break.
- **The envelope is per metric.** For ambiguous samples every metric is bounded separately over
  the rank-optimal references, so `envelope_worst` and `envelope_best` are attained by different
  tie resolutions. They bound each metric; they are not one simultaneously realizable Table 1.
- **The comparison that isolates aggregation** is independent(unique) vs shared(unique): the same
  samples, only the aggregation changes. `independent(all)` vs `shared(unique)` mixes in the
  selection, which `exp4_subset_diagnostic.csv` quantifies — the ambiguous samples are not a
  random subsample (Solver-RL's independent `theta_leak` median is 0.023 on the unique subset and
  0.410 on the ambiguous one).
- **K >= 2 throughout.** The data has exactly two references per sample, but every primitive
  takes an arbitrary reference set; the unit tests cover K = 3. Tolerance ties are not
  transitive, so ranks group them by single linkage along the sorted order — exact at K = 2, a
  documented choice above it.
- **The Table 1 gate.** `independent(all)` is checked against Table 1 before anything is
  written; a mismatch aborts the run unless `--allow-table1-mismatch` is passed.

</details>

<details>
<summary><b>Module map</b></summary>

| module | responsibility |
|---|---|
| `common.py` | dataset iteration, sharding, run metadata, output-directory guard, sketch-cluster bootstrap, the padded-angle noise floors |
| `variants.py` | the Sec. 5 row structure: how the evaluated variants are built, ordered and classified |
| `solved_sketch.py` | FreeCAD solving that returns to the caller's id space; residual norm |
| `exact_observable.py` | the exact nonlinear φ and its layout |
| `driver_matching.py` | strict common-driver matching |
| `finite_edit_validation.py` | A.5 runner |
| `analyze_finite_edit.py` | A.5 correlations, failure accounting, figures |
| `primitive_charts.py` | the rectangular C1/C2 charts, their validation and gauge diagnostics |
| `transformed_motion.py` | the four metrics recomputed with `B` injected into every Jacobian |
| `parameterization_stress.py` | A.6 runner |
| `analyze_parameterization.py` | A.6 delta distributions, ordering stability, figures |
| `response_perturbation.py` | the admissible response family, its sampler and guard, per-response diagnostics |
| `perturbed_motion.py` | the paper metrics against a substituted `R`, with the `R`-independent parts cached |
| `pseudoinverse_sensitivity.py` | A.7 (Tab. 10) runner |
| `analyze_pseudoinverse.py` | A.7 invariance coverage, guard accounting, sensitivity, stratification, ordering stability, figures |
| `finite_anchor.py` | A.7 (Tab. 11): FreeCAD's small-edit response vs the minimum-norm prediction |
| `shared_reference.py` | A.8: tie-aware best-reference sets, rank-only joint selection, regret, the independent-vs-shared table |
| `human_pairwise.py` | A.2.2: direct human-human pair construction, the symmetry assertion, the all-pairs vs best-reference summary and figures |

</details>
