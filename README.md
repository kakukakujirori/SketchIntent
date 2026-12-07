# Motion Subspace Canonicalization for Design-Intent Evaluation in CAD Sketches

> **This is the `repro` branch:** the code as it was when the paper's numbers were computed, running on FreeCAD 1.0.2 with a custom solver-status patch. For everyday use, take the [`main` branch](https://github.com/kakukakujirori/SketchIntent), which runs on conda-forge FreeCAD 1.1.3 without a custom build and adds the appendix experiments.

## Abstract
Design intent has long been central to CAD because it enables parametric models to remain reusable under later edits. In 2D sketches, one observable carrier is the constraint set, which specifies the geometric relations to preserve and the dimensions that drive redesign. Yet design-intent-aware constraints are hard to evaluate: valid annotations are non-unique, and existing token-level metrics and single-reference datasets conflate syntactic variation with intent-level errors. We address this with motion-subspace canonicalization, representing a constraint set by the local deformations it permits under infinitesimal dimension edits. This factors out command-level variation and reveals the behaviorally meaningful differences that govern redesign. We further introduce a multi-reference benchmark of 292 sketches, each independently annotated by three CAD designers. Experiments show that our metrics absorb syntactic annotation diversity while distinguishing model-predicted constraints from human designs and detecting constraint deficiencies. Beyond evaluation, the same canonical form yields reinforcement-learning signals for relation-aware constraint generation. Together, these results lay practical groundwork for design-intent-aware CAD evaluation and generation.

## Clone This Repository

Clone the `repro` branch and keep its path in `REPO_ROOT`.

```bash
git clone -b repro https://github.com/kakukakujirori/SketchIntent.git
export REPO_ROOT="$(pwd)/SketchIntent"
```

## Install FreeCAD

Next, build our custom FreeCAD for the CAD solver feedback in reinforcement learning (RL). Run these commands from wherever you want the FreeCAD source tree to live:

```bash
git clone https://github.com/FreeCAD/FreeCAD.git
cd FreeCAD
git checkout 1.0.2
git apply "$REPO_ROOT/patches/freecad-1.0.2-get-solver-status.patch"
git submodule update --init --recursive
```

We use a mamba environment, following the instruction of FreeCAD:

```bash
mamba env create -f conda/environment.devenv.yml
mamba activate freecad

# Remove non-existent HDF5 paths from the environment's compiler wrappers
sed -i 's|-I/home/conda/[^ ]*H5FDsubfiling||g' $CONDA_PREFIX/bin/h5cc $CONDA_PREFIX/bin/h5c++ $CONDA_PREFIX/lib/libhdf5.settings

cmake --preset conda-linux-release -DBUILD_FEM_NETGEN=OFF
cmake --build build/release -j $(nproc)
```

After the build completes, modify the default argument of `ensure_freecad_imported` in [`src/sketch_handlers/freecad_utils.py`](src/sketch_handlers/freecad_utils.py) to your FreeCAD library directory path.

### Usage

This custom version exposes the `getSolverStatus()` API, which returns the CAD solver's diagnosis results:
```python
doc = FreeCAD.newDocument(doc_name)
fc_sketch = doc.addObject("Sketcher::SketchObject", "Sketch")

fc_sketch.addGeometry(...)
fc_sketch.addConstraint(...)

doc.recompute()
fc_sketch.getSolverStatus()
# {
#   'DoF': xxx,
#   'Status': 'Converged', 'Redundant', 'Conflicting', 'Malformed', or 'Failed'
#   'RedundantConstraints': [c_id1, c_id2, ...],
#   'ConflictingConstraints': [c_id1, c_id2, ...],
#   'MalformedConstraints': [c_id1, c_id2, ...],
#   'ConflictGroups': [[c_id1, c_id2, ...], [c_id3, c_id4, ...], ...]
# }
```
Note that the constraint indices are 0-based.
Please refer to [src/models/components/solver_feedback.py](src/models/components/solver_feedback.py) for its usage.

## Install Dependencies

```bash
cd "$REPO_ROOT"
mamba activate freecad
pip install -r requirements.txt
```

## Data

All datasets live under `data/`: the evaluation benchmark in `data/SketchIntent-292/`, the raw SketchGraphs shards in `data/SketchGraphs/`, and the converted / generated npy files in `data/processed/`.

### SketchIntent-292 (Evaluation Benchmark)

Download `SketchIntent-292.zip` from the [v.1.0.0 release](https://github.com/kakukakujirori/SketchIntent/releases/tag/v.1.0.0) and extract it under `data/`.
```bash
unzip SketchIntent-292.zip -d data/
rm SketchIntent-292.zip
```
Read [data/SketchIntent-292/README.md](data/SketchIntent-292/README.md) for the details. The geometries are derived from the [Fusion 360 Gallery Dataset](https://github.com/AutodeskAILab/Fusion360GalleryDataset), so the benchmark is distributed under the Fusion 360 Gallery Dataset Public License (included in the zip), not under this repository's MIT license.

### Validation Set (Pretrain / RL)

We use a small subset of SketchIntent-292 as the validation set during training (`val_sequence_file` in the configs): we gather the `_R.FCStd` annotation (one of the six designers) from every batch and run it through the same FreeCAD→sequence pipeline as SketchGraphs, producing `data/processed/intent292_val_unique_valid.npy`:
```bash
mkdir -p /tmp/val_R
cp data/SketchIntent-292/*/*_R.FCStd /tmp/val_R/
python scripts/convert_freecad_to_seq.py --data_dir /tmp/val_R \
    --data_ext FCStd --out_path data/processed/intent292_val.npy
python scripts/cleanse_seq_for_freecad.py data/processed/intent292_val.npy
```

### SketchGraphs Dataset (Pretrain)

Downloads the raw SketchGraphs shards, converts them to our sequence format, and cleanses sketches that the FreeCAD solver cannot load, producing `data/processed/sg_filtered_unique_valid.npy`:
```bash
bash scripts/download_shards.sh data/SketchGraphs
python scripts/convert_sketchgraphs_to_seq.py
python scripts/cleanse_seq_for_freecad.py data/processed/sg_filtered.npy
```

### Rule-Augmented Data (RL)

Every geometric relation detected by the rule-based predicates is added as a relational constraint, producing `data/processed/sg_filtered_unique_augmented.npy` used as the RLOO relational pseudo-reference:
```bash
bash scripts/generate_rule_augmented_dataset.sh
```
The script runs 12 parallel shards (logging per-shard progress to `/tmp/rule_augmented.shard*.log`) and merges them into the output npy.

## Training

Training is a two-phase pipeline: supervised pretraining on SketchGraphs, then RLOO
fine-tuning with solver feedback. The pretrained model is our re-implementation of the constraint model of [Vitruvion](https://arxiv.org/abs/2109.14124), and the RLOO stage follows the solver-feedback framework of [Casey et al. (ICCV 2025)](https://openaccess.thecvf.com/content/ICCV2025/html/Casey_Aligning_Constraint_Generation_with_Design_Intent_in_Parametric_CAD_ICCV_2025_paper.html). Configs live in [`configs/experiment/`](configs/experiment/) and are selected with Hydra's `experiment=` override. Checkpoints are written under `logs/train/runs/<timestamp>/checkpoints/`.

```bash
# 1. Supervised pretraining (autoregressive constraint generation)
python src/train.py

# 2. RLOO fine-tuning. Pick one of:

#    Solver-RL baseline: SolverReward + DimParsimony
python src/train.py experiment=rloo_solver_rl_coeff1.0

#    Ours: SolverReward + MotionReward + DimRelAlign
python src/train.py experiment=rloo_solver_motion_dimrelalign
```

**Notes:**

- The RLOO configs read the rule-augmented pseudo-reference (`data/processed/sg_filtered_unique_augmented.npy`) generated in the [Data](#data) section, so run that step first.
- Before fine-tuning, set `pretrained_ckpt_path` in the chosen experiment config yaml to the checkpoint produced by pretraining (or to the released Vitruvion, see [Pretrained Weights](#pretrained-weights)):
  ```yaml
  pretrained_ckpt_path: logs/train/runs/[yyyy-mm-dd_hh-mm-ss]/checkpoints/epoch_29.ckpt
  ```

## Inference

`src/test.py` generates a constraint set for each input sketch. The input `--data` can be a `.npy`, a single `.py`, or a directory of `.py` files (FreeCAD `.py` inputs are converted and cleansed automatically).

Run inference over the 12 benchmark batches, writing one output directory per batch:

```bash
CKPT=logs/train/runs/<timestamp>/checkpoints/<checkpoint>.ckpt   # or pretrained/ours/checkpoints/model.ckpt
OUT=model_outputs/<my_run_name>

for split in $(seq 0 11); do
  python src/test.py --ckpt "$CKPT" --data data/SketchIntent-292/$split \
      --outdir "$OUT/$split" --n_iter 1
done
```

**Notes:**

- Each `$OUT/<split>/` holds the predicted `<id>.py` files plus a `results.json` with per-sketch solver status (DoF, fully-constrained / under-constrained / etc.).
- `--n_iter 1` is single-shot generation with no solver feedback (the evaluation protocol used in the paper); `--n_iter 5` runs up to five rounds of solver-in-the-loop self-correction, deleting malformed/conflicting/redundant constraints and rerun the model so it can refine its output.

## Evaluation

`src/eval/evaluate.py` scores a model-output directory against the SketchIntent-292 human annotations and reports three metric families: population solver metrics (FC / Under / Distorted rates, DoF), composition / over-dimensioning KPIs (`dimensional_ratio`, `relational_ratio`), and reference-geometry metrics (`motion_full` / `motion_relational` / `leak_dimensional` angles and `placement_sim`).

```bash
python src/eval/evaluate.py "$OUT" data/SketchIntent-292 --json "$OUT/metrics.json"
```

## Visualization

The generated python scripts can be loaded directly by FreeCAD GUI, by pasting them into its Python console.

To make the comparison of different model outputs easier, we provide a **Side-by-side interactive viewer**. It also displays the human-annotated references. You can also drag a vertex to watch an under-constrained sketch deform along its remaining degrees of freedom:
```bash
python src/eval/viz/compare.py model_outputs/run_a model_outputs/run_b
```

**Note:** It boots a headless FreeCAD GUI under `xvfb`, so it is **Linux-only**.

## Others

### Pretrained Weights

The [v1.1.0 release](https://github.com/kakukakujirori/SketchIntent/releases/tag/v1.1.0) provides the three models of the paper and their predictions on SketchIntent-292:

| Asset | Contents |
|---|---|
| `vitruvion_sft.zip` | Vitruvion (Base in the paper): supervised pretraining on SketchGraphs |
| `solver_rl.zip` | Solver-RL (λ_D = 1): 70k RLOO steps from Vitruvion |
| `ours.zip` | Ours (MotionReward + DimRelAlign): 70k RLOO steps from Vitruvion |
| `model_outputs.zip` | the predictions of the three models used in the paper |

```bash
for m in vitruvion_sft solver_rl ours; do unzip $m.zip -d pretrained/; done
unzip model_outputs.zip   # -> model_outputs/{pretrained, rloo_solver_rl_coeff1.0_step_70000, rloo_solver_motion_dimrelalign_step_70000}/
```

Each model folder mirrors a training run: `pretrained/<model>/checkpoints/model.ckpt` holds the weights and `pretrained/<model>/.hydra/config.yaml` the model config that `src/test.py` builds the network from. Pass `--ckpt pretrained/ours/checkpoints/model.ckpt` to [Inference](#inference), or set `pretrained_ckpt_path: pretrained/vitruvion_sft/checkpoints/model.ckpt` to run the RLOO stage of [Training](#training) from the released Vitruvion.

Reproducing the paper's evaluation needs no checkpoint: [Evaluation](#evaluation) and [Visualization](#visualization) score the provided predictions directly.

### Reproducing the Paper

Please find [`ablation/README.md`](ablation/README.md) for the scripts to reproduce the paper's evaluation.

## Citation

```bibtex
@inproceedings{kakuda2027motion,
  title     = {Motion Subspace Canonicalization for Design-Intent Evaluation in CAD Sketches},
  author    = {Kakuda, Ryotaro and Li, Chen and Li, Shijie and Yang, Xiaofeng and Lin, Guosheng and Liu, Fayao},
  booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  year      = {2027}
}
```

## License

The code and the pretrained weights are released under the [MIT License](LICENSE). The SketchIntent-292 benchmark has its own license (see [Data](#sketchintent-292-evaluation-benchmark)).

Parts of the code are adapted from the following projects, also under the MIT License (same terms as [LICENSE](LICENSE)):

- `sketchgraphs/` from [SketchGraphs](https://github.com/PrincetonLIPS/SketchGraphs): Copyright (c) 2020 Ari Seff, Yaniv Ovadia, Wenda Zhou, Ryan P. Adams
- `src/utils/`, and the layout of `configs/` and `src/train.py`, from [Lightning-Hydra-Template](https://github.com/ashleve/lightning-hydra-template): Copyright (c) 2021 ashleve
