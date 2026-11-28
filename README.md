# Wafer Map Defect Pattern Classification, with Process Root-Cause Mapping

<!-- TODO: after Step 9 of GUIDE.md, replace with your live demo link -->
**[Live demo](https://YOUR-APP.streamlit.app)** · CNN + Grad-CAM on 170k+ real fab wafer maps (WM-811K)

![Example wafer maps](results/examples_grid.png)

## The problem

At the end of the fab line, every die on a wafer is electrically tested, and the pass/fail results form a
**wafer map**. The *spatial pattern* of failures is a fingerprint of the process step that caused them: a
ring at the edge points toward plasma or thermal edge effects, a line toward a CMP scratch, a central
cluster toward a center-to-edge deposition or polish non-uniformity.

Fabs produce thousands of maps a day, too many to inspect by eye. This project classifies wafer map
failure patterns automatically, checks *where* the model looks with Grad-CAM, and maps each pattern to
the process steps an engineer should investigate.

## Results

<!-- TODO: fill in your numbers from results/*.json -->
| Model | Macro-F1 (9 classes) | Macro-F1 (8 defect classes) | Accuracy |
|---|---|---|---|
| Random Forest on physics-based features | 0.827 | 0.809 | 0.955 |
| CNN | 0.857 | 0.841 | 0.965 |
| CNN + test-time augmentation | **0.863** | **0.848** | 0.966 |

*Macro-F1 is the headline metric: ~85% of wafers have no pattern, so plain accuracy rewards a model
that never flags anything.*

![Per-class F1](results/model_comparison.png)
![Confusion matrix](results/cnn_confusion.png)

<!-- TODO: 2-3 sentences on what the confusion matrix shows, e.g. which classes get mixed up and why physically -->

## Where the model looks (Grad-CAM)

![Grad-CAM](results/gradcam_grid.png)

<!-- TODO: describe whether the attention matches the physics (Edge-Ring -> edge, Scratch -> line, ...) -->

## From pattern to process root cause

<!-- TODO: paste results/root_cause_table.md here and edit it in your own words -->

## Approach

1. **Data:** WM-811K (Wu et al., 2015): 811,457 wafer maps from a real fab, 172,950 labeled into 9 classes
   (Center, Donut, Edge-Loc, Edge-Ring, Loc, Near-full, Random, Scratch, none).
2. **Preprocessing:** nearest-neighbor resize to 64×64 (keeps die states categorical), one-hot encoding of
   no-die / pass / fail, and a **lot-grouped, stratified** 70/15/15 split so wafers from the same production
   lot never appear in both training and test.
3. **Baseline:** 25 hand-engineered, rotation-invariant features grounded in how defects form: radial
   failure density (center/donut/edge), outer-edge sector statistics, connected-cluster geometry, and a
   Radon-transform line detector, fed to a class-weighted Random Forest.
   ![Radial profile](results/radial_profile.png)
4. **CNN:** a compact 4-block CNN (~0.6M parameters). Class imbalance (~1000:1 between the largest and
   smallest class) handled with three methods together:
   - downsampling the "none" class,
   - oversampling rare classes combined with **physics-valid augmentation**: wafers are circular, so the
     8 rotations/flips of a map show the same failure mechanism,
   - class-weighted loss.
5. **Evaluation:** per-class precision/recall/F1, macro-F1, confusion matrices; test-time augmentation.
6. **Explainability:** Grad-CAM on the final convolutional block.

## Limitations

- Rotation augmentation ignores the wafer notch; defects tied to notch orientation could be blurred.
- Labels come from human annotators and include ambiguous cases (e.g. Loc near the edge vs. Edge-Loc).
- The data come from a single fab and product mix; patterns and their causes vary by technology and tool set.
- Pattern → cause links narrow an investigation; they don't replace tool history, lot genealogy and inline metrology.

## Repository structure

```
notebooks/   01_eda → 02_baseline → 03_cnn → 04_explainability
src/         data.py, features.py, baseline.py, model.py, train.py, evaluate.py, gradcam.py,
             root_causes.py, viz.py, synthetic.py (fake wafers for testing)
app/         Streamlit demo
results/     figures and metrics
tests/       smoke tests on synthetic wafers (pytest)
```

## How to run

1. Download `LSWMD.pkl` (WM-811K) from Kaggle into `data/raw/`.
2. `pip install -r requirements.txt`
3. Run the notebooks in order, or from the command line:
   ```bash
   python -m src.data --pkl data/raw/LSWMD.pkl
   python -m src.baseline
   python -m src.train
   streamlit run app/streamlit_app.py
   ```
No data yet? Set `USE_FAKE_DATA = True` in any notebook to run the whole pipeline on synthetic wafers.

## Reference

M.-J. Wu, J.-S. R. Jang, and J.-L. Chen, "Wafer Map Failure Pattern Recognition and Similarity Ranking
for Large-Scale Data Sets," *IEEE Transactions on Semiconductor Manufacturing*, vol. 28, no. 1, 2015.

## About me

<!-- TODO: one or two lines: M.S. Chemical Engineering, UC Berkeley; interested in process engineering
     (etch / deposition / CMP...); link to LinkedIn -->
