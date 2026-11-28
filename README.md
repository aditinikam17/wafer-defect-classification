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

**Key findings**

- The CNN improves macro-F1 from 0.827 to 0.863. The biggest gains are on localized patterns: Loc F1 rises from 0.624 to 0.744, Donut from 0.784 to 0.863, Edge-Loc from 0.757 to 0.814.
- **Missed defects drop by ~70%.** The baseline labeled about 202 defect wafers in the test set as "none"; the CNN + TTA labeled about 62, flagging ~98% of all defect wafers.
- Test-time augmentation (averaging predictions over the 8 rotations/flips of each wafer) adds +0.006 macro-F1 at no training cost.
- For scale: always predicting "none" would score 84% accuracy on this test set while catching zero defects.

![Per-class F1](results/model_comparison.png)
![Confusion matrix](results/cnn_confusion.png)

Both models handle radially symmetric patterns well (CNN + TTA: Edge-Ring F1 0.976, Center 0.919), consistent with center-to-edge process non-uniformities producing clean, repeatable signatures. The most common confusion is [Loc predicted as Edge-Loc, check your cnn_confusion.png]: both are a single cluster, and the only difference is how close it sits to the wafer edge.

Most remaining errors are over-flagging rather than misses. The imbalance handling favors recall over precision, so Scratch reaches 95% recall but 59% precision, and Loc 82% recall but 68% precision. For excursion detection this trade-off is usually reasonable: reviewing a false alarm costs an engineer minutes, while a missed excursion can affect many wafers. Near-full has only 31 test wafers, so its scores shift by several points per wafer.

## Where the model looks (Grad-CAM)

![Grad-CAM](results/gradcam_grid.png)

Grad-CAM highlights the regions of the wafer that drove each prediction. For the radially symmetric classes the attention matches the physics: Edge-Ring attention [follows the full wafer edge], Center attention [concentrates in the middle], and Donut attention [sits on the ring rather than the center]. For localized classes, Loc and Edge-Loc attention [lands on the failure cluster], and Scratch attention [traces the line].

[One honest sentence about a class where attention did NOT match, if any. Example: "Random wafers show diffuse attention with no single focus, as expected for spatially random particles." or "For some Near-full wafers, attention concentrates near the edge, suggesting the model partly relies on edge density, a possible shortcut worth investigating."]
## From pattern to process root cause

Each pattern narrows where an engineer should look first. These are common associations, not diagnoses: tool history, lot genealogy and inline metrology confirm the actual cause.

**Center**: failures clustered in the middle. A center-to-edge non-uniformity in a radially symmetric process: gas depletion or showerhead geometry in CVD changes film thickness with radius, and CMP carrier-head zone pressure can over- or under-polish the center (removal rate scales with pressure × velocity, per Preston's equation). *Check first:* film-thickness radial profile, CMP center-zone pressure, spin-coat settings.

**Donut**: a ring of failures partway out. Something differs at one specific radius: a heater or lamp zone boundary in thermal processes, a transition between CMP pressure zones, or an annular gas-distribution feature. Because reaction rates depend exponentially on temperature (Arrhenius), a few degrees of zone mismatch can shift deposition or etch rate noticeably. *Check first:* multi-zone heater calibration, CMP intermediate-zone pressure.

**Edge-Ring**: failures all around the edge. The wafer edge sees different conditions than the bulk: in plasma etch, the sheath bends near the edge and changes ion angle and etch rate, an effect the focus ring compensates for until it erodes. Edges also lose heat faster and see different gas-flow boundary layers. *Check first:* focus-ring wear vs. RF hours, edge temperature profile, edge-bead removal.

**Edge-Loc**: failures at one spot on the edge. A non-symmetric edge defect points to something fixed in position: robot end-effector contact, clamp or lift-pin marks, the notch region, or a pumping-port asymmetry. *Check first:* whether the location correlates with notch orientation or a specific handler.

**Loc**: a single cluster inside the wafer. A localized event: a particle or flake landing during processing, a reticle defect, or a local chuck hot spot. If the location repeats across wafers, suspect a fixed tool feature; if it moves, suspect particles. *Check first:* inline particle maps, reticle inspection.

**Scratch**: a thin line or arc. Something was dragged across the surface: agglomerated slurry abrasive or debris under the CMP pad, a damaged pad conditioner, or mechanical contact during handling. *Check first:* CMP pad and conditioner condition, slurry filtration.

**Random**: failures scattered everywhere. Randomly arriving particles or contamination: filter or chemical purity issues, chamber flaking between cleans, or marginal electrical parameters. *Check first:* chamber clean schedule, filter status, parametric test margins.

**Near-full**: almost every die failed. A major excursion rather than a drift: a skipped step, wrong recipe, a tool fault mid-process, or a probe/tester problem. *Check first:* lot history, tool alarms, re-test the wafer.
## Approach

1. **Data:** WM-811K (Wu et al., 2015), downloaded from [Kaggle](https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map): 811,457 wafer maps from a real fab, 172,950 labeled into 9 classes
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
- Near-full has only 31 test wafers (149 total), so its per-class scores are noisy.
- The CNN vs. CNN + TTA choice was made on the test set; a stricter protocol would select it on validation.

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
M.S. Chemical Engineering, UC Berkeley. I'm interested in semiconductor process engineering, and in using data to find root causes faster. [LinkedIn](https://www.linkedin.com/in/aditi-amol-nikam-227a42254)
