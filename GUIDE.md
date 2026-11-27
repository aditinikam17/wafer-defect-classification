# The Step-by-Step Guide: from zero to a finished project 🍪

This guide walks you through the whole project, from "I have a zip file" to "there's a live demo link
on my resume." Do the steps in order and tick the boxes as you go.

**What you'll have at the end**
- A public GitHub repo with clean code, 4 notebooks, charts and a strong README
- A trained CNN and a Random Forest baseline, with honest, fair scores
- Grad-CAM heat maps and a pattern → process root-cause write-up
- A live web demo anyone can click
- A resume bullet and interview answers you fully understand

**Rough time plan** (part-time, a few hours at a time)

| Week | What |
|---|---|
| 1 | Steps 1-5: accounts, GitHub, data, practice run, EDA |
| 2 | Steps 6-7: baseline + CNN, plus a few experiments |
| 3 | Steps 8-10: Grad-CAM, README, demo |
| 4 | Step 11: polish, resume, practice explaining it out loud |

---

## Step 1 · Make three free accounts
- [ ] **GitHub** (github.com): where your code lives. Pick a professional username (it goes on your resume).
- [ ] **Kaggle** (kaggle.com): where the dataset lives.
- [ ] **Google**: you probably have one. It gives you **Colab** (free computer with a GPU) and **Drive** (storage).

## Step 2 · Put the code on GitHub
1. Unzip `wafer-defect-classification.zip` on your computer.
2. On GitHub, click **+ → New repository**.
   - Name: `wafer-defect-classification` (exactly this; the notebooks expect it)
   - **Public** (so recruiters, and Colab, can see it)
   - Don't add a README (you already have one) → **Create repository**
3. On the new empty repo page, click **"uploading an existing file"**.
4. Open the unzipped folder, select **everything inside it** (`app`, `notebooks`, `src`, `tests`,
   `README.md`, `GUIDE.md`, `requirements.txt`, `.gitignore`) and drag it into the browser.
   - On a Mac, `.gitignore` is hidden: press **Cmd + Shift + .** in Finder to show hidden files.
5. Write a message like "Initial project structure" → **Commit changes**.

- [ ] Your repo shows the folders and the README on its front page.

> Later, if you want to work like a pro, learn `git clone` / `git commit` / `git push` or GitHub Desktop.
> Dragging files into the browser is completely fine to start.

## Step 3 · Get the data into Google Drive
1. In Google Drive, make these folders: `My Drive/wafer_project/data/raw/`
2. Get `LSWMD.pkl` into that `raw` folder. Pick **one** way:

**Way A: by hand (easiest to understand)**
1. On Kaggle, search **"WM-811K wafer map"** and open the dataset.
2. Click **Download**, unzip it, find `LSWMD.pkl`.
3. Upload it to `My Drive/wafer_project/data/raw/`. It's a big file (gigabytes), so let it finish.

**Way B: straight from Kaggle to Drive (faster, no big upload from your laptop)**
1. Kaggle → your profile picture → **Settings → API → Create New Token**. A file `kaggle.json` downloads.
2. Open a new Colab notebook (colab.research.google.com → New notebook) and run these cells:
   ```python
   from google.colab import drive, files
   drive.mount('/content/drive')
   files.upload()            # choose kaggle.json
   ```
   ```python
   !mkdir -p ~/.kaggle && mv kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json
   # Replace OWNER/DATASET with the part of the dataset's URL after kaggle.com/datasets/
   !kaggle datasets download -d OWNER/DATASET -p /content/drive/MyDrive/wafer_project/data/raw --unzip
   !ls -la /content/drive/MyDrive/wafer_project/data/raw
   ```
3. If `LSWMD.pkl` landed inside a subfolder, move it up so the path is exactly
   `My Drive/wafer_project/data/raw/LSWMD.pkl`.

- [ ] `LSWMD.pkl` is at `My Drive/wafer_project/data/raw/LSWMD.pkl`

## Step 4 · Practice run with fake wafers (about 15 minutes)
This checks that everything works *before* you spend time on the real data.

1. Go to **colab.research.google.com** → **File → Open notebook → GitHub** tab.
2. Type your GitHub username, pick the repo, and open `notebooks/01_eda.ipynb`.
3. In the first code cell (SETUP), change:
   - `GITHUB_USER = "your-username"`
   - `USE_FAKE_DATA = True`
4. **Runtime → Run all**. Colab asks to connect to Google Drive: allow it.
5. Do the same for `02_baseline`, `03_cnn` and `04_explainability` (each with `USE_FAKE_DATA = True`).

What "working" looks like: no red errors, charts appear, and a `wafer_project` folder in Drive fills up
with `results_FAKE/` and `models_FAKE/`. Fake wafers are *easy*, so the scores will be near perfect.
That's expected. Real data is harder.

- [ ] All 4 notebooks ran on fake data

> **Saving your edits:** a notebook opened from GitHub isn't saved automatically. You only change two
> settings at the top, so that's fine. If you want to keep notes inside a notebook, use
> **File → Save a copy in GitHub**.

## Step 5 · Notebook 01: explore the real data (about 30 minutes)
Open `01_eda.ipynb`, set `USE_FAKE_DATA = False`, **Run all**.

What happens:
1. Loads `LSWMD.pkl` (1-3 minutes). If you see an error here, see Troubleshooting.
2. Counts labeled vs. unlabeled wafers (~173k labeled).
3. Class-count chart. Look at how tiny Near-full and Donut are next to "none".
4. Example grid. **Spend real time here.** Learn to recognize each pattern by eye.
5. Map sizes, failure fractions per pattern.
6. Resizing check (values stay 0/1/2).
7. Builds and saves `wafers_64.npz` with the lot-grouped train/val/test split.

**Write down** (in a notes doc, for your README): how imbalanced the data is, which patterns look alike,
anything surprising.

- [ ] `wafer_project/data/processed/wafers_64.npz` exists
- [ ] `wafer_project/results/` has `class_counts.png`, `examples_grid.png`

## Step 6 · Notebook 02: the baseline (about 30-45 minutes, mostly waiting)
Open `02_baseline.ipynb` → `USE_FAKE_DATA = False` → **Run all**.

1. Shows the 25 hand-made clues for one wafer of each class.
2. Computes clues for all wafers. **This is the slow part (~10-25 min).** It's saved to Drive, so you
   only wait once.
3. **Radial failure profile chart.** This is a great README figure: it shows the physics directly
   (Center peaks at the center, Edge-Ring at the edge, Donut in between).
4. Trains the Random Forest, prints validation scores, then the **test** scores once.
5. Confusion matrix + feature importance.

**Write down:** test macro-F1, the best and worst classes, the top mix-ups, and *why* they get mixed up
physically. Do the most important features make physical sense?

- [ ] `results/baseline_metrics.json` exists. Your macro-F1: ______

## Step 7 · Notebook 03: the CNN (about 30-60 minutes)
1. Open `03_cnn.ipynb`. **First: Runtime → Change runtime type → T4 GPU → Save.**
2. `USE_FAKE_DATA = False` → **Run all**.

What happens:
1. Shows the 8 rotations/flips of one wafer (your "physics-valid augmentation" figure).
2. Shows the training pile before and after balancing.
3. Trains. Each epoch prints the validation macro-F1; the best model is saved to Drive automatically.
   It stops early when it stops improving.
4. Test scores, with and without test-time augmentation (TTA), plus a confusion matrix.
5. **CNN vs. Random Forest bar chart** per class.
6. A grid of mistakes. Look at them! Some real labels are arguably wrong or ambiguous, and noticing
   that is a sign of a thoughtful engineer.

**Optional experiments** (this is where you learn the most). Change **one** setting at a time in the
"Train" cell, re-run from there, and keep a little table:

| Run | Change | Val macro-F1 | Test macro-F1 | Notes |
|---|---|---|---|---|
| 1 | default | | | |
| 2 | `cfg.loss = "focal"` | | | |
| 3 | `cfg.weight_power = 1.0` | | | |
| 4 | `cfg.max_none = 40000` | | | |

Choose your best setup **using validation scores**, not test. Then report its test score once. (Picking
by test score is quietly cheating on the final exam.) Each run overwrites `cnn_best.pt`, so finish with
your chosen setup.

> **Colab disconnected mid-training?** Free Colab times out sometimes. The best model so far is already
> saved in Drive. Just reconnect and re-run.

- [ ] `models/cnn_best.pt` and `results/cnn_metrics.json` exist. CNN macro-F1: ______

## Step 8 · Notebook 04: explainability + root causes (about 15 minutes)
`04_explainability.ipynb` → `USE_FAKE_DATA = False` → **Run all** (GPU optional).

1. **Grad-CAM grid:** for each class, wafers next to their heat maps. Does the heat sit where the
   physics says it should?
2. Grad-CAM on mistakes: where was the model confused?
3. **Root-cause table**, saved as `results/root_cause_table.md`.
4. Saves `demo_samples.npz` (a few test wafers per class) for the web app.

**Now make it yours:** rewrite the root-cause explanations in your own words, adding anything from your
classes or research (transport phenomena, reaction kinetics, plasma, thin films). That's the part an
interviewer will ask about, and the part no one else's version has.

## Step 9 · Put your results on GitHub and fill in the README
1. In Google Drive, download:
   - everything in `wafer_project/results/` (`.png`, `.json`, `.md`)
   - `wafer_project/models/cnn_best.pt`
   - `wafer_project/demo_samples.npz`
2. On GitHub, upload them:
   - the results files → into a `results/` folder (on the upload page, drag the whole `results` folder)
   - `cnn_best.pt` → into `models/` (go to *Add file → Upload files* and drag a `models` folder containing it)
   - `demo_samples.npz` → into `app/`
3. Edit `README.md` on GitHub (pencil icon ✏️). Fill in every `TODO`:
   - your numbers in the Results table (from the `.json` files)
   - 2-3 sentences under the confusion matrix and the Grad-CAM image
   - paste your root-cause table
   - your "About me" line
4. Read the README top to bottom as if you were a recruiter with 60 seconds.

- [ ] README has real numbers, real images, and no TODOs left

## Step 10 · Launch the live demo (about 15 minutes)
1. Go to **share.streamlit.io** and sign in with GitHub.
2. **Create app** → pick your repo → branch `main` → main file path: `app/streamlit_app.py` → **Deploy**.
3. Wait a few minutes while it installs (the first build is slow because of PyTorch).
4. Open the app, pick a demo wafer, and check that the prediction, heat map and root-cause card appear.
5. Copy the app's link into the top of your README (replace `https://YOUR-APP.streamlit.app`).

If the build fails or runs out of memory, see Troubleshooting. The app also runs locally:
`pip install -r requirements.txt` then `streamlit run app/streamlit_app.py`.

- [ ] Live demo link works and is in the README

## Step 11 · Resume, LinkedIn and interviews

**Resume bullet** (fill in your numbers):
> Developed a CNN-based wafer map defect classifier on 170k+ fab test maps (WM-811K), achieving X.XX
> macro-F1 across 9 failure patterns (vs. X.XX for a physics-feature Random Forest baseline); handled
> ~1000:1 class imbalance with physics-valid rotational augmentation and weighted loss, and used
> Grad-CAM to link predicted patterns to likely process root causes (CVD, etch, CMP).

**Questions an interviewer may ask (practice out loud):**

| Question | What a strong answer covers |
|---|---|
| Why macro-F1 and not accuracy? | 85% are "none"; a do-nothing model gets ~85% accuracy. Macro-F1 weights every class equally. |
| Why split by lot? | Wafers in a lot are processed together and look alike, so mixing lots across train/test inflates scores. |
| Why is rotation a valid augmentation? | Wafers are circular; the failure mechanism doesn't depend on orientation. Limitation: the notch. |
| Why nearest-neighbor resizing? | Die states are categories (no die / pass / fail); blending creates meaningless values. |
| Which classes were hardest and why? | Use your confusion matrix, e.g. Loc vs. Edge-Loc differ only in where the cluster sits. |
| How would a fab actually use this? | Auto-flag excursions, route wafers to the right module owner, track pattern frequency per tool/chamber over time (SPC on pattern rates). |
| What would you do with more time or real fab data? | Link patterns to tool/chamber history, use the unlabeled 640k maps (semi-supervised learning), multi-label for mixed patterns, detect new unknown patterns. |
| Explain Edge-Ring physically. | Your own words from Step 8: plasma sheath bending, focus-ring wear, edge temperature, gas depletion... |

**LinkedIn post idea:** one image (the Grad-CAM grid), 4-5 sentences on the problem, what you found
and one surprising insight, plus the GitHub and demo links.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `FileNotFoundError ... LSWMD.pkl` | The file isn't at `My Drive/wafer_project/data/raw/LSWMD.pkl`. Check the folder names and capitals. |
| Error while loading the pickle (mentions `pandas.indexes` or another module) | The code already includes a fix for old pandas files. If it still fails, copy the full error message and ask for help. It's usually a one-line fix. |
| `git clone` failed / `No module named 'src'` | Check `GITHUB_USER` is right and the repo is **public** and named exactly `wafer-defect-classification`. |
| Colab runs out of memory (RAM) | Runtime → Restart session, then run only the notebook you need. Close other Colab tabs. |
| Training is very slow | You're probably on CPU. Runtime → Change runtime type → T4 GPU. |
| "No GPU available" in Colab | Free GPU time is limited per day. Wait a few hours or train with fewer epochs. |
| `baseline_metrics.json` not found in notebook 03 | Run notebook 02 first (with the same `USE_FAKE_DATA` setting). |
| `cnn_test_probs.npy` not found in notebook 04 | Run notebook 03 first. |
| Streamlit app: model file not found | Upload `cnn_best.pt` to the `models/` folder in your GitHub repo. |
| Streamlit build fails or out of memory | In the app's settings choose Python 3.11 or 3.12. `app/requirements.txt` uses the smaller CPU-only PyTorch; make sure that file is in the repo. |
| Want to check everything works on your laptop | `pip install -r requirements.txt` then `pytest -q` (runs on fake wafers, no download needed). |

---

## What every file does

| File | Job |
|---|---|
| `src/config.py` | Class names, image size, random seed |
| `src/data.py` | Open the old pickle, unwrap labels, resize, lot-grouped split, save `.npz` |
| `src/features.py` | The 25 hand-made clues (rings, pizza slices, clumps, Radon lines) |
| `src/baseline.py` | Random Forest training + feature importance |
| `src/model.py` | The CNN |
| `src/train.py` | Balancing, augmentation, weighted/focal loss, training loop, TTA prediction |
| `src/evaluate.py` | Per-class report, macro-F1, confusion matrix, top mix-ups |
| `src/gradcam.py` | Grad-CAM heat maps |
| `src/root_causes.py` | Pattern → physics → what to check |
| `src/viz.py` | Wafer map plotting |
| `src/synthetic.py` | Fake wafers for practice runs and tests |
| `app/streamlit_app.py` | The live demo |
| `tests/test_smoke.py` | Automatic checks on fake data |

## After this project
Next up: Project 2 (SECOM yield prediction from sensor data). The same habits carry over: a fair split,
the right metric, a baseline before anything fancy, and always tying the model back to the physics.
