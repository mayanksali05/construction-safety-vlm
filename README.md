# Construction Safety VLM

Development of a Domain-Specific Vision-Language Model for Construction Site
Safety Inspection (M.Tech major project, Nirma University).

This repo covers **plan step 1: the zero-shot baseline** of Qwen2-VL-2B on
the ConstructionSite 10k test split, and **plan step 2: QLoRA fine-tuning**.

## Layout

| Path | What it does |
|---|---|
| `src/rules.py` | The 4 safety rules, word for word from the dataset card |
| `src/data.py` | Reads the `rule_k_violation` fields into true / false labels |
| `src/prompts.py` | The baseline prompt and the parser for the model's JSON answer |
| `scripts/01_inspect_dataset.py` | Downloads the dataset and checks counts against the paper |
| `scripts/02_run_baseline.py` | Runs the model on the test split, saves predictions |
| `scripts/03_evaluate.py` | Per-rule precision / recall / F1 |
| `src/ft_data.py` | Validation hold-out, balanced training examples, zoom crops and look-alike examples (run 2) |
| `src/vlm.py` | Model loading (4-bit option) and prompt helpers for 04-05 |
| `scripts/04_finetune.py` | QLoRA fine-tuning on the train split (resumable) |
| `scripts/05_predict.py` | P(yes) per image and rule, for the base or fine-tuned model |
| `scripts/06_thresholds.py` | Picks a threshold per rule on validation, applies it to test, prints AP |
| `scripts/07_kaggle_pipeline.py` | One command for a whole run on Kaggle: train, score on both GPUs, print the tables |
| `src/severity.py` | Plan step 3: violation type -> severity (OSHA scale) -> corrective action -> OSHA basis |
| `scripts/08_severity_labels.py` | Writes the severity / action label of every violation to `outputs/severity/` |
| `scripts/09_generate.py` | Lets a model write its full answer (reason, severity, action) for every true test violation |
| `scripts/10_eval_severity.py` | Scores severity accuracy, severity F1 and corrective actions |
| `scripts/11_export_test_images.py` | Saves 25 test images (5 per rule + 5 safe) and the annotators' answers to `test_images/` |
| `scripts/12_app_check.py` | Runs the demo app's inspector on those images and compares it with the annotators (`summary.md`) |
| `app/` | Streamlit demo: upload a photo, get verdict, severity and action per rule |
| `slurm/baseline.sbatch` | Cluster job for steps 02 + 03 |
| `notebooks/01_dataset_analysis.ipynb` | Explores the whole dataset: counts, attributes, image sizes, boxes, quality checks |

## Run order on the cluster

```bash
# 1. Environment (once)
python -m venv .venv && source .venv/bin/activate
pip install torch torchvision   # pick the build for the cluster's CUDA version
pip install -r requirements.txt

# 2. Check the data (login node, needs internet)
export HF_HOME=$PWD/hf_cache
python scripts/01_inspect_dataset.py

# 3. Smoke test on 20 images (on a GPU node)
python scripts/02_run_baseline.py --limit 20 --out outputs/smoke.jsonl
python scripts/03_evaluate.py outputs/smoke.jsonl

# 4. Full baseline
mkdir -p logs && sbatch slurm/baseline.sbatch
```

Edit the two lines marked `EDIT` in `slurm/baseline.sbatch` first (partition
and environment activation).

## Run on the laptop first (Windows, GTX 1650 4 GB)

The laptop is for checking that everything works, not for the final numbers.
Open PowerShell in this folder:

```powershell
# 1. Environment (once). Everything stays on E:.
python -m venv venv-vlm
.\venv-vlm\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt

# 2. Keep the model and dataset downloads on E: (run in every new window)
$env:HF_HOME = "$PWD\hf_cache"

# 3. GPU visible? Should print True and the GTX 1650.
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"

# 4. Check the data (no GPU needed; downloads the whole dataset)
python scripts\01_inspect_dataset.py

# 5. Smoke test: 20 images, 4-bit model, one image at a time
python scripts\02_run_baseline.py --limit 20 --load-4bit --batch-size 1 --max-pixels 401408 --out outputs\smoke.jsonl
python scripts\03_evaluate.py outputs\smoke.jsonl
```

- `--load-4bit` shrinks the model so it fits in 4 GB. It changes the results
  slightly, so the numbers reported in the thesis should come from the
  full-precision run on the cluster.
- `--max-pixels 401408` (= 512 x 28 x 28) limits image size to save GPU
  memory. If you still get "CUDA out of memory", try `--max-pixels 200704`.
- If the GPU check says "Torch not compiled with CUDA enabled", the CPU
  build of PyTorch got installed. Fix:
  `pip uninstall -y torch` then
  `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126`.
- In cmd.exe, set the cache folder with `set HF_HOME=%CD%\hf_cache`
  instead of the `$env:` line.

## Things to know before trusting the numbers

- **Step 2 must print "All counts match the paper".** If it does not, the
  label reading in `src/data.py` is wrong for the real data format and the
  baseline numbers would be meaningless.
- **The prompt is ours**, not the one from the ConstructionSite 10k paper.
  Before putting our numbers next to the published GPT-4o / LLaVA numbers,
  check the paper's prompt and metric definition and note any difference.
- Metrics are image-level: for each rule, "does this image contain a
  violation, yes or no". Bounding boxes are not evaluated yet.
- Answers the parser cannot read are counted as "no violation" and shown in
  the `unparsed` column.
- The model inference script has not been run yet (it needs a GPU). The
  label reading, answer parsing and metric code were tested on synthetic
  data.

## Step 2: fine-tuning (QLoRA)

```bash
# 1. Smoke test: 20 steps. Check the "supervised text" line and memory.
python scripts/04_finetune.py --out-dir outputs/ft_smoke --max-steps 20

# 2. Full run (1 epoch, about 490 optimizer steps). Same command resumes.
python scripts/04_finetune.py --out-dir outputs/ft_qlora_r16

# 3. Scores on the validation hold-out and the test split
python scripts/05_predict.py --adapter outputs/ft_qlora_r16/final --split val
python scripts/05_predict.py --adapter outputs/ft_qlora_r16/final --split test

# 4. Thresholds from validation, metrics on test
python scripts/06_thresholds.py --val outputs/pyes_ft_qlora_r16_val.jsonl --test outputs/pyes_ft_qlora_r16_test.jsonl
python scripts/03_evaluate.py outputs/pyes_ft_qlora_r16_test.tuned.jsonl

# 5. Same scoring for the base model, for a like-for-like comparison
python scripts/05_predict.py --adapter none --split val
python scripts/05_predict.py --adapter none --split test
python scripts/06_thresholds.py --val outputs/pyes_base_val.jsonl --test outputs/pyes_base_test.jsonl
python scripts/03_evaluate.py outputs/pyes_base_test.tuned.jsonl
```

- Training uses only the train split. 10% of it (709 images, fixed by a hash
  of image_id) is held out for choosing thresholds. The test split is used
  only for the final numbers.
- The validation hold-out has few rare-rule violations (7 harness, 13 edge,
  4 blind spot), so thresholds for those rules are rough. Average precision
  (AP), printed by 06, does not need a threshold and is the steadier measure.
- Training and scoring use the same yes/no prompt as the baseline.
- On Kaggle, run `pip uninstall -y torchao` after installing the packages.
  Kaggle ships an old torchao, and peft then fails when 05 loads the adapter.

### Run 2: smarter examples for the rare rules

```bash
python scripts/04_finetune.py --out-dir outputs/ft_run2 --zoom-crops --hard-negatives --preview 8
```

Same number of training examples and steps as run 1 (3,918 and 490); only
the examples for rules 2-4 change:

- `--zoom-crops`: the repeated copies of a violation image are no longer
  identical. One is the full image, one is mirrored, the rest are zoomed-in
  crops (35-70% of each side, enlarged up to 1.5x) that always contain the
  annotated violation box. For the blind-spot rule the nearest excavator is
  kept in the crop too. No-violation examples get the same share of mirrored
  images and crops.
- `--hard-negatives`: 70% of the no-violation examples are look-alike images
  (people on scaffolds / roofs for the harness rule, excavations and trenches
  for the edge rule, excavators with people for the blind-spot rule). Reason:
  on the validation hold-out, run 1's false alarms were almost all
  look-alikes (harness 18 of 22, edge 21 of 26, blind spot 4 of 5).
- `--preview N` saves N training images per rule in `<out-dir>/preview`, with
  the question and answer for each in `index.txt`.
- Evaluation is unchanged: full, unmodified images (05, 06, 03).
- `05_predict.py --shard i/n` splits scoring over several GPUs.

On Kaggle (GPU T4 x2) the whole run is one command, safe to leave running:

```bash
python scripts/07_kaggle_pipeline.py --name run2 --train-args "--zoom-crops --hard-negatives --preview 8"
```

## Step 3: severity and corrective action

Labels are rule-based and were approved by the guide (November 2026).
`src/severity.py` reads the violation type from the annotator's reason
(for PPE: which item is missing; a hard hat mentioned only to identify a
worker is not counted) and assigns:

- a severity on the OSHA scale (Field Operations Manual, CPL 02-00-164,
  Chapter 6): High / Medium / Low by the most serious injury that could
  reasonably be expected;
- a corrective action based on the OSHA construction standard (29 CFR 1926)
  stored in `basis`. Several missing items: highest severity, all actions.

| Type | Severity | Basis |
|---|---|---|
| No harness at height (rule 2) | High | 1926.501(b)(1) |
| Unprotected excavation edge (rule 3) | High | 1926.501(b)(7)(i) |
| Worker in excavator blind spot / swing area (rule 4) | High | OSH Act 5(a)(1), OSHA interpretation 16 Jan 2003; 1926.602(a)(9)(ii) |
| No hard hat | High | 1926.100(a) |
| No high-visibility vest (mostly at night) | Medium | 1926.651(d); 1926.95(a) |
| No eye / face protection | Medium | 1926.102(a)(1) |
| No safety shoes | Medium | 1926.96 |
| Improper clothing (shorts, bare shoulders) | Low | 1926.95(a) |
| PPE item not stated (3 reasons) | Medium | 1926.95(a) |

Counts (train / test): High 774 / 389, Medium 75 / 28, Low 42 / 19.

Training target with `--structured` (prompt `inspect`):
`Yes. Reason: <annotator reason> Severity: High. Action: <action>` or `No.`

```bash
python scripts/08_severity_labels.py          # label table for the thesis
python scripts/07_kaggle_pipeline.py --name run3 --structured --train-args "--preview 8"
```

Run 3 uses run 1's training images (same 3,918 examples, same order); only
the answers are longer, so detection can be compared with run 1 directly.
After scoring, the fine-tuned and the base model write answers for all 436
true test violations (+25 non-violations per rule) and 10 reports severity
accuracy / F1 and action match.

## Demo app

`run_app.bat` (or `streamlit run app/streamlit_app.py`) needs the Run 3
adapter and its `*thresholds.json` in `models/run3`. The Kaggle thresholds
were tuned on 16-bit base weights; on a GPU under 8 GB the app loads the
base in 4-bit and warns that scores shift slightly. For matching thresholds,
run `tune_4bit_thresholds.bat` once: it scores the validation hold-out with
`05_predict.py --load-4bit`, runs `06_thresholds.py --val <file>` without
`--test`, and copies the result into `models/run3`.

To check the app against the annotators on the 25 exported test images
(on Kaggle, with 16-bit weights and the Kaggle thresholds):

```bash
python scripts/11_export_test_images.py
python scripts/12_app_check.py --adapter <ft_run3/final> \
    --thresholds 0.067547,0.519521,0.136608,0.187133 --out /kaggle/working/app_check
```

## Dataset

`LouisChen15/ConstructionSite` on HuggingFace. 7,009 train / 3,004 test
images. Licence tag on the dataset card: `cc-by-nc-4.0`.

Citation as given on the dataset card: Chen and Zou (2026), "Are large
pre-trained vision language models effective construction safety
inspectors", Data-Centric Engineering, vol. 7, e11.

## Next steps (from the project plan)

3. Add severity and corrective-action labels; fine-tune again.
4. Add regulation citations (OSHA 29 CFR 1926, Indian OSH Code / BOCW).
5. One comparison table.
