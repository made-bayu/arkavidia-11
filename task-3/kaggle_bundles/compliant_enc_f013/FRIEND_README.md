# 100% Rule-Compliant Encoder-Only Bundle (`f0, f1, f3`)

- **Rule Compliance**: Zero LLMs, zero external data, zero decoder (`is_causal=False` pure Bidirectional Encoder), zero handcrafted operation search (`#4` / `#11` compliant), zero test-time training (`@torch.no_grad()` inference only), and `#18`-compliant EDA/alignment features only.
- **Model**: `AlignedBidirectionalEncoder` (`d_model=512, n_heads=8, n_layers=10, d_ff=1408` -> `~32.4M` params, `vocab=45` + 6 coordinate embeddings, parallel `[MASK]` slots + `len_head`).
- **Expected Kaggle `T4x2` Runtime**: `~3.5h` training + `~6 min` full `OOF` (`30,600` queries, `TTA=3`) + `~1.5 min` `test` (`4,700` queries, `TTA=5`) ≈ **`~3.7h` per fold** (`~11h` total quota for `f0 + f1 + f3`, running 2 in parallel).

---

## Option A — Kaggle CLI (Recommended, Fast)

1. Edit `"REPLACE_WITH_KAGGLE_USERNAME"` to your Kaggle username (e.g. `antdb123`) in:
   - `dataset_enc_code/dataset-metadata.json`
   - `k_f0/kernel-metadata.json`
   - `k_f1/kernel-metadata.json`
   - `k_f3/kernel-metadata.json`
2. Authenticate Kaggle CLI (`$env:KAGGLE_API_TOKEN = kaggle auth print-access-token` or `kaggle auth login`), then create the dataset & push 2 folds at once (`T4x2` max 2 concurrent GPU sessions):
   ```powershell
   kaggle datasets create -p dataset_enc_code
   kaggle kernels push -p k_f0
   kaggle kernels push -p k_f1
   ```
3. Once either `f0` or `f1` finishes (`~3.7h`), push Fold 3:
   ```powershell
   kaggle kernels push -p k_f3
   ```
4. Download all outputs cleanly:
   ```powershell
   kaggle kernels output <YOUR_USERNAME>/ark3-enc-only-f0 -p out_f0
   kaggle kernels output <YOUR_USERNAME>/ark3-enc-only-f1 -p out_f1
   kaggle kernels output <YOUR_USERNAME>/ark3-enc-only-f3 -p out_f3
   ```

---

## Option B — Kaggle Web UI (No CLI Needed)

1. Upload `dataset_enc_code/train_encoder_only.py` and `dataset_enc_code/folds_task_strat5_seed42.csv` as a private Kaggle Dataset (e.g. `ark3-enc-code`).
2. Create 2 Kaggle Notebooks (**Accelerator: GPU T4 x2**, **Internet: Off**):
   - Add Competition Data **`task-3-datavidia-11-0`** + your dataset **`ark3-enc-code`**.
   - Paste the contents of `k_f0/run_enc_f0.py` into Notebook 1 (`Save & Run All (Commit)`).
   - Paste the contents of `k_f1/run_enc_f1.py` into Notebook 2 (`Save & Run All (Commit)`).
3. After one finishes, run `k_f3/run_enc_f3.py` in Notebook 3.

---

## Option C — Single Colab `T4` Fallback (`~3.3h` per fold)

Upload `train.csv`, `test.csv`, `folds_task_strat5_seed42.csv`, and `train_encoder_only.py` into `/content/data` (or `/content`), then run one fold per session (`--n-layers 8` for faster single-GPU speed):

```bash
python3 train_encoder_only.py --fold 0 --run-id enc_only_v1 \
  --d-model 512 --n-heads 8 --n-layers 8 --d-ff 1408 \
  --max-steps 16000 --max-hours 3.2 --batch-size 8 --grad-accum 2 \
  --beam-size 6 --predict-test --test-tta 5 --eval-full --eval-tta 3
```

*(If a Colab session disconnects partway, resume from `/content/out_enc_f0/latest_enc_only_v1_f0.pt` via `--resume-ckpt ...`.)*

---

## Files to Copy Back to `artifacts/active/` for Local CPU Reranking

Send back all generated files per fold (`f0, f1, f3`):
- `oof_enc_only_v1_f{k}.npy` & `oof_enc_only_v1_f{k}_beams.json`
- `test_enc_only_v1_f{k}.npy` & `test_enc_only_v1_f{k}_beams.json`
- `metrics_enc_only_v1_f{k}.json` & `sub_enc_only_v1_f{k}.csv`
- *(Keep `model_enc_only_v1_f{k}.pt` in Drive/Kaggle/local for reproducibility)*

Then run locally on CPU (`0` GPU needed, `~5–10 min`):

```powershell
.\.venv\Scripts\python.exe "Arkavidia task 3\scripts\train_compliant_reranker.py" --folds 0 1 3
.\.venv\Scripts\python.exe "Arkavidia task 3\scripts\verify_submission.py" --sub sub_15_compliant_enc_rerank.csv --model none
```
