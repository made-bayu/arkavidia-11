# CMLM Mask-Predict Encoder-Only Bundle (`3-Fold Plan: f3, f0, f2` + Optional `f1, f4`)

Pure Bidirectional Encoder-Only (`is_causal=False`, zero decoder, FAQ #1–#20 compliant) with:
- **CMLM Uniform Random Partial Masking** (`--cmlm-prob 0.70`, `p_mask ~ Uniform(0.15, 0.90)`).
- **Iterative Confidence Mask-Predict Inference** (`--refine-steps 3 --refine-len-beam 2 --refine-blend 0.75`).
- **Per-Fold GPU Budget (Warm-Start):** `~1.6–2.8h` train (`10k` steps) + `~0.7–0.8h` eval (`Test TTA=5` + `OOF TTA=2`, `beam=16`) = **`~2.3–3.6h` GPU quota/fold**.
- **Active 3-Fold Plan (`f3 + f0 + f2`):** **`~7.0–10.5h` cumulative Kaggle GPU quota** (`~5–7h` wall-clock with 2 parallel), leaving ~`20h` quota intact (`f1, f4` optional).

## Linux Commands (Friend Machine)

```bash
# 1. Clone or pull latest repo
git clone https://github.com/made-bayu/arkavidia-11.git && cd arkavidia-11
# (or if already cloned: git checkout -- . && git pull origin main)
cd task-3/kaggle_bundles/cmlm_enc_5fold

# 2. Authenticate Kaggle CLI (accept task-3-datavidia-11-0 competition rules on Kaggle first!)
export KAGGLE_API_TOKEN="$(kaggle auth print-access-token)"

# 3. Configure metadata for your Kaggle username:
chmod +x setup_friend.sh
./setup_friend.sh <YOUR_KAGGLE_USERNAME> --with-ckpts bayudiatmika/ark3-enc-ckpts
# (Or without shared ckpts, scratch ~3.8h train + ~45m eval per fold: ./setup_friend.sh <YOUR_KAGGLE_USERNAME>)

# 4. Upload private code dataset once (use `kaggle datasets version -p dataset_cmlm_code -m "update"` on updates):
kaggle datasets create -p dataset_cmlm_code
sleep 12 && kaggle datasets status <YOUR_KAGGLE_USERNAME>/ark3-cmlm-code

# 5. Push Wave 1 (2 concurrent T4x2 GPU jobs = ~5–7h GPU quota):
kaggle kernels push -p k_f3
kaggle kernels push -p k_f0

# 6. Monitor progress:
kaggle kernels status <YOUR_KAGGLE_USERNAME>/ark3-cmlm-f3
kaggle kernels status <YOUR_KAGGLE_USERNAME>/ark3-cmlm-f0

# 7. Once a slot frees (~2.3–3.6h), push Fold 2 to complete the 3-fold set (~7–10.5h total quota):
kaggle kernels push -p k_f2

# 8. Download completed outputs:
for f in 3 0 2; do
  kaggle kernels output <YOUR_KAGGLE_USERNAME>/ark3-cmlm-f$f -p out_cmlm_f$f
done
```
