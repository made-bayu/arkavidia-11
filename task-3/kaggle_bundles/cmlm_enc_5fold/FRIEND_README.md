# CMLM Mask-Predict Encoder-Only Bundle (`f0..f4`, Linux Quickstart)

Pure Bidirectional Encoder-Only (`is_causal=False`, zero decoder, FAQ #1–#20 compliant) with:
- **CMLM Uniform Random Partial Masking** (`--cmlm-prob 0.70`, `p_mask ~ Uniform(0.15, 0.90)`).
- **Iterative Confidence Mask-Predict Inference** (`--refine-steps 3 --refine-len-beam 2 --refine-blend 0.75`).
- **All 5 Folds (`f0..f4`) Full OOF (`beam=16, eval_tta=2`) + Test (`beam=16, test_tta=5`)**.
- Auto-detects `model_enc_only_v1_f{k}.pt`: warm-starts in ~3.2h if `bayudiatmika/ark3-enc-ckpts` is shared with you, or trains cleanly from scratch in ~4.4h.

## Linux Commands (Friend Machine)

```bash
# 1. Clone or pull latest repo
git clone https://github.com/made-bayu/arkavidia-11.git && cd arkavidia-11
# (or if already cloned: git pull origin main)
cd task-3/kaggle_bundles/cmlm_enc_5fold

# 2. Authenticate Kaggle CLI (accept task-3-datavidia-11-0 competition rules on Kaggle first!)
#    Kaggle CLI >= 2.0:
export KAGGLE_API_TOKEN="$(kaggle auth print-access-token)"
#    (If classic ~/.kaggle/kaggle.json: chmod 600 ~/.kaggle/kaggle.json)

# 3. Configure metadata for your Kaggle username:
chmod +x setup_friend.sh
./setup_friend.sh <YOUR_KAGGLE_USERNAME>
# (OR if bayudiatmika added you as collaborator on bayudiatmika/ark3-enc-ckpts:)
# ./setup_friend.sh <YOUR_KAGGLE_USERNAME> --with-ckpts bayudiatmika/ark3-enc-ckpts

# 4. Upload private code dataset once:
kaggle datasets create -p dataset_cmlm_code

# 5. Push 2 folds at once (Kaggle allows 2 concurrent T4x2 GPU jobs):
kaggle kernels push -p k_f3
kaggle kernels push -p k_f0

# 6. Monitor progress:
kaggle kernels status <YOUR_KAGGLE_USERNAME>/ark3-cmlm-f3
kaggle kernels status <YOUR_KAGGLE_USERNAME>/ark3-cmlm-f0

# 7. Once a slot frees (~3.2h–4.4h), push remaining folds (up to 2 concurrent):
kaggle kernels push -p k_f1
kaggle kernels push -p k_f2
# then k_f4

# (Optional ~15-min job if bayudiatmika/ark3-enc-ckpts is shared: generate enc_only_v1 f2+f4 beam=16 OOFs)
# kaggle kernels push -p k_eval_f24

# 8. Download completed outputs:
for f in 0 1 2 3 4; do
  kaggle kernels output <YOUR_KAGGLE_USERNAME>/ark3-cmlm-f$f -p out_cmlm_f$f
done
```
