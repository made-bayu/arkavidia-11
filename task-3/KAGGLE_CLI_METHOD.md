# KAGGLE_CLI_METHOD.md — Kaggle CLI Authentication & Operational Guide

## 1. Authentication Mechanism (CLI 2.2.5)

Kaggle CLI 2.2.5 uses `kaggle auth`, **not** the legacy `kaggle.json` API key.

```powershell
# One-time interactive setup (opens browser, run once per machine):
kaggle auth login
# -> Stores a refresh token in C:\Users\diatm\.kaggle\credentials.json

# Every new shell session (env vars do not persist across shells):
$env:KAGGLE_API_TOKEN = kaggle auth print-access-token
```

`print-access-token` mints a short-lived bearer token (~147 chars) non-interactively from the cached refresh token.
* `~/.kaggle/kaggle.json` is a legacy leftover and invalid here. Do not create or reference it.
* Verify connectivity safely:
  ```powershell
  $env:KAGGLE_API_TOKEN = kaggle auth print-access-token
  kaggle competitions list --group entered
  ```

---

## 2. Hard Security Rules

```powershell
# CORRECT: Token lands in memory/env var, nothing prints to stdout/logs
$env:KAGGLE_API_TOKEN = kaggle auth print-access-token

# FORBIDDEN: NEVER print or echo the token under any circumstances
echo $env:KAGGLE_API_TOKEN
```

* **Never run `kaggle auth print-access-token` standalone**; never log or paste token output.
* If a token accidentally leaks:
  ```powershell
  kaggle auth revoke
  kaggle auth login --force
  ```

---

## 3. Frequently Used Commands

```powershell
# Check kernel execution status
kaggle kernels status <owner>/<kernel-slug>

# Stream or redirect kernel logs
kaggle kernels logs <owner>/<kernel-slug> *> logs/kernel.log

# Download kernel outputs
kaggle kernels output <owner>/<kernel-slug> -p artifacts/staging/<run_dir>

# Push a kernel with accelerator
kaggle kernels push -p ./kernel_dir --accelerator NvidiaTeslaT4x2

# List user kernels
kaggle kernels list --mine --page-size 40

# Submit predictions (USER ONLY - AGENTS DO NOT AUTO-SUBMIT)
kaggle competitions submit <competition-slug> -f <submission.csv> -m "<description>" --wait
```

---

## 4. Known Traps & Fixes

| Trap | Symptom | Root Cause / Fix |
|---|---|---|
| **Reading output of a RUNNING kernel** | Staging dir has 1–2 files, 0 bytes, `.kaggle-partial` suffix | Wait for `COMPLETE` or `ERROR`. `.kaggle-partial` indicates an active transfer. |
| **Concluding "files were never saved"** | 2 files, 0 MB in staging | Check for an active background `kaggle kernels output` download process first. |
| **CLI log empty while kernel runs** | 2–6 bytes logged | Kaggle buffers output; UI shows live logs. A small CLI log is not evidence of a hang. |
| **BOM in metadata** | `Unexpected UTF-8 BOM` | Ensure `kernel-metadata.json` is saved as standard UTF-8 without BOM (avoid PowerShell default `Set-Content` without explicit utf8NoBOM). |
| **Relative path in dataset creation** | Mangled temp path | Always supply absolute paths on Windows for `kaggle datasets create -p <dir>`. |
| **PowerShell native command errors** | `$LASTEXITCODE = 1` on a successful Python run | Scikit-learn or PyTorch warnings on stderr trigger PowerShell `NativeCommandError`. Verify run success by output files/metrics, not `$LASTEXITCODE`. |
| **GPU quota limits** | `Maximum batch GPU session count of 2 reached` | Max 2 concurrent GPU sessions allowed. |
| **Kernel cancellation** | — | `kaggle kernels cancel` is forbidden; cancel directly via the Kaggle web UI. |

---

## 5. Noise-Filtered Shell Wrapper

Use this pattern when running Python scripts in PowerShell to prevent stderr warnings from triggering false failures:

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTHONPATH=(Join-Path $PWD 'tools\pylibs')
& '..\.venv\Scripts\python.exe' -B script.py *> logs/run.log
Write-Output ('exit ' + $LASTEXITCODE)
Get-Content logs/run.log | Where-Object {
  $_ -notmatch 'UserWarning|warnings.warn|values do not sum|^\+|At line|CategoryInfo|FullyQualified|python.exe :'
}
```

---

## 6. Verification Example

```powershell
$env:KAGGLE_API_TOKEN = kaggle auth print-access-token
kaggle kernels status bayudiatmika/r08-xgb-lean
kaggle kernels output bayudiatmika/r08-xgb-lean -p (Join-Path $PWD 'artifacts\staging\xgb')
```
*Note: Kaggle CLI is installed globally (version 2.2.5). Do not call `python -m kaggle` inside the local venv.*
