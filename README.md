# PI0.5 on a MetaX C550 · ApxInf #288

I used one 64 GiB C550 with MXMACA 3.10.2.6 and driver 3.100.1 for both runs. The inputs came from [the ApxInf checkpoint instructions](https://github.com/Yuanming-Wang/ApxInf/blob/e33574f8876b864f93a3926a232c1fab96094cc2/README.md#get-the-checkpoint). Both runs used the same `lerobot/pi05_libero_base` weights.

| Run | Source | Files |
| --- | --- | --- |
| LIBERO-10, Dec 13, 2026 | [e33574f8](https://github.com/Yuanming-Wang/ApxInf/tree/e33574f8876b864f93a3926a232c1fab96094cc2) | [500 episodes](libero500/results.jsonl) · [summary](libero500/summary.json) |
| CPU FP32 vs C550 BF16, Dec 15, 2026 | [dc9b8755](https://github.com/Yuanming-Wang/ApxInf/tree/dc9b87555c59d46f7952408eb9e8d0f37271cc28) | [Before the refactor](reference/baseline.json) · [Final check](reference/report.json) |

## Closed loop

I ran all ten tasks in a single process, with 50 trials per task, seed 7 and no warm start. The policy predicted 10 actions and the simulator took 5 before replanning. There were 10 denoising steps, 10 initial wait steps and a 520-action limit. The released LeRobot config has `chunk_size=50`, `n_action_steps=10` and `num_inference_steps=10`. These fields describe the prediction horizon, actions taken from the queue and denoising steps, respectively.

**467 of 500 episodes succeeded (93.4%).** The 33 unsuccessful trials reached 520 actions. All 500 task/trial pairs completed on their first attempt.

| Task ID | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Successes out of 50 | 47 | 49 | 49 | 49 | 47 | 50 | 48 | 49 | 32 | 47 |

Across 27,389 policy calls the mean model time was 49.0049 ms and mean inference time was 51.2129 ms. Each mean divides the total seconds for that field by the sum of `replans`. Simulator time is outside both measurements.

I checked the 36 recorded source hashes against `e33574f8876b864f93a3926a232c1fab96094cc2`. With the updated extension I repeated task 0, trial 0 separately. Both runs succeeded at step 276 after 56 calls, with `first_action_abs_checksum=14.249274253845215`. The published ledger contains only the original 500 trials.

### Reproduce the rollout

Run at the original revision from the repository root with LIBERO and the [evaluation dependencies](https://github.com/Yuanming-Wang/ApxInf/blob/e33574f8876b864f93a3926a232c1fab96094cc2/scripts/eval_libero.py), the Python frontend dependencies, Rust and MXMACA. Set `CKPT` to the checkpoint directory and `TOKENIZER` to the PaliGemma SentencePiece file. I used Python 3.12.11, NumPy 2.5.5, MuJoCo 3.3.0, robosuite 1.4.0, rustc 1.100.1 and mxcc 1.0.0.

```bash
set -eu
export MACA_PATH=${MACA_PATH:-/opt/maca}
export PATH="$MACA_PATH/mxgpu_llvm/bin:$MACA_PATH/bin:$PATH"
export LD_LIBRARY_PATH="$MACA_PATH/lib:$MACA_PATH/mxgpu_llvm/lib:${LD_LIBRARY_PATH:-}"
mkdir -p devlocal/maca-pi05
out=$(mktemp -d "$PWD/devlocal/maca-pi05/libero.XXXXXXXX")
export CARGO_TARGET_DIR="$out/target"
cargo build --locked --release -p apxinf-py --features maca,extension-module
ln -s "$CARGO_TARGET_DIR/release/libapxinf_py.so" "$out/apxinf_py.so"
export PYTHONPATH="$out:$PWD/python/apxinf:$PWD:${PYTHONPATH:-}"
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LP_NUM_THREADS=10
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -u scripts/eval_libero.py --backend in-process --device maca:0 \
  --model-dir "$CKPT" --norm-stats "$CKPT/norm_stats.json" --tokenizer "$TOKENIZER" \
  --precision bf16 --action-horizon 10 --num-views 2 --action-dim 7 \
  --suite libero_10 --tasks all --trials-per-task 50 --seed 7 --replan-steps 5 --max-steps 520 \
  --results-jsonl "$out/results.jsonl" --summary-json "$out/summary.json"
```

### Check the published data without a GPU

Run in the root of this evidence branch.

```bash
sha256sum -c SHA256SUMS
python3 - <<'PY'
import json
from pathlib import Path
p = Path("libero500")
rows = [json.loads(line) for line in (p / "results.jsonl").read_text().splitlines()]
summary = json.loads((p / "summary.json").read_text())
assert [(r["task_id"], r["trial_id"]) for r in rows] == [(i,j) for i in range(10) for j in range(50)]
assert all(r["status"] == "completed" and r["attempt"] == 1 for r in rows)
assert all(r["success"] or r["action_steps"] == 520 for r in rows)
assert all(r["seed"] == 7 and r["replan_steps"] == 5 and not r["warm_start"] for r in rows)
wins = sum(r["success"] for r in rows)
calls = sum(r["replans"] for r in rows)
assert wins == summary["successes"] == 467 and calls == summary["timing"]["total_inference_calls"] == 27389
print(wins, len(rows), calls)
for field in ("model", "inference"):
    ms = 1000 * sum(r[field + "_seconds"] for r in rows) / calls
    assert round(ms, 4) == summary["timing"]["per_call_ms"][field + "_ms"]
    print(field, round(ms, 4), "ms")
PY
```

## Full-checkpoint numerical comparison

I used the repository's two [frozen requests](https://github.com/Yuanming-Wang/ApxInf/tree/dc9b87555c59d46f7952408eb9e8d0f37271cc28/crates/apxinf-model/tests/fixtures/pi05_gpu). Each has two RGB views, a supplied latent, 50 predicted actions and 10 flow steps. The only change to the generated manifest was to add the C550 limits. The full [C550 commands](https://github.com/Yuanming-Wang/ApxInf/blob/dc9b87555c59d46f7952408eb9e8d0f37271cc28/doc/maca-pi05.md#full-checkpoint-reference-on-c550) materialize the requests, run the Rust test with `maca,openblas` and print the verdict. I used `OMP_NUM_THREADS=4` and `OPENBLAS_NUM_THREADS=4`.

I took a measurement on `e33574f8` first, then fixed these C550 thresholds before testing the revision. For each output compared to CPU FP32 I required cosine ≥ 0.9998, relative L2 ≤ 0.02 and maximum absolute error ≤ 0.03125. I also required zero maximum difference between eager and graph, and bitwise agreement between consecutive graph runs.

| Tokens | C550 output vs CPU FP32 | Cosine | Relative L2 | Max abs | Result |
| --- | --- | ---: | ---: | ---: | --- |
| 10 | Eager | 0.999955065 | 0.010236966 | 0.014903486 | Pass |
| 10 | Graph | 0.999955065 | 0.010236966 | 0.014903486 | Pass |
| 10 | Repeat replay | 0.999955065 | 0.010236966 | 0.014903486 | Pass |
| 21 | Eager | 0.999845763 | 0.017642370 | 0.029182032 | Pass |
| 21 | Graph | 0.999845763 | 0.017642370 | 0.029182032 | Pass |
| 21 | Repeat replay | 0.999845763 | 0.017642370 | 0.029182032 | Pass |

Eager and graph had zero maximum difference in both cases. Both repeat runs were bitwise stable. The CPU reference file was byte-identical across the baseline and final runs. The baseline used measurement mode, so its `passed` value is null. The final report has `mode=check` and `passed=true`.

## SHA-256 identifiers

These identify the files used for the runs. The first extension belongs to the 500-episode run. The second belongs to the single-episode recheck. The Rust test executable produced the final numerical report.

```text
21b8711787c4a75861b02cff6aa81675a3a943d32b435a68262ac4461e476ba4  model.safetensors
4d59e79adda2b1467e00f4c76390d95bfe05e9f1eff5f4da08aa493d6fe08651  config.json
b3a44bb2810436fb62917decaea58bd4d9110255df527dea21e8fd40c960bd84  norm_stats.json
8986bb4f423f07f8c7f70d0dbe3526fb2316056c17bae71b1ea975e77a168fc6  paligemma_tokenizer.model
7bfd5b2e353cc9304781951b6e2a3851c1024e244e616881f50fe65305913306  eval_libero.py
cba6f123d420df12a1944f2c8621de561ece702efcd3b005caf2f1c4197d9df5  libero_observation.py
b4303f64a10329fba397742c6eafe08dc06fdd5357c704b3db4938eb73f772c6  apxinf_py.so (500 episodes)
9a9ce2cfdb7ddf71d8bf93aaeb55c8d0022d546c310f54ac919872696f51b69b  apxinf_py.so (recheck)
2eefb4979d21c05dcfcd45287ab23cd6ad70f479728f72ee7f81ff423870b65c  pi05_reference_gate (recheck)
8555c09ec6c2e4666ea331bb366ec5629116da571c5d1a2611ce1d003ef6d277  frozen manifest
955a03367190dcb068e59ad93369ae1d5ec276f3997b04c9682797193253cdf6  C550 manifest with limits
62234ed2553c2cd02a41db41e5c06a7e177a0a19b1bf391c8ba43c92e6824097  CPU FP32 actions file
```
