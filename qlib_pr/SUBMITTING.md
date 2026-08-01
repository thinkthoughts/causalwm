# Submitting the CausalWM357 handler to `microsoft/qlib`

Everything in this folder is written to land in the upstream tree unmodified.
Nothing here is imported by the rest of this repository — the runnable copy of
the same handler is `causalwm/qlib_handler.py`, and the two are mirrors (see
"If maintainers say no" below).

## 1. Where each file goes

| From `qlib_pr/` | To, in a `microsoft/qlib` checkout |
|---|---|
| `causalwm_handler.py` | `qlib/contrib/data/causalwm_handler.py` |
| `test_causalwm_handler.py` | `tests/data_mid_layer_tests/test_causalwm_handler.py` |
| `workflow_config_lightgbm_CausalWM357.yaml` | `examples/benchmarks/LightGBM/workflow_config_lightgbm_CausalWM357.yaml` |
| `PR_DESCRIPTION.md` | the PR body (paste it; do not commit the file) |

No other upstream file has to change. In particular `qlib/contrib/data/handler.py`
is untouched: `check_transform_proc` is imported from it, not moved. If you want
the handler re-exported from `qlib.contrib.data`, that is a one-line addition to
`qlib/contrib/data/__init__.py`, but Alpha158/Alpha360 are not re-exported there
either, so we leave it alone.

## 2. Fork, branch, copy

```bash
# one-time: fork microsoft/qlib to your account
gh repo fork microsoft/qlib --clone --remote
cd qlib
git checkout -b feature/causalwm357-handler main

KIT=/path/to/this/repo/qlib_pr
cp "$KIT/causalwm_handler.py"                        qlib/contrib/data/causalwm_handler.py
cp "$KIT/test_causalwm_handler.py"                   tests/data_mid_layer_tests/test_causalwm_handler.py
cp "$KIT/workflow_config_lightgbm_CausalWM357.yaml"  examples/benchmarks/LightGBM/
```

## 3. Check it locally before opening the PR

```bash
pip install -e .                       # qlib itself
pip install black pylint               # qlib's lint tooling

# (a) imports cleanly with NEITHER causalwm NOR torch installed,
#     and fails with an actionable message
python -c "
from qlib.contrib.data.causalwm_handler import CausalWM357
try:
    CausalWM357.get_feature_config()
except ImportError as e:
    print(e)
"

# (b) the optional-dependency tests run and pass without causalwm;
#     the data-store tests skip
python -m pytest tests/data_mid_layer_tests/test_causalwm_handler.py -v

# (c) with the dependency and a data store, everything runs
pip install causalwm
python -m pytest tests/data_mid_layer_tests/test_causalwm_handler.py -v

# (d) lint exactly the way CI does — use the repo's own targets, do not
#     hand-roll the flags (they live in the Makefile / pyproject)
make black
make lint
```

Note (a)–(b) is what CI will see: qlib's CI does not install torch or causalwm,
so only the optional-dependency tests execute there. Run (c) yourself and paste
the result into the PR thread — maintainers cannot reproduce it in CI.

The benchmark yaml is not exercised by CI either. If you want a number in the
PR thread, run it once and post the `SigAnaRecord` output:

```bash
qrun examples/benchmarks/LightGBM/workflow_config_lightgbm_CausalWM357.yaml
```

## 4. Commit and open the PR

```bash
git add qlib/contrib/data/causalwm_handler.py \
        tests/data_mid_layer_tests/test_causalwm_handler.py \
        examples/benchmarks/LightGBM/workflow_config_lightgbm_CausalWM357.yaml
git commit -m "Add CausalWM357 data handler: 357 weight-free closed-form features

CausalWM357 is an Alpha158/Alpha360 sibling built on 111 discovered
closed-form feature programs with zero learned parameters.  Features are
weekly (W-FRI) with a causal one-week availability lag; the feature math
lives in the optional MIT-licensed 'causalwm' package and is imported
lazily, so qlib gains no hard dependency."

git push -u origin feature/causalwm357-handler

gh pr create --repo microsoft/qlib \
  --base main --head "$(gh api user -q .login):feature/causalwm357-handler" \
  --title "Add CausalWM357 data handler: 357 weight-free, closed-form, discovered features" \
  --body-file /path/to/this/repo/qlib_pr/PR_DESCRIPTION.md
```

Check the base branch name first (`gh repo view microsoft/qlib --json defaultBranchRef`);
qlib has used `main` since 0.9.

## 5. If maintainers say no (or prefer a package)

This is a likely and perfectly good outcome: an optional heavyweight dependency
for one handler is a real maintenance cost, and qlib may prefer third-party
feature sets to live outside the tree. Nothing is lost — the identical class is
already shipped in this repository's own package and is used through
`module_path`, which is exactly the extension point qlib provides:

```yaml
handler:
    class: CausalWM357
    module_path: causalwm.qlib_handler     # instead of qlib.contrib.data.causalwm_handler
    kwargs: *data_handler_config
```

```bash
pip install causalwm
qrun workflow_config_lightgbm_CausalWM357.yaml     # the copy at this repo's root
```

The two implementations are kept in sync deliberately: `causalwm/qlib_handler.py`
holds the feature computation *and* a standalone copy of the handler;
`qlib_pr/causalwm_handler.py` is a thin adapter that imports that computation.
If the upstream file changes during review, mirror the change into
`causalwm/qlib_handler.py` (and vice versa) — the only intentional differences
are how qlib is imported and where the computation comes from.

## Reproducing on macOS: two environment quirks (unrelated to this handler)

Both fire before Qlib touches the dataset and affect any `qrun`, Alpha158 included:

1. **mlflow file-store deprecation** — recent mlflow refuses Qlib's default `./mlruns`
   backend. Run with `MLFLOW_ALLOW_FILE_STORE=true qrun ...`, or migrate to a sqlite backend.
2. **LightGBM cannot load `libomp.dylib`** — pip's macOS LightGBM wheel needs an OpenMP
   runtime. `conda install -c conda-forge libomp` (or `brew install libomp`) fixes it.

Neither occurs on the Linux CI images Qlib tests on.
