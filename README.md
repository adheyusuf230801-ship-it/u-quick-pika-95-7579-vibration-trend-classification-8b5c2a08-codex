# Vibration trend classifier

`main.py` uses Python 3.13 and only the standard library. It separates clear low
inactive populations, suppresses isolated glitches, and takes median time cells
to limit the influence of dense sampling. Weighted fits compare steps, finite
ramps, continuing rises, and elevations followed by recovery in log amplitude.
Active counts and time spans enforce data sufficiency; short elevated tails
are checked before fitting, retaining precedence for earlier confirmed changes.
Sorting dominates input processing; model fitting uses a bounded time grid.

Run the entry with `python3.13 -B main.py`. `MAKEFUN_INPUT_DIR` and
`MAKEFUN_OUTPUT_DIR` select the input and output directories (defaults `/input`
and `/output`). Each `.in` receives a matching `.out` containing one JSON line.
The entry uses no randomness, clock, network, or external model. The final
focused pass also keeps a beginning low-amplitude temporal level in the active
series and only treats smaller, well-separated populations as inactive floors.

For local grading from this repository:

```bash
KIT=/home/hatch/workspace/makefun/kit-u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08-kit
node --require /home/hatch/workspace/makefun/tools-vibration-node-stdin-compat.cjs "$KIT/cli/makefun.mjs" grade-local --kit "$KIT" --bot "$PWD" --driver process --worktree
```

`--worktree` grades the current files without requiring a repository commit.
The unmodified CLI initially failed with `git init: spawnSync git EPERM` on this
host. The optional local helper replaces synchronous stdin pipes with ignored
stdin or regular input files, preserving child status and output. It is only
for the grading CLI; `main.py` does not load it. On hosts without that issue,
omit `--require /home/hatch/workspace/makefun/tools-vibration-node-stdin-compat.cjs`. The kit was not modified.

Final development results on 2026-12-03 (process-driver grade-local): **8/8
cases, 100/100 points**. Two independent Python 3.13 runs produced
byte-identical outputs, and the CLI regrade reproduced byte for byte.

| Case | Output label | Output onset (days) | Result | Two runs identical |
| --- | --- | ---: | --- | --- |
| dev-1 | sustained_rise | 40.02 | PASS | yes |
| dev-2 | no_change | null | PASS | yes |
| dev-3 | insufficient_data | null | PASS | yes |
| dev-4 | step_stable | 74.308993 | PASS | yes |
| dev-5 | no_change | null | PASS | yes |
| dev-6 | step_stable | 50.07 | PASS | yes |
| dev-7 | spike_recovery | 38.715 | PASS | yes |
| dev-8 | no_change | null | PASS | yes |

The persistent synthetic suite improved from **92/113** to **113/113**. The
final per-family failures were: none. Hidden cases were not run. Separate
constructed checks for insufficient-data rules A, B, and C passed. No commit
or submission was created.
