# ProgramBench MoonBit

Static leaderboard and trace viewer for ProgramBench runs targeting MoonBit.
The submission protocol uses **ProgramBench itself**, pinned to
`895f65916bc5ba34a915d36da321fde0301125ad` (the reference in `ProgramBench/`).
The registry destination is intentionally different:
**https://github.com/SalmonAI99/moonBench-submissions**.

## Setup

Python 3.10+ and git are required; Docker is required for Tier-1 verification.

```sh
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
```

`ProgramBench/` is a reference checkout, not a runtime dependency or a submission.
The pinned dependency supplies the task catalog, templates, scoring rules, artifact
handling and lifecycle commands. No invented evaluator version is written to manifests.

## What goes where

| Destination | Files |
| --- | --- |
| Your public GitHub submission repo | `submission.yaml`, `README.md`, `_stats/score.json`, optional `_scripts/` and other `_stats/*.json`, `<iid>/<iid>.traj.json`, light `<iid>/<iid>.eval.json`, artifact pointers |
| Public HuggingFace dataset | `<iid>/submission.tar.gz` and `<iid>/<iid>.eval.log.json` when `--upload-to` is used |
| MoonBit submissions registry | Only `submissions/<run-directory-name>/pointer.yaml`, `submission.yaml`, `_stats/*.json` |
| GitHub Pages (`dist/`) | Generated HTML, static assets and trace index; registry builds fetch traces from the pinned GitHub commit, not copied heavy artifacts |

Without `--upload-to`, heavy files stay local. For public submissions, upload them
before publishing to avoid oversized Git repositories. Upload replaces each heavy
file with `.url` and `.sha256` sidecars. A bare organization selects
`<org>/<run-directory-name>`; `org/dataset` selects that exact dataset. Upstream
uses resumable uploads, skips existing remote paths by default, and supports
`--overwrite` (use it if local contents at an existing path have changed).

## Submission workflow

Start with `<run>/<iid>/<iid>.eval.json` and a solution artifact (`submission.tar.gz`,
`submission.tar.gz.url`, or `submission.ref.yaml`). Trajectories are added by the
submitter; they are not required for packaging.

```sh
python scripts/submit.py package path/to/my-run --upload-to my-hf-org
# Edit path/to/my-run/submission.yaml and README.md; replace all TODO metadata.
python scripts/submit.py verify path/to/my-run
python scripts/submit.py publish path/to/my-run --owner my-github-org
python scripts/submit.py register path/to/my-run --dry-run
python scripts/submit.py register path/to/my-run
```

- `package` uses the upstream manifest template, preserves supported author fields,
  and generates **only** `_stats/score.json`. It does not infer model release dates,
  invent language compliance, extract `artifacts.json`, or generate usage metrics.
- Scores have format `{ "instance_id": { "branch/test_name": true } }`.
  Active-branch, expected-test and ignored-test filtering uses the upstream catalog.
  Unknown tasks are skipped by packaging. Headline scores use the **full benchmark**
  denominator, with unattempted tasks counting as zero.
- The lossless heavy-log schema is `{ "log": [...], "failures": { "branch/test":
  { "message": ..., "text": ... } } }`. Other eval fields remain in the light file.
  `python scripts/submit.py recombine path/to/my-run` reverses the split.
- Optional cost/calls/tokens stats are submitter-produced flat instance maps. Keep
  their reproducible scripts in `_scripts/`. `artifacts.json` is an optional viewer
  extension, **not** an upstream-required artifact.
- `publish --dry-run` previews publication. Without `gh`, use `--remote <url>`.
- `register` runs Tier-0 before opening a PR. It uses a public source repo and an
  exact commit SHA; publish all changes first. With `gh`, maintainers use a branch
  and other contributors use a fork. Without `gh`, a persistent local checkout and
  manual instructions are retained. `--registry` overrides the **remote registry
  URL**, not a local checkout. There is no `--pr` flag: registration opens the PR.
- `verify --tier1 --workers 4` resolves and hashes artifacts and **re-runs evaluation
  in Docker**, rather than treating pointer existence as proof of reproducibility.
  Neither Tier-0 nor upstream Tier-1 alone certifies a MoonBit-only implementation;
  that constraint needs separate review.

Use `python scripts/submit.py <command> --help` for the upstream options. Former
local-only flags (`package --id/--model/...`, `register --pr/--force/--registry-repo`)
are intentionally removed; edit metadata in the upstream manifest instead.

## Build and deploy

```sh
python scripts/validate_submissions.py submissions
python scripts/build_site.py --submissions-dir submissions --out dist
python -m http.server 8000 --directory dist
# Or fetch the authoritative registry:
python scripts/build_site.py --registry-repo https://github.com/SalmonAI99/moonBench-submissions.git --out dist
```

CI installs the pinned requirements, runs tests, checks out the registry, validates
its lightweight entries and builds Pages. Registry checkout failure stops deployment
instead of replacing the leaderboard with an empty fallback. Registry merges can
trigger `repository_dispatch: submissions-updated`; the six-hour schedule also syncs.
PR workflows build/test only, without deploying.

Validation checks file shapes and metadata locally, not remote availability or
whether a copied registry score matches its source commit. Verify the public
submission repo to check the latter. No uploads, pushes or deployment occur during
local tests.
