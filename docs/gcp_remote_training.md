# GCP Remote Training

This workflow keeps the current `selfplay` training stack intact and moves execution onto a
temporary GCP GPU VM.

Before the first launch, the GCP project must have non-zero GPU quota. If
`GPUS_ALL_REGIONS` is `0`, `selfplay gcp-train-auto` now fails fast with a quota error instead of
waiting for VM creation to fail.

The design goals are:

- no fixed platform fee
- bucket-backed persistence so Spot interruptions are survivable
- local dashboard over mirrored run data
- a local copy of the best checkpoint at the end
- minimal changes to the existing training pipeline

## What Changed

- Continuous worker sidecars now keep their model state on CPU but preserve the configured
  inference devices. That means remote training can use `cuda:0` for the learner and `cuda:1` for
  self-play and evaluation.
- New CLI commands wrap the GCP workflow:
  - `selfplay gcp-train-auto`
  - `selfplay gcp-sync`
  - `selfplay gcp-dashboard`
  - `selfplay gcp-fetch-best`

## Remote Model

Each remote launch does the following:

1. archive the current workspace, excluding transient directories like `runs/`, `checkpoints/`,
   `.git/`, and `output/`
2. upload that archive to GCS
3. create a GPU VM from a Deep Learning VM image
4. restore any existing mirrored `runs/` and `checkpoints/` from GCS onto the VM
5. install the repo into a venv
6. run `selfplay train-auto ...`
7. continuously sync `runs/` and `checkpoints/` back to GCS
8. shut the VM down when the command exits

The local dashboard reads from a mirrored copy under:

```text
.selfplay-gcp/<workspace-slug>/
```

## Typical Flow

Launch a remote auto-curriculum run:

```bash
selfplay gcp-train-auto connect4 \
  --max-tier XLarge \
  --training-device cuda:0 \
  --search-device cuda:1
```

Mirror the remote artifacts down locally:

```bash
selfplay gcp-sync
```

Open the local dashboard against that mirror:

```bash
selfplay gcp-dashboard
```

Copy the best mirrored checkpoint into the local workspace:

```bash
selfplay gcp-fetch-best
```

By default the copied checkpoint lands at:

```text
checkpoints/remote-best/<run-id>/best.pt
```

## Budget Notes

With a hard monthly budget, do not leave GPU instances running between jobs.

This workflow is intentionally job-shaped:

- launch a VM for one training session
- sync progress continuously
- stop the VM when that session ends

That keeps spend tied to actual training time rather than idle capacity.
