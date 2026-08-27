# Reproducing PeTTA and ReservoirTTA under the PTTA protocol

Both baselines were run from their official repositories on our exact streams
(gamma=0.1 Dirichlet, batch 128, our corruption sequences, seed 42).

## PeTTA  (github.com/hthieu166/petta @ 5b4de7f)
- `petta_modifications.patch` : one legacy data-dir fix (`cfg.DATA_DIR` ->
  `cfg.TTA_DATA_DIR` in src/data/cifar_c.py).
- `*.yaml` : our stream/dataset configs. NOTE their released CIFAR-100 config
  uses SAMPLER.GAMMA=0.01; we pin 0.1 (the standard protocol) in ours.
- `run_petta.sh`, `run_petta_c100.sh` : the exact invocations.

## ReservoirTTA  (github.com/LTS5/ReservoirTTA @ f876640)
- `reservoirtta_ptta.patch` : adds the RoTTA Dirichlet label ordering to their
  loader (their released code has no correlated-sampling path; DELTA_DIRICHLET
  is defined but unused). Applied AFTER their internal shuffle -- applying it
  before is silently undone. Enable with env RTTA_GAMMA=0.1.
- `*.yaml` : our stream configs (RECUR: 1; their default re-loops 20x).
- `run_reservoir.sh` : the exact invocations.
