# GR2 — Gap Evidence (2026-11-15)

- `audit_ranking_complementarity.py`: runnable standalone standard-library Python; verified on existing GR2 rankings. Produces `per_query_comparison.csv`, `summary.json`, and `report.md`.
- `verified/report.md`: actual diagnostic numbers from SciFact 169 custom dev queries.
- `spectral_retrieval_probe.py`: CPU PCA probing, **smoke-tested on synthetic arrays only**. Requires `teacher_fit.npz` from previous GR2 GPU precomputation; has NOT been run with real SciFact teacher vectors here.
- `RESEARCH_CANDIDATES_VI.md`: candidates, related work, loss/pipeline, controls and executable PowerShell commands to start diagnosis.

This package is for **research triage**, not claims of new KD results. It does **not** modify original GR2 scripts or provide a novel GPU trainer.
