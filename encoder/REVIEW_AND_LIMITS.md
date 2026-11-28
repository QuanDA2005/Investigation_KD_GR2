# Review, corrections and remaining validation

29/11/2026. Independent static review covered experiment/core/launcher/summary/fetch/tests. Findings fixed before the GPU handover:

- Content contracts now bind text/labels, model/tokenizer files and cached logits; full and pruned caches share the initializer. Earlier CPU caches were explicitly sealed after generation; see LEGACY_CACHE_SEAL.json. This is not retroactive proof of their earlier state.
- Source revisions are pinned before model downloads; dataset-file original provenance is preserved and hashes checked instead of attributing old bytes to a new repo revision.
- Staged GPU launches validate warmup settings and sanity gate; request/code/matrix settings remain fixed per study.
- Resume loads checkpoint on CPU, releases temporary weights, preserves original probe/gradient evidence, and archives replayed log tails. Successful checkpoint-lineage time/tokens are cumulative; failed-attempt cost must still be reported separately.
- Completion files use atomic rename; interrupted artifacts are preserved and can be recreated; complete runs are immutable.
- Summary matching includes pruning rule, initializer/settings and reference cache, including full-model continuation controls.

Fresh CPU tests include a tiny-architecture **software integration test**: checkpoint restart produces byte-identical weights to uninterrupted training. That tiny model is not included in research results. Research evidence is separately the6RoBERTa96.3M recovery runs and real355M teacher forward/cache.

GPU AMP/VRAM/runtime and the full fit-only study remain unrun on this Intel Iris machine. CPU pilot trained public SNLI/MNLI checkpoints and is not clean heldout evidence. Some metadata/resume hardening was added after those short runs; selection/loss/pruning/sampling interventions are recorded in their manifests, but no bitwise claim is made that every pilot invocation ran the final hardened source byte-for-byte. Final source hashes identify the delivered version, not an invented historical build ID.

Public PASER/RMC/DMU components are adapted controls, not complete reproductions. Exact paper claims, all-nearest-work novelty and robustness across tasks/initializers remain unverified. Keep the sign-hypothesis negative evidence and the repair-versus-retention observation; do not turn a pilot accuracy difference into a new-method claim.
