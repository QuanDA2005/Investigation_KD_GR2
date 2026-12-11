# GR2 survey and recovery framework implementation plan

Goal. Extend the existing evidence with a scoped primary-source survey, three explicit research hypotheses, and runnable encoder experiments with matched controls. All changes stay in this release folder except a dated pointer added to GR2_STATUS.md. Existing results remain archived.

Architecture. Vendor the three small baseline modules used for model loading, tokenization, evaluation and artifact hashes. Add a runner for physical candidate masks, matched full-model continuation, classifier-only diagnostics and CE/KD/retention recovery. Add a prediction analyzer with ID and premise-group checks. Download public sources when available and record versions, hashes, reading scope and failures.

Implementation steps

- [x] Inventory current evidence, inherited survey and source coverage.
- [x] Read selected methods/results/limitations of nearest pruning, selection, robust distillation and quantization sources. Follow their cited related work and verify primary destinations.
- [x] Pin candidate masks, budgets, data protocol, three hypotheses and negative-result criteria.
- [x] Add regression tests for prediction accounting, leakage checks, objective gradients and physical masks. Confirm missing implementation fails.
- [x] Implement the shared runner and analyzer using existing loading/evaluation utilities. Add immutable contracts and resumable checkpointing.
- [x] Execute CPU integration with tiny randomly initialized RoBERTa, run existing relevant tests, and analyze actual CSV evidence. Label synthetic tests and GPU work separately.
- [x] Deliver survey, equations, study matrix, PowerShell launcher, source ledger and verified package inventory. Verify ZIP contents and update status pointer.

Review focus. Predictions may reorder IDs or disagree on labels. Groups can be too small. Teacher errors must be excluded from retention targets. Search validation is not final evaluation. Resume must preserve selection, data, initializer, seeds and sampling. Full model continuation must use the same CE schedule. Selection cost counts all candidate training, including rejected candidates.

The user requested end-to-end survey, code and explanation on 11/12/2026. Implementation proceeds in this session using those authorized defaults. Research hypotheses and thresholds are proposed here, not preexisting verified results.
