# First-phase empirical protocol

- Primary: BEIR SciFact nDCG@10 and Recall@10; same corpus and query IDs for all compared methods.
- Teacher candidate: `sentence-transformers/all-mpnet-base-v2`.
- Student candidate: `sentence-transformers/all-MiniLM-L6-v2`.
- Split: SciFact qrels `train` partition by SHA256(query ID), fit != dev; no test tuning.
- Keep exactly the same student, data, seed, steps, batch size and in-batch negatives where possible. For output KD, add matching SFT projection control because output dimension changes.
- Prototype: 20-step smoke test. Science: complete dev, at least 3 seeds where feasible, strongest relevant method, second domain/model pair when budget permits, fair computation and teacher costs.
- Preliminary diagnostic: representation CKA, relation MSE, pairwise Spearman, per-query wins/losses and possible confounders. These aren't proofs of causal failure.
- Teacher outputs on a training query are allowed as training supervision; held-out/dev/test qrels not used to train. Sharing a retrieval corpus across splits is normal, but any repeated query text/data duplication must be audited.
- Do not claim model usable on mobile/IoT from CPU laptop proxy latency or number of parameters alone.
- If KD performs poorly, first examine teacher quality, optimizer, teacher signal, data, projection and evaluation validity, then inspect prior-art solutions. Do not switch automatically to another method field.
