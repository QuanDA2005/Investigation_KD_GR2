# Cheap diagnostic results, 2026-11-28

Authoritative diagnostic output: `diagnostics_v2/`. The earlier v1 directory is retained without overwriting; v2 adds matched-depth coverage attribution and source-code hashes. There is no encoder inference, new training, dependency installation, or official test evaluation in this suite. Only the original training qrels supply labels: 640 fit queries and 165 clean custom-dev queries, 5,183 documents. A process audit hook rejects opening official test qrels. This suite's historical SFT20 encoder has only one archived checkpoint seed; its historical data exposure is not established by this diagnostic.

## H1: does wider lower precision reduce gold eviction at comparable document payload?

Supported on these cached representations. Metrics below are clean165 custom-dev, all at 10. Gold-loss counts are queries losing at least one relevant document retrieved by full384 fp32. Bytes include the actual quantization scales; totals add the stored fp32 projection matrix and mean.

| Arm | nDCG | Recall | Gold-loss queries | Index bytes/doc | Total index + transform bytes |
|---|---:|---:|---:|---:|---:|
| Full384 fp32 | .653918 | .784848 | 0 | 1,536 | 7,961,088 |
| Full384 fp16 | .653918 | .784848 | 0 | 768 | 3,980,544 |
| Full384 int8 row scale | .652127 | .784848 | 0 | 388 | 2,011,004 |
| PCA64 fp32 | .562956 | .742424 | 10 | 256 | 1,426,688 |
| PCA128 fp16 | .621012 | .766667 | 3 | 256 | 1,524,992 |
| PCA256 int8 row scale | .646540 | .778788 | 1 | 260 | 1,742,332 |
| PCA256 int8 global scale | .652393 | .784848 | 0 | 256 + 4 bytes/index | 1,721,604 |
| Archived supervised64, seed42 | .655290 | .796970 | 10 | 256 | 1,426,688 |
| Archived supervised64, seed73 | .660360 | .796970 | 10 | 256 | 1,426,688 |

PCA128 fp16 minus PCA64 fp32: +.058056 nDCG, paired query bootstrap95 [.034309, .082859]. PCA256 global int8 minus PCA64: +.089436 [.057444, .121473]. PCA256 row scale is explicitly a 260-byte/document control; global scale costs four additional shared index bytes. This compares index payload, not exactly equal total system storage: wider projections need larger transforms. Stored payload counts exclude document IDs, archive headers, metadata, encoder, and runtime reconstruction copies.

The archived supervised64 two-seed nDCG mean is .657825 (SD .003585), versus PCA256 global .652393: +.005432, paired query95 [-.035032, .044653]. An exploratory bootstrap over both queries and the two seeds gives [-.035662, .045438]. Thus the large supervised gain over PCA64 (+.094869) does not establish a gain over this stronger precision control. Archived random64 seeds42/73 score .548210/.508609 (mean .528410, SD .028002); no extra deterministic seeds were manufactured for PCA/quantization.

Fit nDCG is .672023 full384, .597263 PCA64, .648818 PCA128 fp16, .670694 PCA256 global. Gold-loss query counts are 42, 14, and 4 for those three PCA arms respectively. Fit agreement supports the representation diagnostic, while fit supervision gives the archived supervised controls much higher fit scores (.839592/.836508) than dev.

Precision handling is explicit and symmetric: normalize projected fp32 vectors, pack fp16 or symmetric int8, reconstruct fp32, normalize, and compute cosine. Row int8 uses a per-row fp32 scale for both query and document vectors. Global int8 uses the document-fitted global scale for queries too, with clipping. PCA fits the unlabeled corpus documents only. Saved payloads contain packed documents, scales, projection matrix, and mean.

**Latency and RAM limitation:** the measured CPU path searches pre-reconstructed fp32 document matrices. It excludes the encoder and one-time document reconstruction, and includes query transform/packing/reconstruction, cosine scan, and stable sort. These numbers do not establish native int8/fp16 search speed or compressed resident RAM. For example, the PCA256 global payload is 1,326,852 bytes, but its reconstructed search matrix alone occupies 5,307,392 bytes. The JSON reports resident copies and timing components. Forty post-warmup repeats are descriptive measurements with variable desktop load.

## H2: does lexical rescue imply a same-pool RRF quality gain?

Falsified for this TFIDF+TruncatedSVD128 proxy and fixed RRF c=60. It is not a BM25 result. Both scorers compute scores over the entire corpus, then every arm uses the identical union of each source's top100 (or top10 control). Candidate creation never injects gold. Exact ties use lexical document ID order.

| Clean165 arm | nDCG | Recall |
|---|---:|---:|
| Dense, shared union100 | .653918 | .784848 |
| TFIDF128 proxy, shared union100 | .362674 | .553535 |
| RRF, full-depth source ranks, shared union100 | .567664 | .768687 |
| RRF, within-pool ranks, shared union100 | .573640 | .780808 |
| RRF, truncated source ranks, shared union100 | .565853 | .768687 |
| RRF, full-depth source ranks, shared union10 | .577488 | .780808 |
| RRF, within-pool ranks, shared union10 | .600568 | .798990 |

Union100 full-depth-rank RRF minus dense: -.086254 nDCG, paired query95 [-.132040, -.041804]. Within-pool RRF delta is -.080279 [-.123398, -.037492]. Every RRF variant reduces dev nDCG relative to dense; fit results have the same direction (dense .672023, union100 full-depth RRF .547638).

The union100 oracle coverage recall is .945455, but dense100 coverage is already .931313. Lexical100 adds relevant documents absent from dense100 for 3 dev queries and rescues 2 queries with no relevant dense100 document. Lexical100 rescues 17 queries lacking a dense top10 hit, which mixes candidate depth expansion with source complementarity. At depth10, lexical adds/rescues 8 dev queries and union10 coverage recall is .829293. Coverage/oracle values use judgments and are upper bounds, not a deployed ranker, learned teacher, or KD improvement. Source-order and candidate-order invariance were checked 4,830 times.

## Reproduction and verification

From the project directory, use a new output directory for every diagnostic run:

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'
$env:OMP_NUM_THREADS='4'
$env:OPENBLAS_NUM_THREADS='4'
python -B -m unittest discover -s GR2_NEXT_RESEARCH -p test_diagnostics.py -v
python -B GR2_NEXT_RESEARCH/diagnostic_suite.py --out GR2_NEXT_RESEARCH/diagnostics_NEW --benchmark 40 --threads 4
python -B GR2_NEXT_RESEARCH/summarize_diagnostics.py --run GR2_NEXT_RESEARCH/diagnostics_NEW
```

Nine correctness tests pass: document-ID ties, RRF source/pool order, quantization reconstruction and zero handling, byte accounting including scales and transforms, symmetric query/document processing, gold eviction semantics, clean split with a guarded file reader, official-test access guard, and refusal to overwrite an existing directory. Outputs contain manifests with input hashes and split IDs, arm payloads, fit/dev metrics, paired contrasts, timing components, and all per-query results. No official test qrels are opened or hashed.

This diagnostic suite trains no KD models. A subsequent teacher x candidate-pool x loss training factorial must keep the same student initializations, fit-only candidates/hyperparameter decisions, full-depth source ranks, common candidate budgets, supervision, optimizer steps, and seeds. Compare dense/proxy or genuine BM25 teachers on fixed dense pools versus fixed unions, and SFT/score-KL/centered controls. Keep evaluation and candidate-oracle metrics separate, use a predeclared effect threshold and paired comparisons, and evaluate an official test only after a locked development design. Any training factorial reported elsewhere in this project is a separate output, not a result of this suite.
