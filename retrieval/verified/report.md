# SciFact retrieval complementarity audit

**Diagnostic only.** 169 custom dev queries; NO NEW TRAINING. Original rankings contain only top 10 per retriever.
RRF uses fixed k=60 on the union of available top-10 lists; full-corpus RRF may differ. No tuning or dev-score model selection.
Oracle rows select the best retrieval run using evaluation qrels. They are NOT a deployable result.

| Run | nDCG@10 |
|---|---:|
| BM25 | 0.670893 |
| MPNet | 0.669979 |
| MiniLM | 0.653354 |
| RRF_BM25_MPNet | 0.708572 |
| RRF_BM25_MiniLM | 0.714996 |
| RRF_3WAY | 0.723230 |
| ORACLE_2WAY | 0.725841 |
| ORACLE_3WAY | 0.798310 |

Paired query bootstrap 95% CI, RRF_3WAY - BM25: [+0.013572, +0.090793]. Query bootstrap only, not seed variance.
RRF better/worse/tied vs BM25 on 46/23/100 queries.
Queries no retriever can find any gold in top 10: 14.

Caveat: This was tested on already-observed dev data; external validation is required.
Do not claim RRF improvement will transfer, or that any distillation has succeeded.
