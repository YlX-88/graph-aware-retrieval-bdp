# Table 1: retrieval utility

The aggregate CSV has one row per dataset and method. Each metric is a
fraction, not a percentage. The dataset keys are `musique` (MuSiQue),
`2wiki` (2WikiMultiHopQA) and `hotpot` (HotpotQA). The methods are
deterministic Dense (`dense`), deterministic HippoRAG 2 (`hipporag`) and
randomized graph-aware retrieval (`randomized`).

## Evaluation protocol

Use the same 1,000 queries, candidate order and binary supporting-chunk
labels for all three methods within a dataset. For MuSiQue, use the
supporting paragraphs, matched by title and paragraph text. For 2Wiki and
HotpotQA, use the union of the corpus chunks matching supporting-fact
titles. Multiple annotations of one chunk count once.

Each input ranking contains 100 distinct candidate slots. Preserve the
given order, including any tie decisions. Use one ranking per deterministic
method per query. For the randomized method, use 100 ordered base-corpus
rankings per query at a fixed temperature: 0.010 for MuSiQue, 0.020 for
2Wiki and 0.005 for HotpotQA. All cutoffs use prefixes of the same ranking.
Do not substitute deletion or privacy samples.

- Recall@k is the number of distinct gold chunks among the first k positions
  divided by the total number of distinct gold chunks, for k = 10, 20, 50, 100.
- For nDCG@10, sum `1 / log2(r + 1)` over relevant ranks r from 1 through
  10. Divide by the sum of the same weights from rank 1 through the smaller
  of 10 and the total gold count. The ideal includes gold missed by the method.
- Empty gold gives zero for each metric and the query stays in the mean.
  None of the frozen queries had empty gold.
- Score each ranking separately. Average rankings within each query, then
  take the unweighted mean across queries. Never pool hits across queries.

## Metric API

`rankprivacy.utility` uses only the Python standard library. The scalar
helpers `recall_at_k(ranking, gold, k)` and `ndcg_at_k(ranking, gold, k=10)`
accept shorter orders and a positive integer cutoff. Slots are nonnegative
integers. For the full protocol, `query_metrics(paths, gold, n_candidates)`
also enforces the upper slot bound and the length of each ranking.
It accepts any positive number of rankings; the caller supplies the study
workload sizes above. `macro_average` takes one score dictionary per query
and returns the five metric columns. Empty workloads are invalid.

Synthetic example (one query, two rankings; not an experiment):

```python
from rankprivacy.utility import macro_average, query_metrics

scores = query_metrics([range(100), range(1, 101)], gold={0}, n_candidates=101)
assert macro_average([scores])["recall10"] == 0.5
```

## Reading the results

Compare the unrounded dataset means at each cutoff. Randomized Recall is
higher than Dense in 12 of 12 comparisons. Retention is randomized Recall
divided by HippoRAG 2 Recall at the same cutoff, not a mean of query-level
ratios. It ranges from about 91.2% (2Wiki at 10) to 99.96% (HotpotQA at
100). Randomized nDCG@10 exceeds Dense on MuSiQue and 2Wiki but falls
below it on HotpotQA. These are point estimates, not significance tests.

The public aggregates let readers check these comparisons, not reconstruct
the underlying rankings. The audit used stored utility orders for MuSiQue
randomized and previously replayed orders for 2Wiki and HotpotQA. The
latter match historical per-ranking Recall at all saved cutoffs, which
cannot establish the original ordering within a cutoff. For MuSiQue Dense
only query-level metrics were available for reaggregation, not the order
needed to independently rescore nDCG. No new rankings were sampled.

### Sampling from externally supplied base scores

Use `rankprivacy.experiment.utility_order(scores, dataset, tau, query_id, sample_index)`
with an aligned raw score row and indices 0 through 99. For each query, evaluate
all cutoffs on prefixes of the same ordered list. The first eight bytes of
SHA-256 of the UTF-8 string `seed|temperature_index|query_id|sample_index`
(big endian) seed NumPy's default generator. The historical temperature indices
are not positions in the reduced paper table:

| Dataset | Seed | Temperature → index |
|---|---:|---|
| musique | 20260913 | .005 → 0, .010 → 1, .020 → 2 |
| 2wiki | 20260918 | .010 → 21, .020 → 31, .030 → 32 |
| hotpot | 20260918 | .005 → 40, .010 → 41, .020 → 51 |

The offline table generator reads aggregate means, not this sampler.
