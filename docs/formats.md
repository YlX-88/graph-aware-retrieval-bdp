# Offline protocol and file contracts

## Score-to-loss workflow

Use `python -m rankprivacy --help` from the repository root. Dataset
tokens and temperatures are fixed in `rankprivacy.bank.GRID`. Paper runs
use k=100 and M=100. One score-pair NPZ contains:

| Field | Meaning |
|---|---|
| query_ids, neighbor_queries | Separate but equal ordered 1-D arrays of 1,000 Unicode identifiers |
| passage_ids, neighbor_ids | Base and independently scored survivor ID arrays in corpus order |
| deleted | Scalar Unicode ID; must have the slot prescribed by the task |
| scores, neighbor_scores | Raw finite matrices, query by local passage, N and N−1 columns |

No object arrays or pickle. Preserve float32 banks for MuSiQue and
float64 for the other two. Convert arithmetic to float64 **before**
normalization. A constant row is invalid. Axis checks do not prove that
the supplied score values came from the right graph, model or query.
Store and verify the raw score hashes separately. One task fits on a CPU
with a few GB of free RAM; time depends on hardware. Full retrieval and
100 neighbor states per corpus require external resources beyond this
offline package.

The `scores` command writes `forward_loss`, `reverse_loss` (float64)
and `direct_hits` (boolean) as [query index, sample index] arrays.
Positive infinities must coincide with direct hits. All reverse losses
are finite. Independent studies may call `evaluate_bank` on their own
aligned inputs, sum `count_events(f,r,d,epsilon)` **over tasks** and call
`summarize(counts, M * number_of_tasks)`. Rows are queries. Use only
one fixed working point per sum. These estimates are not the published
snapshot. To change workloads, use the library, not the pinned paper CLI.

### Random streams for privacy

Each seed is the first eight bytes of SHA-256 of the UTF-8 string below,
interpreted as an unsigned big-endian integer. Use NumPy default_rng
(PCG64 here). Query and sample indices start at zero. Direction is
`forward` or `reverse`; ranking ties use the pinned NumPy behavior.
These streams do not describe earlier, separate retrieval utility runs.

- MuSiQue: `musique-fresh-exact-v1|{tau:.17g}|{rank}|{query}|{direction}|{M}|{k}`.
  One M-by-support Gumbel block per cell. Select by ascending negative
  perturbed scores. Deletion task numbers start at 1.
- 2Wiki / Hotpot: `final-exact-v1|{dataset}|{tau:.12g}|{rank}|{query}|{direction}|{sample}`.
  A separate Gumbel vector per path. Select largest k and sort descending.
  Tasks start at 0.

## Trusted loss banks

One JSON manifest per dataset and temperature. The root contains
`config` (exactly `paper_config(dataset, tau)`), `queries`, `passages`
and `records`. File references are objects with `path` relative to the
manifest or an authorized local absolute path, and `sha256` of the
complete file. The two axis files are ordered JSON string lists.
Each record, in prescribed deletion order, contains integer `rank`,
integer `slot`, string `deleted_id`, `source` and `files`. Source is
`fresh` for main MuSiQue, `october` for main 2Wiki and main HotpotQA
tasks 1–99, `stage06-B` for main HotpotQA task 0, and `temperature` for
the six other points. Files are either one `archive` reference to the
NPZ above or three NPY references `forward`, `reverse`, `direct`.
Only read previously authenticated manifests. A user-provided hash is
a trust anchor, not a proof of origin. No directory scanning or fallback.

`axes.json` stores SHA-256 of compact UTF-8 JSON [query_ids, passage_ids]
with no ASCII escaping, not the IDs themselves. The corrected main task
zero fingerprint is SHA-256 over C-order little-endian float64 forward
then reverse bytes. The bank reader rejects repeated directional arrays
across tasks and detects changes in sample order by digest. The aggregate
path pins `results/manifest.json` separately in code.

## Statistical conventions

For each ordered path sum chosen logit minus the log of remaining mass,
then take the directional log ratio. The support of the reverse draw
physically excludes the protected slot. For ε in {0.5, 1, 2, 5}, count
loss ≥ ε. At fixed ε and temperature, N_trials = 1,000 × 100 × 100
per direction. The pooled maximum is sym_A; sym_B averages per-query
maxima. In counts.csv, query_max_sum is the sum of the larger directional
counts within each query. The histogram stores those counts at ε=1 for
the main points only. Coverage at .015 includes equality.

For h=x/n invert n(U−h)² / [2U(1−U)+2(U−h)/3] = log(1/α)
above h, capped at one. The offline code uses bisection instead of a
SciPy root solver, with the same equation. Use α=.025 per direction
and take the larger endpoint (Bonferroni for two directions only).
This assumes independent mechanism draws on a fixed workload; it does
not give simultaneous coverage over temperatures, queries or datasets.
The bound targets sym_A, not sym_B. Separate marginal 95% endpoints
would use .05. No floor, absolute loss or division by k is used.

## Optional verification of a pre-existing loss bank

With all files specified above and the SHA-256 from an independent source,
replace the final argument below with the trusted digest.

```sh
python -B -m rankprivacy bank hotpot .005 bank.json TRUSTED_MANIFEST_SHA256
```

The reference reader expects the pinned corrected pair for deletion task 0
at the HotpotQA main temperature. For a new experiment, aggregate the arrays
from your own score pairs instead. With one tuple per distinct deletion task,
the same aligned query rows and the same number of samples per task, use

```python
import numpy as np
from rankprivacy.privacy import count_events, summarize

def aggregate_tasks(task_arrays, epsilon):
    total = None
    per_query = 0
    for f, r, direct in task_arrays:
        current = count_events(f, r, direct, epsilon)
        if total is None:
            total = np.zeros_like(current)
            shape = f.shape
        if f.shape != shape or not f.size:
            raise ValueError("The tasks need the same nonempty shape")
        total += current
        per_query += f.shape[1]
    if total is None:
        raise ValueError("No deletion tasks provided")
    return summarize(total, per_query)
```

Validate task uniqueness, a common temperature, query ordering and the
deletion schedule before passing the arrays. Shapes alone cannot verify
those conditions.
