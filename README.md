# Privacy-Preserving Graph-Aware Retrieval with Strong Bayesian Differential Privacy

Yulong Xie, Hao Zhong and Jingyu Ge · Chengdu University of Technology  
ECIR 2027 · Paper 193

Deleting one passage can change the retrieval scores of other passages
connected to it in a graph. A ranking can therefore reveal the effect of
the deletion even when it omits that passage. This repository evaluates
both effects under randomized Plackett–Luce (PL) retrieval.

You can explore a small graph, compute privacy loss from a pair of score
matrices, and check the paper's results from aggregate data. The full
HippoRAG 2 pipeline, original score matrices, query texts and model
responses are external to this repository.

## Quick start

Run these commands from the repository root in a clean Python environment.
The reference experiments used CPython 3.10.21 and NumPy 1.26.4. NumPy
is the only additional runtime dependency. See [environment and upstream
versions](docs/dependencies.md) for offline installation.

```sh
python -m pip install -r requirements.txt
python -B -m examples.graph_deletion
python -B -m rankprivacy demo
python -B -m rankprivacy reproduce figures
python -B -m unittest discover -s tests -v
python -B -m doctest docs/graph.md
```

After installation these examples and checks run offline on a CPU.
Choose a new output directory each time you run `reproduce`.

### Inspect a deletion

In [the synthetic graph](examples/graph_deletion.py), two passages are
neighbors if they share a fact. A passage receives half its own binary
match score plus its neighbors' match scores. For the first query, removing
B changes C's score from 2 to 1. The example rebuilds the graph, preserves
the identities of the remaining passages, exports two aligned matrices
to a temporary file and computes both directions of privacy loss.

The shorter `demo` starts from two synthetic score vectors. It illustrates
the ranking and accounting steps alone. Neither example uses benchmark
data or estimates performance on a real dataset.

## Work with your own data

The [independent evaluation guide](docs/independent.md) includes a runnable
CPU example, the multi-deletion manifest format and an optional external
HippoRAG interface. All three commands below work without a model.

```sh
python -B -m examples.offline runs/toy
python -B -m rankprivacy batch runs/toy/tasks.json
python -B -m rankprivacy utility runs/toy/retrieval.npz
```

Use `batch` with your own score pairs to recompute privacy statistics across
deletions. Use `utility` with your own rankings and relevance labels, or with
original scores for a fresh randomized run. The next section explains what
can be checked with just the published aggregate files.

## Check the paper

The `reproduce` command checks the input file hashes and writes nine files.
The table lists the source of each output and what you can verify.

| Paper location | Output under `figures/` | What the command computes |
|---|---|---|
| Table 1 | `paper_table1.csv` | Formats the supplied dataset means at four decimal places. |
| Table 2 | `paper_table2.csv` | Computes directional rates, direct and residual rates, and two-direction upper bounds from counts. Joins the supplied Recall@100 values. |
| Section 5.2 | `table1.csv`, `utility_comparison.csv` | Retains the unrounded means and calculates differences from deterministic Dense and retention relative to HippoRAG 2. |
| Section 5.3 | `privacy.csv` | Gives the unrounded estimates for all nine temperatures and datasets at ε = 1. |
| Figure 2 | `figure2.csv`, `figure2.svg` | Rebuilds 12 stacks at the three selected temperatures. Heights are probabilities. Labels give residual shares. The layout differs from the paper. |
| Section 5.4 | `query_risk.csv`, `degree.csv` | Computes quantiles from anonymous histograms and Holm adjustments from the six supplied permutation p-values. |

For display only, the table writer removes floating-point summation noise
at 12 decimal places before rounding decimal ties up. All comparisons use
the original unrounded values. See the [retrieval metrics](docs/utility.md)
for the ranking and averaging protocol.

At the selected temperatures, recall exceeds deterministic Dense at all
12 dataset–cutoff combinations. On HotpotQA, nDCG@10 is lower than Dense.
The comparison establishes neither a privacy ordering between retrievers
nor an advantage for every ranking metric.

The nine points in Table 2 include three selected temperatures and six
additional evaluations. Section 5.1 describes selection on an earlier
common grid using Recall@100 against deterministic Dense. The archive
does not include that full search or independently repeat selection.

Two additional input files document measurements in the paper.
[Semantic results](results/semantic.csv) give mean maximum cosine similarity
after deletion for 86 gold-evidence pairs and 100 rankings per pair.
[Timing results](results/overhead.csv) give the medians for deterministic
and randomized ranking on precomputed scores. Subtract the two medians
within each dataset and divide by 1,000 to obtain additional milliseconds.
The package does not recompute similarity embeddings, ranking times,
individual query cases, ranking labels or permutation tests.

## Evaluate a score pair

For a public query, let P denote the distribution of ordered rankings on
the original corpus and Q the distribution after one deletion. The code
normalizes each score vector separately and samples ordered top-k lists
using the Gumbel trick. On a list drawn under P, it computes log P minus
log Q. On a list drawn under Q, it reverses the ratio.

A direct hit gives infinite forward loss because Q cannot select the
deleted passage. The residual counts forward samples that omit the passage
and still reach the threshold. Both rates use all forward draws as the
denominator. The event includes equality at ε.

For a real experiment, start with [the graph and data guide](docs/graph.md).
Supply frozen extraction evidence, a graph builder, candidate scoring,
Recognition and a base scorer. Recompute the neighbor scores after deletion.
A sliced base matrix cannot capture how deletion changes the graph.

The following commands require external files. The first checks the ID axes
and writes a local index. The second evaluates one deletion with independently
supplied matrices, using the [score-pair format](docs/formats.md).

```sh
python -B -m rankprivacy prepare hotpot queries.json corpus.json index.json
python -B -m rankprivacy scores hotpot .005 pair.npz 0 new-loss.npz
```

The optional `bank` command in the [format guide](docs/formats.md) requires
a previously trusted manifest and the corresponding loss arrays. The paper's
raw banks are not distributed. The example and aggregate checks do not
require those files. Full end-to-end reproduction with the original live
retrieval backend remains unverified.

## Interpreting the estimates

At each fixed dataset and temperature, the reported bound targets the larger
of the two workload-average tail probabilities. Each direction uses a
one-sided Bernstein bound at α = 0.025. This gives at least 95% simultaneous coverage
of the two directions at that point under the stated independence assumptions.
Coverage does not extend jointly across the temperature sweep or to each
individual query. For example, the 2Wiki upper bound at τ = 0.030 exceeds
0.015, while its selected temperature is 0.020.

The privacy unit is one source passage. Similar content may survive
elsewhere. The code estimates retrieval risk on a fixed workload and
does not evaluate the disclosure of facts or generated answers.

## Numerical correction

During camera-ready validation we found cancellation in a subtraction-based
PL denominator update used for HotpotQA deletion task 0. The corrected
snapshot replaces this task across all 1,000 queries at τ = 0.005, using
the original scores and seeds. Tasks 1–99 retain the existing stable results.
At ε = 1 and k = 100 the bidirectional upper bound changed from 0.01467 to
0.01308. The correction changed likelihoods and threshold counts. Direct
hits and retrieval effectiveness were unchanged.

The implementation recomputes tree nodes after each removal using positive
weights or log-domain sums. The tests compare small cases against a decimal
reference. The real-data audit replayed task 0 and checked retained samples
for the other tasks. The [data contracts](docs/formats.md) describe the
separate checks for the corrected task and the aggregate snapshot.

## Citation and dependencies

Yulong Xie, Hao Zhong and Jingyu Ge. *Privacy-Preserving Graph-Aware
Retrieval with Strong Bayesian Differential Privacy*. ECIR 2027, Paper 193.

## License and data

The original source code, examples and tests are released under the
[BSD 3-Clause License](LICENSE). See [dependencies and attribution](docs/dependencies.md).
[CITATION.cff](CITATION.cff) contains the citation metadata.

The [results directory](results/) contains public aggregate measurements,
anonymous frequency tables and input fingerprints for checking the paper.
The software license does not apply to benchmark corpora, model weights,
third-party software or the paper. The repository does not distribute raw
queries, source passages, individual rankings, graph stores or score banks.
Obtain benchmark data and external models under their own terms.
