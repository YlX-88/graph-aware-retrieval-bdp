# Run an independent evaluation

The offline evaluator reads your input arrays. It does not substitute any
of the paper's reported means or counts. Work in a new local directory
outside version control. All file names below are examples.

## Start with synthetic inputs

From the project root, run

```sh
python -B -m examples.offline runs/toy
python -B -m rankprivacy batch runs/toy/tasks.json
python -B -m rankprivacy utility runs/toy/retrieval.npz
python -B -m rankprivacy utility runs/toy/retrieval.npz --dataset hotpot --tau .02
```

The first command creates two queries, 110 candidate slots, synthetic
rankings and two deletion tasks. The batch has 32 draws per direction.
The saved deterministic rankings give Recall@10 of 0.5 and Recall@20 of
1.0. The last command uses the base scores to draw 100 ordered lists per
query. Here `hotpot` selects a random stream. These are synthetic inputs.

## Evaluate retrieval utility

Use one NPZ for each set of rankings. Include ordered Unicode vectors
`query_ids` and `passage_ids`, plus a boolean matrix `gold` with one row per
query and one column per passage. Each true value marks a relevant passage.
See [the metric protocol](utility.md) for mapping evidence to passages.

- For saved rankings, include `rankings` with shape (queries, repetitions,
  100). Each ranking contains 100 distinct zero-based passage indices in
  the original order. Use one repetition for deterministic retrieval.
- For new randomized rankings, include a finite `scores` matrix on the same
  axes as `gold`. Supply both `--dataset` and `--tau` with one of the nine
  supported pairs. This selects the corresponding utility seeds. Do not
  substitute scores from a neighbor for the original matrix.

The evaluator calculates all five means from the rankings and labels.
The caller must supply aligned labels and the correct deterministic order,
including tie handling. The historical raw rankings and labels are not
part of this distribution.

## Evaluate multiple deletion tasks

For each deletion, supply the independently scored original and surviving
corpora in the [score-pair format](formats.md). The synthetic generator in
[examples/offline.py](../examples/offline.py) writes this format.
One manifest describes a set of distinct deletions at one temperature.

```json
{
  "dataset": "hotpot",
  "tau": 0.02,
  "k": 5,
  "samples": 8,
  "tasks": [
    {"rank": 0, "path": "pair-0.npz"},
    {"rank": 1, "path": "pair-1.npz"}
  ]
}
```

Paths resolve relative to the manifest. Task numbers select the random
streams. The reader checks each neighbor's support and rejects changes
in the base matrix, order, data type or deletion identities. It evaluates
each task once and counts the four thresholds on the same draws.
Counts are summed by query before the directional means and bounds are
computed. The output includes query-risk statistics at ε = 1.

Use `batch tasks.json --paper` only for a complete reference schedule. This
option checks the workload ID digests, deletion schedule, supported
temperature, precision, k and repetitions. Even with those checks,
independently generated scores can differ from historical scores. Use
`bank` only with trusted historical loss files. A fresh run should never
be labeled as the corrected historical snapshot.

## Optional HippoRAG integration

For new experiments, [adapter.py](../rankprivacy/adapter.py) accepts a
factory that creates a separate retriever for each state. It calls
`index(docs=...)` and `retrieve(queries=..., num_to_retrieve=...)` on
the external [HippoRAG class](https://github.com/OSU-NLP-Group/HippoRAG/blob/main/src/hipporag/HippoRAG.py).
Each returned record must expose `question`, `docs` and `doc_scores`.
The adapter aligns scores by exact document text. It rejects a truncated
list, duplicate text, a changed query or a split/merged passage.

**Resource and data warning.** The following example is separate from
the offline commands. An external retriever can download models, incur
charges or send passages to a service. Configure an authorized backend
first. Use a fresh directory and the same model settings for all states.
Keep all generated files local. The required storage grows with the
number of tasks because this exporter keeps each index and each score
pair. Start with one deletion.

```python
from pathlib import Path
import json
import os

from hipporag.HippoRAG import HippoRAG
from rankprivacy.adapter import export_pairs
from rankprivacy.graph import prepare_workload, selection
from rankprivacy.workflow import batch

data = prepare_workload(
    "hotpot",
    json.loads(Path("local-data/queries.json").read_text(encoding="utf-8")),
    json.loads(Path("local-data/corpus.json").read_text(encoding="utf-8")),
)

def factory(directory):
    return HippoRAG(
        save_dir=str(directory),
        llm_model_name=os.environ["RAG_LLM_MODEL"],
        embedding_model_name=os.environ["RAG_EMBEDDING_MODEL"],
    )

slots = selection(data.dataset, len(data.passages))
job = export_pairs(data, {0: slots[0]}, factory, "runs/one-deletion",
                   tau=0.005, k=100, samples=100)
print(batch(job))
```

This example assumes an installed backend exposing that import path and
interface, with endpoint and authentication configured in its own
environment. The two model names are user-supplied. The factory must
honor its new state directory and avoid reusing a graph across deletions.
The interface is checked using a local test double. No live model or
full benchmark run was performed to validate this example.

Fresh extraction or Recognition can introduce variation other than
passage deletion. The paper used frozen per-passage evidence and reused
matching inputs where possible. For a controlled study, use the
[frozen-evidence provider hooks](graph.md), fix model inputs and indices,
record all provider versions, and save the actual scores. The convenience
adapter cannot reconstruct missing historical model responses.
