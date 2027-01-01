# Exact passage deletion and graph scores

`rankprivacy.graph` prepares ordered inputs, selects deletion tasks, checks
two independently scored banks and drives an external HippoRAG 2 provider.
It does not supply that provider. The offline code uses NumPy 1.26.4 and the
standard library. See the dependency notes for the distinct upstream versions.

## Frozen workload

Start with the [HippoRAG repository](https://github.com/OSU-NLP-Group/HippoRAG)
under `reproduce/dataset` or its [dataset page](https://huggingface.co/datasets/osunlp/HippoRAG_2).
Obtain the query and corpus JSON arrays separately under the applicable terms.
Versions can change. Run the `prepare` check below before using a download. Pass their decoded rows
to `prepare_workload(dataset, queries, corpus)`. Preserve *all* 1,000 queries
in file order, including the question text. There was no subsequent query
sampling or gold-evidence filter. [Gutiérrez et al.](https://arxiv.org/pdf/2502.14802)
describe the upstream random selection in their multi-hop QA setup. We use
their released splits as fixed inputs. This code does not reconstruct the
upstream draw or its seed.

For instance, given local JSON files for HotpotQA, run
`python -B -m rankprivacy prepare hotpot queries.json corpus.json index.json`.
The command compares a digest of the ordered query and passage IDs against
the published reference. It cannot check question text changed under the
same ID. Keep a separate record of input hashes and graph settings.
The generated index contains IDs for local use.

| Dataset key | Query key | Base to neighbor | Deletion tasks |
| --- | --- | ---: | --- |
| `musique` (MuSiQue) | `id` | 11656 to 11655 | 1 through 100 |
| `2wiki` (2WikiMultiHopQA) | `_id` | 6119 to 6118 | 0 through 99 |
| `hotpot` (HotpotQA) | `_id` | 9811 to 9810 | 0 through 99 |

The function returns ordered query and passage dictionaries. Each passage
is the unmodified title, one newline and text. Its internal lookup key uses
the upstream chunk prefix and hexadecimal MD5 of the UTF-8 bytes, not a
security or anonymization mechanism. Duplicate keys fail. Size checks do
not establish provenance: verify input versions and order separately.
Use `frozen=False` only for non-paper inputs.

`selection(dataset, len(data.passages))` returns deletion task number to
zero-based passage slot. MuSiQue takes the first 100 of a full PCG64
permutation seeded with 20260913. The other two use the big-endian first
eight SHA-256 bytes of ASCII `20260918|del|{rank}` (decimal, unpadded),
modulo corpus size. Probe forward with wraparound until unused. This
shared rule is not two independent uniform draws. Each query and each
selected passage has equal weight in the Cartesian product. Task numbers
are not ranking positions or sampling seeds. Start every task from the
same full base, never the previous neighbor.

## Using existing score banks

Use one finite raw score per query and local passage. Supply each bank's
own ordered axes, not axes inferred from its shape. For example, these
synthetic scores change on the survivors:

```pycon
>>> from rankprivacy.graph import ScoreBank, align_banks
>>> base = ScoreBank(("q",), ("a", "b", "c"), [[6., 3., 2.]])
>>> other = ScoreBank(("q",), ("a", "c"), [[1., 4.]])
>>> slots = align_banks(base, other, "b")
>>> slots.tolist()
[0, 2]

```

For prepared data, also pass `workload=data` to check the base axes.
Neighbor column `j` means base column `slots[j]`. A deleted item has no
neighbor slot. Do not slice base scores to simulate graph deletion, pad
with zeros or use a common normalization range. Pass the two raw rows
and slots to the separate privacy calculation, which min-max normalizes
each row on its own support in double precision. This alignment check
cannot detect mislabeled values or authenticate a bank. The corrected
HotpotQA main-point task 0 concerns likelihood accounting, not a different
passage selection or graph. Loss-version checks are separate.

## From a provider to the offline evaluator

Run `python -B -m examples.graph_deletion` from the repository root to see
a small synthetic graph rebuilt after a deletion. The example uses a
one-hop scorer to demonstrate the callback interface. It does not emulate
HippoRAG 2 or measure benchmark performance. Replace the provider and its
three callbacks for a real run. In particular, the base scorer and the
neighbor scorer must share their retrieval settings.

The `write_pair` helper in `rankprivacy/adapter.py` shows how to export
an aligned pair of raw score matrices. Call it with your own file name, two
`ScoreBank` objects and the deleted ID. For the paper-sized CLI, also follow
the [axis, precision and workload requirements](formats.md).

See also [the external adapter](independent.md) for fresh graph builds.

## Supplying a retriever

The following integration pattern requires external inputs and hooks.
The synthetic unit tests exercise both scoring branches without a retriever.

```python
from rankprivacy.graph import prepare_workload, selection, score_neighbor, align_banks

data = prepare_workload(dataset, queries, corpus)
slot = selection(dataset, len(data.passages))[rank]
deleted = tuple(data.passages)[slot]
other = score_neighbor(data, deleted, evidence, facts, build=build,
                       candidate_scores=candidate_scores, recognize=recognize)
slots = align_banks(base, other, deleted, workload=data)
```

1. Supply `evidence` keyed by passage, each value an `Evidence(facts, entities)`
   containing canonical fact and entity keys from frozen per-passage OpenIE.
   Supply `facts` mapping fact keys to subject, relation, object string triples.
   The adapter removes the passage before collecting live keys. Shared
   evidence remains; objects supported only by the deleted passage do not.
2. `build(passages, kept_evidence)` must return an independently prepared
   survivor index. The provider filters frozen stores, rebuilds derived graph
   state including synonym links on surviving entities, and prepares retrieval
   objects. Do not mutate or mask a base graph. The adapter checks ordered
   `passage_node_keys` and the exact sets of `fact_node_keys` and
   `entity_node_keys`. Those checks cannot verify edges or provider internals.
3. `candidate_scores(rag, query_id, question)` binds the frozen fact and
   passage query vectors for scoring and returns a dictionary of raw fact
   similarities in survivor fact-store order. Preserve the original numeric
   precision. MuSiQue uses min-max scaling (ones for a constant row) and
   reverses the last five entries of NumPy's default ascending argsort.
   The October protocol uses stable descending order on float32 dot products
   promoted to float64. Never reuse the base top five by position.
4. `recognize(request)` must verify the full prompt, model, settings and
   response provenance externally. Reuse only an equivalent input; reject
   conflicting request bindings. Return `Recognition(request, positions)`
   with distinct zero-based positions as a tuple for a successful parse.
   The request carries query key, question, ordered candidate keys and triples.
   Only a confirmed empty selection returns
   `Recognition(request, (), valid_empty=True)`. Missing or invalid responses
   are not dense retrieval.
5. The adapter remaps selected keys into current fact rows, calls
   `get_fact_scores` and `graph_search_with_fact_entities` with linking
   cutoff five, or `dense_passage_retrieval` for valid empty responses.
   The provider owns PPR parameters and graph computation. Both branches
   must return a permutation of local passage slots and matching scores,
   not a top-k prefix. The adapter scatters these into corpus order and
   stores float32 for MuSiQue and float64 for the other datasets.

The release does not provide extraction, embeddings, Recognition, the base
scorer, graph construction or original banks. Exactness here concerns
physical support under frozen inputs, not removal of semantic duplicates,
reproduction of every historical model call or a guarantee about arbitrary
incremental index updates.
