# Dependencies and attribution

## Running the offline code

The reference computation used CPython 3.10.21 and `numpy==1.26.4`. NumPy
is the only additional runtime package. The SVG renderer uses the standard
library, and the tests use `unittest`. Neither needs a plotting package,
a browser, or a graph engine.

In an isolated environment with that interpreter, install NumPy from an
approved source with `python -m pip install "numpy==1.26.4"`. For an offline
installation, use a compatible, separately obtained wheel with pip's
`--no-index` option. The interpreter and wheels are not distributed here.

## Reproducing graph scores

The offline calculations operate on supplied scores. They do not reconstruct
the retrieval system. Reproducing the original graph scores requires a
separate graph provider implementing the supplied hooks, authorized inputs, and the matching
upstream environment. Installing NumPy alone does not provide those scores.

The historical workflow used HippoRAG 2 from OSU Natural Language Processing.
The paper snapshot declared `2.0.0-alpha.4` and supplied the reference data
layout and prompt definitions. The exact-deletion graph builder for HotpotQA
and 2WikiMultiHopQA targeted a separate `2.0.0a5` snapshot. These are source
version labels, not interchangeable installation instructions. Use the
adapter's own environment specification, separate from the offline runtime.

Credit HippoRAG 2 as described by Gutiérrez et al., [From RAG to Memory](https://proceedings.mlr.press/v267/gutierrez25a.html) (ICML 2025). Cite the
original datasets and models actually used in any independent reproduction.

## Redistribution

No third-party code, live graph provider, model weights, raw datasets, or retrieval
caches are bundled. Obtain each external resource under its own terms.

- CPython: PSF License Version 2 and accompanying notices. Retain the applicable
  notices and document changes if distributing a modified interpreter.
- NumPy: BSD-3-Clause. Preserve the required notices, conditions, and disclaimer
  for source or binary redistribution. Do not imply endorsement. Binary wheels
  may include libraries with additional terms.
- HippoRAG 2: MIT, copyright (c) 2025 OSU Natural Language Processing. Copies
  or substantial portions must retain the copyright and permission notices.
  Academic citation does not replace those notices. The code license does
  not establish rights to redistribute datasets, model outputs, or weights.

The project's original code is released under [BSD-3-Clause](../LICENSE).
The upstream software and the benchmark datasets retain their own terms.

Historical source identifiers (from experiment provenance, not a fresh checkout):
paper reference data and prompts: `5f7ffa7ffaf9ed2d7b963826c61edc356516bdae`;
2WikiMultiHopQA and HotpotQA graph integration: `1438aba3fc44ff10573e5a5e1e7cc3c7f9794aff`.
