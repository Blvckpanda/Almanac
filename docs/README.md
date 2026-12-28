# Almanac documentation

One place for the product's written record. `context/` holds the living
architecture and the agent rules; `docs/` holds the product documentation
a reader needs. Every document has exactly one job.

## Map

| Document | Owns | Does not |
| --- | --- | --- |
| [concepts.md](concepts.md) | What Almanac is, who it is for, the report's four blocks, the glossary | Numbers that change — those are read from `config.py` |
| [setup.md](setup.md) | Install, run, Docker, tests, CI, troubleshooting | Feature promises |
| [data-contracts.md](data-contracts.md) | Schema contracts, canonical columns, strict parsing, scaling | Analysis results |
| [methodology.md](methodology.md) | How every number is computed, its industry source and its limits | Benchmark outcomes (those are committed result files) |
| [research.md](research.md) | Market and competitor research, dated, with sources | Anything about the code |
| [changelog.md](changelog.md) | What changed in each version | Plans |
| [`context/project-overview.md`](../context/project-overview.md) | Current scope, in/out, success criteria | — |
| [`context/architecture.md`](../context/architecture.md) | Module boundaries and import rules | — |
| [`context/decisions.md`](../context/decisions.md) | Every decision and its rationale | — |
| [`context/code-standards.md`](../context/code-standards.md) | Code rules | — |

## The anti-drift contract

1. A code change ships its documentation change in the same commit.
2. Numbers that live in code (thresholds, intervals, defaults) are
   described in prose and point at `config.py` — they are not copied into
   tables that rot. Where a table is unavoidable, a test guards the link.
3. No claim about accuracy or performance appears in a document before a
   committed result file in this repository backs it.
4. Past tense for what was built, present tense for what exists now.
   Never the future tense written in the present tense.
