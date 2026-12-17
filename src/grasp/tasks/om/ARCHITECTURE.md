# Architecture of `grasp.tasks.om`

The ontology matching code is split into five layers. Each layer is a package,
except the SPARQL layer, which is a single module; within a layer, each topic
has its own module. The orchestration of a whole run lies outside this package
(see [Orchestration](#orchestration)).

**Import rule:** a module imports only from its own layer or from lower layers,
never from a higher one. `Scripts/om_orchestrator/tests/test_layer_architecture.py`
checks this for every module.

| Layer | Package / module | Contents | Must not |
|---|---|---|---|
| 1 | `foundation/` | basic types, vocabulary, configuration access, text normalization, text vectors, text layout | access a KG |
| 2 | `sparql_access.py` | generic SPARQL access: running queries, VALUES blocks, building query text, single-entity lookups | contain domain logic (profiles, groups, anchors) |
| 3 | `data_models/` | pydantic models and dataclasses passed between stages | do I/O |
| 4 | `kg_operations/` | domain queries and computations on KGs | contain GRASP tasks or prompts |
| 5 | `tasks/` | GRASP tasks with their prompts (`tasks/prompts/`) and LLM functions; certification and recall estimation | — |

## Modules

| Layer | Module | Contents |
|---|---|---|
| 1 | `types.py` | `IRI`, `Side`, SPARQL binding types, name types |
| 1 | `rdf_vocabulary.py` | standard prefixes, default predicate canon, kind memberships of the default partitions (`KIND_ALTERNATIVES`), IRI helpers |
| 1 | `configuration.py` | settings of the om task in the GRASP config: task instructions, `know_before_use`, entity space |
| 1 | `text_normalization.py` | normalization ladder (raw, case, ... inflection) and string transforms |
| 1 | `text_vectors.py` | texts as vectors, cosine similarity matrix of two text lists |
| 1 | `rendering.py` | `Section`, `Item`, `Table` and their text form for prompts |
| 2 | `sparql_access.py` | query execution, VALUES blocks, query building, lookups (`ensure_known`) |
| 3 | `profile.py` | staged KG profile (stages a–f): roles, partitions, groups, findings, flags; `EntityMemberships` |
| 3 | `candidates.py` | generators (population, key/vector/neighbour strategy, selection), candidates, anchors, run ensembles, merged candidates, strata, strategy history, stage results |
| 3 | `alignment_state.py` | `AlignmentState`: working profiles, accepted and rejected equivalences, cross-KG non-competing partitions |
| 3 | `equivalence.py` | `Equivalence`, provenance, events (proposed, accepted, rejected; candidate lists), entity record |
| 3 | `verification.py` | verdicts, judge variants, certification parameters and results, `JudgingUnit`, `JudgedCandidates`, `CandidateStopParams`, `RecallParams`, `RecallEstimate` |
| 4 | `grouping.py` | partitions and groups as membership patterns, entities per group (`retrieve_grouping_by_entity`) |
| 4 | `profile_statistics.py` | statistics of the profile stages, per partition or group |
| 4 | `candidate_generation.py` | values of the entities (`retrieve_value_rows`), indices per normalization level, key, vector and neighbour comparison, competing counterparts, trial samples |
| 4 | `candidate_selection.py` | selection (`select_candidates`), merge of runs (Pareto layers, Venn cells, budget), anchor merge and strata (`merge_anchors`, `get_anchor_strata`), judging units (`build_judging_units`), strategy outcomes |
| 4 | `entity_rendering.py` | `EntityDisplay`: entities shown to the LLM in all stages, from the profile's roles |
| 5 | `profile_stage.py`, `profile_tasks.py` | base of the profile stages; the six tasks `om-profile-*` |
| 5 | `cross_kg_competition_task.py` | `om-cross-kg-competition` |
| 5 | `anchor_task.py` | `om-anchors`, built on the candidate stage |
| 5 | `candidate_task.py` | `om-candidates`: strategies, trial runs, full runs, ensemble evaluation |
| 5 | `search_verify_task.py` | `om-search-verify`: the judge of candidate units and recall samples |
| 5 | `verify_task.py` | `om-verify`: the agentic anchor judge |
| 5 | `certification.py` | sampling plans and stop rules, anchor certification, stop rule of candidate strata, recall estimation |
| 5 | `judge_functions.py`, `function_registry.py`, `prompting.py`, `task_input.py` | shared judge function (`show_entities`), registry of LLM functions, prompt loading, resolving a task's input |

## Where does a new piece of code go?

- A type, constant or IRI helper used everywhere, without KG access → `foundation/`.
- A helper that only builds or runs SPARQL, whatever the query means → `sparql_access.py`.
- A data structure that is stored, passed between stages or validated → `data_models/`.
- A function that asks a KG something with domain meaning (members of a group,
  coverage of a predicate, values of entities) or computes on such results → `kg_operations/`.
- Everything the LLM sees or calls (task setup, functions, prompts) → `tasks/`.
- Order of the stages, files of a run, ledger, stores → the orchestration.

If a lower layer seems to need something from a higher one, the shared part
belongs lower (e.g. the names of the normalization levels are in
`foundation/text_normalization.py`, so that `data_models/candidates.py` can
validate them).

## Orchestration

The orchestration lies in `Scripts/om_orchestrator/orchestration_scripts/`, as
a sixth layer on top of `tasks/`.

| Module | Contents |
|---|---|
| `orchestrate.py` | `main`: order of the stages, round loop, `RunContext`, step budgets, output directory |
| `task_file.py` | task file (YAML): `OmSettings`, fields the pipeline sets itself |
| `handle_profiling.py` | profile stages of both KGs, stored per stage, run again when their input changed |
| `handle_cross_kg_competition.py` | cross-KG competition task |
| `handle_anchor_task.py`, `handle_anchor_judging.py` | anchor task, full runs and strata; certification, judgment log, ledger events |
| `handle_candidate_task.py`, `handle_candidate_judging.py` | candidate task and full run of its ensemble; judging of the units with the stop rule, ledger events |
| `handle_recall.py` | recall sample, its judging and the estimate |
| `handle_output.py` | `alignment.rdf` (OAEI format) and `report.json` |
| `ledger.py` | `AlignmentLedger`: append-only ledger of events, in blocks |
| `store_candidates.py`, `store_memberships.py` | SQLite stores: every candidate of all stages and rounds; partition and groups of every entity |
| `parallel_judging.py` | `JudgingPool`: judge calls in parallel over a pool of model API keys |
| `grasp_runner.py`, `orchestration_model.py` | GRASP task call with its JSONL log; `TaskContext`, errors |

## Main flows

A run: profiling → alignment state → cross-KG competition → anchor round 0 →
rounds n = 1, 2, … of candidates and recall until the stop criterion → output.
Every stage follows one pattern (`orchestrate.py`): if the ledger has its block,
it is skipped; otherwise it runs, writes its events as one ledger block, and the
next stage gets the alignment state updated from the ledger.

- **KG profile** (`handle_profiling.py`; `tasks/profile_tasks.py` on `tasks/profile_stage.py`):
  1. per KG: a space, b partitions, c roles;
  2. d groups for both KGs, each with the partner's profile in view;
  3. per KG: e group for every group not excluded (small groups get their default without LLM), then f revision.

  Statistics from `kg_operations/profile_statistics.py` over `kg_operations/grouping.py`;
  result `data_models/profile.py`. Afterwards the entity memberships are retrieved once (`store_memberships.py`).
- **Cross-KG competition** (`handle_cross_kg_competition.py`, `tasks/cross_kg_competition_task.py`):
  which partitions of the two KGs do not compete; stored in the alignment state.
- **Anchor round** (`handle_anchor_task.py`, `tasks/anchor_task.py`):
  1. the LLM tries key strategies and selects an ensemble;
  2. full runs (`run_full_anchor_ensemble`), merge with conflicts and strata (`merge_anchors`, `get_anchor_strata`); the candidates go into the candidate store;
  3. certification of each stratum by sampling (`handle_anchor_judging.py`; `tasks/certification.py`: `certify`) with `om-verify` (`tasks/verify_task.py`) or the one-shot judge (`run_one_shot`);
  4. ledger: per judged pair accepted, rejected or (unsure) proposed; the other pairs of accepted strata accepted; further pairs the judges set proposed.
- **Candidate round** (`orchestrate.py`: `prepare_judging_units`; `handle_candidate_task.py`, `tasks/candidate_task.py`):
  1. the LLM tries key, vector and neighbour strategies (collection in `kg_operations/candidate_generation.py`, selection in `kg_operations/candidate_selection.py`), sees the strategy history of earlier rounds and selects an ensemble (`evaluate_run_ensemble`, `finish`);
  2. full run of the ensemble (`run_full_ensemble`) with its merge; its candidates and all proposals go into the candidate store (`store_candidates.py`);
  3. judging units with their strata (`build_judging_units`): every mutual pair with both lists, every other entity with a list alone; each list holds the global Pareto layers of all candidates found so far, within the budget;
  4. judged candidates (`JudgedCandidates`, from `AlignmentLedger.get_judged_candidates`): a unit none of whose focus entities has a candidate that was not judged with it before is not judged again; the candidate stage shows the share of such lists.
- **Candidate judging** (`handle_candidate_judging.py`, `tasks/search_verify_task.py`):
  1. per unit, `om-search-verify` (variant `CandidateJudgeVariant`) judges the lists and searches beyond them;
  2. the strata form one queue, each in seeded random order until its stop rule (`judge_strata_in_queue`; `tasks/certification.py`: `stops_stratum`), in parallel over `parallel_judging.py`; judgments of units started before the stop are not used (the result does not depend on the number of workers); units not judged stay unmatched;
  3. ledger: per focus entity its candidate list (judgments finished without error); an equivalence accepted if it touches a focus entity, else proposed; a mutual pair the judge did not set rejected.
- **Recall estimation** (`handle_recall.py`, `tasks/certification.py`):
  1. strata of the unmatched source entities outside excluded groups (neighbours of matched entities, rest); a consistent sample, allocated per stratum;
  2. each sampled entity is searched by `om-search-verify` without lists;
  3. the estimate uses the state before the round's finds; `stop_reason` decides whether another round follows;
  4. the finds go into the ledger as accepted; a source entity matched only by recall rounds stays in the population of later estimates (`get_source_entities_accepted_only_in`).
- **Ledger and alignment state** (`ledger.py`, `data_models/equivalence.py`, `data_models/alignment_state.py`):
  events proposed, accepted, rejected (with provenance) and the candidate lists shown to judges;
  the last accepted or rejected event determines the status. Views: alignment state
  (`update_alignment_state`), entity record (`record`), judged candidates, source entities matched only by recall.
- **Output** (`handle_output.py`): every accepted equivalence; an entity with more than one partner is listed as a conflict in the report.

## Key design decisions

| Decision | Reason |
|---|---|
| Layers with the import rule; the orchestration outside the package | each GRASP task runs and is tested on its own; the flow of a run does not belong into the tasks |
| The ledger is the only record of decisions; the alignment state is a snapshot built from it; one block per stage | decisions stay traceable and reversible (provenance); a block cut off by a crash is ignored, so the stage simply runs again |
| Judges are blind to each other's decisions; every judgment is a fresh conversation | independent verdicts are what the sampling plans and the recall estimate assume |
| Rejected pairs stay in the candidate lists, as judged candidates | a judge that gets a new candidate sees the old one too and can compare |
| Units judged before are not judged again | in the pilots, the same lists judged again mostly gave the same judgment, and the partners set the second time were mostly wrong |
| Merge of runs by Pareto layers and Venn cells, not by a weighted formula | ranks of different runs are not comparable; the cells condense the ensemble for the LLM and form the strata |
| A stop rule per stratum of candidate units; units not judged stay unmatched | the LLM cost follows the units with a partner; a stop too early shows up in the recall estimate |
| Recall finds go into the ledger but stay in the recall population | otherwise the finds would leave the sample but not the population, and the estimate would fall without a reason |
| Competition is measured against all entities except those of non-competing partitions; partitions are exclusive | the competitors of an entity are unique; each fact has one place (within a KG its profile, across the KGs the alignment state) |
| Deterministic code only as tools, consequence previews and guards; the LLM decides profile and strategies | vocabulary defaults would hide gaps that reappear on the next KG |
