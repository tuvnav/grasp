"""
The search-verify judge (om-search-verify): an agent gets a unit (focus
entities with their candidate lists, tasks/candidate_task.py and
kg_operations/candidate_selection.py: build_judging_units), judges the
candidates and searches beyond the lists with the KG functions; it sets
equivalences and finishes.

The variant (CandidateJudgeVariant) decides how the unit is shown: focused
(the focus entities are named, each with its list) or clusters (two lists of
entities, the focus not named), with or without the signals of the candidates
(what each strategy found for the pair, bundled by strategy, strongest first),
in rank order or shuffled, with or without the profiles of both knowledge
graphs. The judge sees the evidence of the strategies, never the
decisions of other judges.

set_equivalence checks that both entities exist (know_before_use), lie in the
entity space and in no excluded group, and that their partitions compete;
otherwise it is an error and nothing is set. Entities that are matched
already may get another equivalence; the judge is not told (judges are blind
to each other's decisions). Only equivalences set in this run can be deleted;
one set against an earlier equivalence is kept and listed as a conflict in the
report; resolving conflicts is not part of the pipeline.
"""
import random
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import Any, Callable

from grasp.manager import KgManager
from grasp.model import Message
from grasp.sparql.types import AskResult
from grasp.sparql.utils import prepare_identifier_for_sparql
from grasp.tasks.base import GraspTask
from grasp.tasks.entities import prepare_entity
from grasp.tasks.om.data_models.alignment_state import AlignmentState
from grasp.tasks.om.data_models.candidates import (
    CandidateStrategyKind,
    KeyMatchSignal,
    MatchSignal,
    NeighboursMatchSignal,
    RunSignalInfos,
    ValuePatternSource,
    VectorMatchSignal,
)
from grasp.tasks.om.data_models.profile import describe_predicate_pattern
from grasp.tasks.om.data_models.verification import (
    CandidateJudgeVariant,
    FocusEntity,
    JudgingUnit,
    ListedCandidate,
    SearchVerifyInput,
    SearchVerifyResult,
)
from grasp.tasks.om.foundation.configuration import know_before_use, load_task_instructions
from grasp.tasks.om.foundation.types import IRI, EntityKey, EntityPairKey, Side
from grasp.tasks.om.foundation.rendering import Item, Section, SectionContent, format_display_content
from grasp.tasks.om.foundation.text_normalization import normalization_level_order
from grasp.tasks.om.kg_operations.entity_rendering import LONG_VIEW, EntityDisplay, clip_value
from grasp.tasks.om.sparql_access import ensure_known
from grasp.tasks.om.tasks.function_registry import FunctionRegistry
from grasp.tasks.om.tasks.judge_functions import SHOW_ENTITIES, show_entities, show_entities_definition
from grasp.tasks.om.tasks.prompting import (
    add_equivalence_condition,
    add_judge_common,
    fill_function_name_placeholders,
    load_prompt,
)
from grasp.tasks.om.tasks.task_input import group_names_by_entity, managers_by_side
from grasp.tasks.om.tasks.verify_task import describe_knowledge_graphs
from grasp.utils import FunctionCallException, format_section

SIDES = (Side.SOURCE, Side.TARGET)
NUM_SHOWN_MATCHES_PER_STRATEGY = 3  # matches of one strategy shown per candidate
STRATEGY_ORDER = ["key", "embedding", "idf_char_3grams", "neighbours"]  # strongest evidence first


class SearchVerifyFunctionName(StrEnum):
    SHOW_ENTITIES = SHOW_ENTITIES
    SET_EQUIVALENCE = "set_equivalence"
    DELETE_EQUIVALENCE = "delete_equivalence"
    FINISH = "finish"


@dataclass
class SearchVerifyState:
    kg_managers: dict[Side, KgManager]
    alignment_state: AlignmentState
    unit: JudgingUnit
    variant: CandidateJudgeVariant
    entity_displays: dict[Side, EntityDisplay]
    know_before_use: bool
    # the entities shown, per side, in the order shown
    presented: dict[Side, list[IRI]] = field(default_factory=dict)
    equivalences: list[EntityPairKey] = field(default_factory=list)  # set in this run
    # (side, entity) -> its partition (None: in none), the excluded group it is in (None: in none)
    partition_cache: dict[EntityKey, str | None] = field(default_factory=dict)
    excluded_group_cache: dict[EntityKey, str | None] = field(default_factory=dict)
    finished: bool = False
    rationale: str = ""
    unsure: list[EntityKey] = field(default_factory=list)

    @property
    def kg_names(self) -> dict[Side, str]:
        return {
            side: self.alignment_state.get_kg_profile(side).kg_name for side in SIDES}


func_reg = FunctionRegistry()


# ---------------------------------------------------------------- what is shown

def ordered_candidates(focus: FocusEntity, variant: CandidateJudgeVariant, seed: str) -> list[ListedCandidate]:
    """
    The candidates of a focus entity in rank order, or shuffled (seeded by the unit).
    """
    candidates = list(focus.candidates)
    if variant.candidate_order == "random":
        random.Random(f"{seed}|{focus.entity}").shuffle(candidates)
    return candidates


def presented_entities(unit: JudgingUnit, variant: CandidateJudgeVariant) -> dict[Side, list[IRI]]:
    """
    Per side the entities shown: the focus entities of the side and the
    candidates of the other side's focus entities, each once.
    """
    presented: dict[Side, list[IRI]] = {side: [] for side in SIDES}
    for focus in unit.focus:
        side, other_side = Side(focus.side), Side.other_side(Side(focus.side))
        presented[side].append(focus.entity)
        presented[other_side] += [c.entity for c in ordered_candidates(focus, variant, unit.key)]
    return {side: list(dict.fromkeys(entities)) for side, entities in presented.items()}


def strategy_name(run: RunSignalInfos) -> str:
    """
    'key', 'neighbours' or, for a vector run, its vectorizer.
    """
    return (
        run.vectorizer if run.kind == CandidateStrategyKind.VECTOR
        and run.vectorizer is not None
        else run.kind
    )


def format_value_source(source: ValuePatternSource) -> str:
    """
    A value source as named in the profile, or its own pattern.
    """
    return f"role '{source}'" if isinstance(source, str) else f"({describe_predicate_pattern(source)})"


def format_strategy(run: RunSignalInfos) -> str:
    """
    What a run compared, without the run itself (several runs of one strategy
    share it), e.g. "key matches on role 'names' on both sides" or
    "embedding matches on role 'names' ~ role 'synonyms'".
    """
    source_projection, target_projection = (
        format_value_source(
            run.values_projection.by_side(side)
            ) for side in (Side.SOURCE, Side.TARGET)
        )
    projection = (
        f"{source_projection} on both sides" if source_projection == target_projection
        else f"{source_projection} ~ {target_projection}"
    )
    transforms = ", with transforms" if run.normalization is not None and run.normalization.transforms else ""
    return f"{strategy_name(run)} matches on {projection}{transforms}"


def signal_strength(signal: MatchSignal) -> float:
    """
    Sort key within a strategy, strongest match first: the finer normalization
    level, the higher cosine, the rarer witness.
    """
    match signal:
        case KeyMatchSignal():
            return normalization_level_order(signal.level)
        case VectorMatchSignal():
            return -signal.cosine
        case NeighboursMatchSignal():
            return signal.bucket_size[0] * signal.bucket_size[1]


def format_match_signal(signal: MatchSignal, entity_displays: dict[Side, EntityDisplay]) -> str:
    """One match for a pair, source side first; the cosine of a vector match only orders."""
    match signal:
        case KeyMatchSignal():
            source_values, target_values = signal.values
            return (f'key "{clip_value(signal.key)}" on level "{signal.level}" from '
                    f"{', '.join(repr(clip_value(value)) for value in source_values)} ~ "
                    f"{', '.join(repr(clip_value(value)) for value in target_values)}")
        case VectorMatchSignal():
            return f'"{clip_value(signal.texts[0])}" ~ "{clip_value(signal.texts[1])}"'
        case NeighboursMatchSignal():
            source_witness, target_witness = signal.witness
            # own patterns: strategy names them; structure relation kinds:
            # the concrete relation used here
            relations = ("" if "own" in signal.relations
                         else f" over {signal.relations[0]} ~ {signal.relations[1]}")
            shared = (f", shared by {signal.bucket_size[0]} source x {signal.bucket_size[1]} target entities"
                      if signal.bucket_size != (1, 1) else "")
            return (f"witness {entity_displays[Side.SOURCE].show_line(source_witness)} = "
                    f"{entity_displays[Side.TARGET].show_line(target_witness)}{relations}{shared}")


def format_candidate_signals(
        candidate: ListedCandidate, entity_displays: dict[Side, EntityDisplay]
        ) -> list[SectionContent]:
    """
    The matches of a candidate bundled by strategy: the strongest strategy first,
    within it the strongest match first; a line found by several runs once.
    """
    # (strategy name, formatted strategy header) -> match signals
    signals_by_strategy: dict[tuple[str, str], list[MatchSignal]] = {}
    for evidence in candidate.signals:
        strategy_key = (strategy_name(evidence.run), format_strategy(evidence.run))
        signals_by_strategy.setdefault(strategy_key, []).extend(evidence.matches)

    ordered_strategies = sorted(
        signals_by_strategy.items(),
        key=lambda strategy_signals: (
            STRATEGY_ORDER.index(strategy_signals[0][0]),
            min(map(signal_strength, strategy_signals[1])),
            ),
        )
    strategy_items: list[Item] = []
    for (_, strategy_header), signals in ordered_strategies:
        lines = list(dict.fromkeys(
            format_match_signal(signal, entity_displays)
            for signal in sorted(signals, key=signal_strength)
            ))
        matches = [Item(line) for line in lines[:NUM_SHOWN_MATCHES_PER_STRATEGY]]
        if len(lines) > NUM_SHOWN_MATCHES_PER_STRATEGY:
            matches.append(Item(f"+{len(lines) - NUM_SHOWN_MATCHES_PER_STRATEGY} more"))
        strategy_items.append(Item(strategy_header, matches))
    return ["Signals:", *strategy_items, "Context in its ontology:"]


def witnesses_of(unit: JudgingUnit) -> dict[Side, list[IRI]]:
    """
    The witness pairs of the neighbour matches shown, per side (to name them).
    """
    witnesses: dict[Side, list[IRI]] = {side: [] for side in SIDES}
    for focus in unit.focus:
        for candidate in focus.candidates:
            for evidence in candidate.signals:
                for signal in evidence.matches:
                    if isinstance(signal, NeighboursMatchSignal):
                        witnesses[Side.SOURCE].append(signal.witness[0])
                        witnesses[Side.TARGET].append(signal.witness[1])
    return witnesses


def numbered(section: Section, number: int) -> Section:
    """The section of an entity with its number in front of the title."""
    return replace(section, title=f"{number}. {section.title}")


def focused_input(state: SearchVerifyState) -> str:
    """
    Each focus entity with its candidates.
    """
    kg_names = state.kg_names
    sections = []
    with_candidates = any(focus.candidates for focus in state.unit.focus)
    for number, focus in enumerate(state.unit.focus, start=1):
        side, other_side = Side(focus.side), Side.other_side(Side(focus.side))
        subsections = [state.entity_displays[side].show_section(focus.entity, LONG_VIEW)]
        candidates = ordered_candidates(focus, state.variant, state.unit.key)
        if candidates:
            candidate_sections = []
            for candidate_number, candidate in enumerate(candidates, start=1):
                section = numbered(
                    state.entity_displays[other_side].show_section(candidate.entity, LONG_VIEW), candidate_number
                    )
                if state.variant.show_signals:
                    section = replace(
                        section, content=[*format_candidate_signals(candidate, state.entity_displays), *section.content]
                        )
                candidate_sections.append(section)
            subsections.append(Section(
                f"Candidates in the {other_side.value} ontology {kg_names[other_side]}",
                subsections=candidate_sections,
                ))
        sections.append(Section(
            f"Focus entity {number}, from the {side.value} ontology {kg_names[side]}", subsections=subsections))
    if with_candidates:
        instruction = (
            "Find the equivalent of each focus entity in the other ontology, or verify that it has none. "
            "Examine its candidates closely first; search the other ontology beyond them only if none of "
            "them fits or doubts remain."
            )
    else:
        instruction = "Find the equivalent of each focus entity in the other ontology, or verify that it has none."
    return instruction + "\n\n" + "\n\n".join(format_display_content(section, level=3) for section in sections)


def clusters_input(state: SearchVerifyState) -> str:
    """The entities of both sides as two lists, without naming the focus."""
    kg_names = state.kg_names
    sections = []
    for side in SIDES:
        entities = state.presented[side]
        sections.append(Section(
            f"Entities of the {side.value} ontology {kg_names[side]}",
            [] if entities else ["none"],
            [numbered(state.entity_displays[side].show_section(entity, LONG_VIEW), number)
             for number, entity in enumerate(entities, start=1)],
            ))
    instruction = (
        "Find the equivalences between the listed entities of the two ontologies. Examine the listed "
        "entities closely against each other first; search the ontologies beyond the lists only if a "
        "listed entity has no fitting counterpart among them or doubts remain."
        )
    return instruction + "\n\n" + "\n\n".join(format_display_content(section, level=3) for section in sections)


# ---------------------------------------------------------------- checks of set_equivalence

def ask(manager: KgManager, sparql: str) -> bool:
    result = manager.execute_sparql(manager.fix_prefixes(sparql))
    assert isinstance(result, AskResult), "expected an ASK query"
    return result.boolean


def matches_membership(
        manager: KgManager, entity: IRI, membership_sparql: str
        ) -> bool:
    return ask(
        manager,
        "ASK { VALUES ?s {"
        + f"{prepare_identifier_for_sparql(entity, manager.iri_literal_parser)}"
        + f" }} {membership_sparql} }}"
        )


def check_entity_space(state: SearchVerifyState, side: Side, entity: IRI) -> None:
    profile = state.alignment_state.get_kg_profile(side)
    if profile.entity_space and not entity.startswith(tuple(profile.entity_space)):
        raise FunctionCallException(
            f"The entity {entity} is not among the entities to be aligned in the {side.value} ontology "
            f"{profile.kg_name}: its IRI starts with none of {profile.entity_space}."
            )


def excluded_group_of(state: SearchVerifyState, side: Side, entity: IRI) -> str | None:
    """
    The first excluded group the entity is in (None: in none); cached.
    """
    key = (side, entity)
    if key not in state.excluded_group_cache:
        profile = state.alignment_state.get_kg_profile(side)
        state.excluded_group_cache[key] = next(
            (name for name in profile.excluded_group_names()
             if matches_membership(state.kg_managers[side], entity, profile.get_group(name).definition.membership_sparql)),
            None,
            )
    return state.excluded_group_cache[key]


def check_not_excluded(state: SearchVerifyState, side: Side, entity: IRI) -> None:
    group = excluded_group_of(state, side, entity)
    if group is not None:
        profile = state.alignment_state.get_kg_profile(side)
        reason = profile.get_group(group).exclusion_reason
        raise FunctionCallException(
            f"The entity {entity} is not to be aligned: it belongs to the group {group} of the "
            f"{side.value} ontology {profile.kg_name}, which is excluded from the alignment"
            + (f" ({reason})." if reason else ".")
            )


def partition_of(state: SearchVerifyState, side: Side, entity: IRI) -> str | None:
    """The partition of the entity: the first whose membership it matches (None: in none); cached."""
    key = (side, entity)
    if key not in state.partition_cache:
        profile = state.alignment_state.get_kg_profile(side)
        state.partition_cache[key] = next(
            (partition.name for partition in profile.partitions
             if matches_membership(state.kg_managers[side], entity, partition.membership_sparql)),
            None,
            )
    return state.partition_cache[key]


def non_competing_reason(
        state: SearchVerifyState, entity_pair: EntityPairKey
        ) -> str | None:
    """
    Why the partitions of the two entities do not compete;
    None: they compete (or one has none).
    """
    source_partition = partition_of(state, Side.SOURCE, entity_pair[0])
    target_partition = partition_of(state, Side.TARGET, entity_pair[1])
    if source_partition is None or target_partition is None:
        return None
    if state.alignment_state.competes(Side.SOURCE, source_partition, Side.TARGET, target_partition):
        return None
    reason = next(
        (other.reason for other
         in state.alignment_state.non_competing_partitions(Side.SOURCE, source_partition)
         if Side(other.side) == Side.TARGET and other.partition == target_partition
         ),
        "")
    return (
        f"The source entity is in the partition {source_partition} "
        "and the target entity in the partition "
        f"{target_partition}, which do not compete with each other"
        + (f": {reason}." if reason else ".")
        )


def format_pair(pair: EntityPairKey) -> str:
    return f"'{pair[0]}' = '{pair[1]}'"


# ---------------------------------------------------------------- LLM functions

def resolve_entity(
        state: SearchVerifyState, side: Side, iri: Any, known: set[str]
        ) -> IRI:
    """
    The full IRI of an entity of the side, checked: it exists (know_before_use),
    is in the entity space and in no excluded group.
    """
    if not isinstance(iri, str) or not iri:
        raise FunctionCallException(f"The {side.value} entity is missing")
    manager = state.kg_managers[side]
    try:
        full_iri = IRI(prepare_entity(manager, iri).identifier)
    except ValueError as error:
        raise FunctionCallException(str(error)) from error
    if state.know_before_use:
        ensure_known(manager, full_iri, known)
    check_entity_space(state, side, full_iri)
    check_not_excluded(state, side, full_iri)
    return full_iri


@func_reg.register(SearchVerifyFunctionName.SHOW_ENTITIES)
def show_entities_of_kg(state: SearchVerifyState, fn_args: dict, known: set[str]) -> str:
    return show_entities(
        {kg_name: state.entity_displays[side] for side, kg_name in state.kg_names.items()}, fn_args, known)


@func_reg.register(SearchVerifyFunctionName.SET_EQUIVALENCE)
def set_equivalence(state: SearchVerifyState, fn_args: dict, known: set[str]) -> str:
    pair = (resolve_entity(state, Side.SOURCE, fn_args.get("source_entity"), known),
            resolve_entity(state, Side.TARGET, fn_args.get("target_entity"), known))
    if pair in state.equivalences:
        return f"{format_pair(pair)} is set already."
    entities_do_not_compete = non_competing_reason(state, pair)
    if entities_do_not_compete is not None:
        raise FunctionCallException(entities_do_not_compete + " The equivalence is not set.")
    state.equivalences.append(pair)
    return f"Set {format_pair(pair)}."


@func_reg.register(SearchVerifyFunctionName.DELETE_EQUIVALENCE)
def delete_equivalence(state: SearchVerifyState, fn_args: dict, known: set[str]) -> str:
    source_entity, target_entity = fn_args.get("source_entity"), fn_args.get("target_entity")
    pair = next((p for p in state.equivalences if p == (source_entity, target_entity)), None)
    if pair is None:
        raise FunctionCallException(
            f"You did not set '{source_entity}' = '{target_entity}' in this task; only equivalences you set "
            "here can be deleted (use the full IRIs)."
            )
    state.equivalences.remove(pair)
    return f"Deleted {format_pair(pair)}."


@func_reg.register(SearchVerifyFunctionName.FINISH)
def finish(state: SearchVerifyState, fn_args: dict, known: set[str]) -> str:
    rationale = fn_args.get("rationale")
    if not rationale:
        raise FunctionCallException("A rationale is required")
    unsure_iris = fn_args.get("unsure") or []
    if not isinstance(unsure_iris, list):
        raise FunctionCallException("unsure must be a list of entity IRIs (it may be empty)")
    # focused: the focus entities can be unsure; clusters: every presented entity
    if state.variant.presentation == "focused":
        allowed = {(Side(focus.side), focus.entity) for focus in state.unit.focus}
    else:
        allowed = {(side, entity) for side in SIDES for entity in state.presented[side]}
    unsure: list[EntityKey] = []
    for iri in unsure_iris:
        keys = [key for key in allowed if key[1] == iri]
        if not keys:
            raise FunctionCallException(
                f"{iri} cannot be marked unsure: only " + ("the focus entities" if state.variant.presentation == "focused"
                                                           else "the listed entities") + " can.")
        unsure += keys
    state.unsure = sorted(set(unsure))
    state.rationale = rationale
    state.finished = True
    return f"Finished with {len(state.equivalences)} equivalences."


def function_definitions(function_names: list[SearchVerifyFunctionName], kg_names: list[str]) -> list[dict]:
    entity_properties = {
        "source_entity": {"type": "string", "description": "The exact IRI of the source entity."},
        "target_entity": {"type": "string", "description": "The exact IRI of the target entity."},
    }
    definitions = {
        SearchVerifyFunctionName.SHOW_ENTITIES: show_entities_definition(kg_names),
        SearchVerifyFunctionName.SET_EQUIVALENCE: {
            "name": SearchVerifyFunctionName.SET_EQUIVALENCE,
            "description": "Sets an equivalence between a source and a target entity.",
            "parameters": {"type": "object", "properties": entity_properties,
                           "required": list(entity_properties), "additionalProperties": False},
            "strict": True,
        },
        SearchVerifyFunctionName.DELETE_EQUIVALENCE: {
            "name": SearchVerifyFunctionName.DELETE_EQUIVALENCE,
            "description": "Deletes an equivalence you set in this task.",
            "parameters": {"type": "object", "properties": entity_properties,
                           "required": list(entity_properties), "additionalProperties": False},
            "strict": True,
        },
        SearchVerifyFunctionName.FINISH: {
            "name": SearchVerifyFunctionName.FINISH,
            "description": "Finishes the task after you have set all equivalences you found.",
            "parameters": {
                "type": "object",
                "properties": {
                    "rationale": {"type": "string", "description": "Short explanation of your decisions."},
                    "unsure": {"type": "array", "items": {"type": "string"},
                               "description": "IRIs of the entities you could not decide on; empty if none."},
                },
                "required": ["rationale", "unsure"],
                "additionalProperties": False,
            },
            "strict": True,
        },
    }
    return [definitions[name] for name in function_names]


# ---------------------------------------------------------------- the task

class SearchVerifyTask(GraspTask):
    """Input: a serialized SearchVerifyInput. Output: a SearchVerifyResult."""
    name = "om-search-verify"
    state: SearchVerifyState

    def setup(self, input: Any) -> str:
        try:
            search_verify_input = SearchVerifyInput.model_validate(input)
        except Exception as error:
            raise ValueError(f"Input must be a serialized SearchVerifyInput: {error}") from error
        alignment_state = search_verify_input.alignment_state
        managers = managers_by_side(self, alignment_state.source_kg_name, alignment_state.target_kg_name)
        self.state = SearchVerifyState(
            kg_managers=managers,
            alignment_state=alignment_state,
            unit=search_verify_input.unit,
            variant=search_verify_input.variant,
            entity_displays={
                side: EntityDisplay(
                    managers[side], alignment_state.get_kg_profile(side),
                    group_names_by_entity(search_verify_input.entity_memberships, side))
                for side in SIDES
            },
            know_before_use=know_before_use(self.config),
        )
        state = self.state
        state.presented = presented_entities(state.unit, state.variant)
        witnesses = witnesses_of(state.unit) if state.variant.show_signals else {side: [] for side in SIDES}
        for side in SIDES:
            display = state.entity_displays[side]
            display.prefetch(state.presented[side] + witnesses[side])
            self.known.update(witnesses[side])
            # what the model sees is known: the entities and the IRIs in their contexts
            for entity in state.presented[side]:
                self.known.add(entity)
                if entity in display.contexts_by_entity:
                    self.known.update(display.shown_iris(entity))
        unit_input = focused_input(state) if state.variant.presentation == "focused" else clusters_input(state)
        return unit_input

    def system_information(self) -> str:
        info = fill_function_name_placeholders(
            add_equivalence_condition(
                add_judge_common(load_prompt("search_verify_task.txt")), self.config
                ),
            SearchVerifyFunctionName
            )
        task_instructions = load_task_instructions(self.config)
        if task_instructions:
            info += "\n\n" + format_section(
                "Task-specific instructions", task_instructions
                )
        if self.state.variant.profiles:
            info += "\n\n" + format_display_content(describe_knowledge_graphs(
                self.state.kg_managers, {side: self.state.alignment_state.get_kg_profile(side) for side in SIDES}))
        return info

    def rules(self) -> list[str]:
        return [
            f"Use the exact IRIs of the entities, as shown, in {SearchVerifyFunctionName.SET_EQUIVALENCE}.",
            f"You have at most {self.config.max_steps} steps; one step is one response of yours, with all "
            f"tool calls in it. Call {SearchVerifyFunctionName.FINISH} well before the limit.",
        ]

    def function_definitions(self) -> list[dict]:
        return function_definitions(list(SearchVerifyFunctionName), list(self.state.kg_names.values()))

    def final_step_functions(self) -> list[dict] | None:
        # the last step can still set a last equivalence, and must finish
        return function_definitions(
            [SearchVerifyFunctionName.SET_EQUIVALENCE, SearchVerifyFunctionName.FINISH],
            list(self.state.kg_names.values()))

    def budget_message(self, steps_left: int, final: bool) -> str:
        if final:
            return (f"This is your last step. Set the equivalences you are sure of now and call {SearchVerifyFunctionName.FINISH}, with "
                    "the entities you could not decide on as unsure.")
        return f"You have {steps_left} steps left, including this one. Make sure to call finish before you run out."

    def call_function(self, fn_name: str, fn_args: dict, known: set[str], example_indices: dict | None) -> str:
        function: Callable | None = func_reg.handlers.get(fn_name)
        if function is None:
            raise FunctionCallException(
                f"Unknown function {fn_name}, use one of {[name.value for name in SearchVerifyFunctionName]}")
        return function(self.state, fn_args, known)

    def done(self, fn_name: str) -> bool:
        return fn_name == SearchVerifyFunctionName.FINISH and self.state.finished

    def output(self, messages: list[Message]) -> dict:
        state = self.state
        return SearchVerifyResult(
            equivalences=list(state.equivalences),
            unsure=state.unsure,
            finished=state.finished,
            rationale=state.rationale,
        ).model_dump(mode="json")
