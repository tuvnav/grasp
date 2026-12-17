"""
Data model of verification and certification: verdicts, judge variants, sampling plans and their results.
"""
from enum import StrEnum
from collections.abc import Iterable
from typing import Callable, Literal

from pydantic import BaseModel, ConfigDict

from grasp.tasks.om.data_models.alignment_state import AlignmentState
from grasp.tasks.om.data_models.candidates import RunEvidence
from grasp.tasks.om.data_models.profile import EntityMemberships, KgProfile
from grasp.tasks.om.foundation.types import IRI, EntityKey, EntityPairKey, Side


# all candidates the strategies found so far for an entity (side, IRI), best first
type CandidatesOf = Callable[[Side, IRI], list[IRI]]
# the same, in their global Pareto layers over the ranks in all runs, best first
type GetCandidateLayersOf = Callable[[Side, IRI], list[list[IRI]]]
# per candidate of an entity (side, IRI): what every run found for the pair
type GetCandidateSignalsOf = Callable[[Side, IRI], dict[IRI, list[RunEvidence]]]


class VerdictOption(StrEnum):
    ACCEPT = "accept"
    REJECT = "reject"
    UNSURE = "unsure"
    ERROR = "error"


class Verdict(BaseModel):
    source_iri: IRI
    target_iri: IRI
    verdict: VerdictOption
    rationale: str
    mappings: list[EntityPairKey] | None = None


class VerifyInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source_kg: str
    target_kg: str
    source_profile: KgProfile
    target_profile: KgProfile
    source_iri: IRI
    target_iri: IRI
    agentic: bool = False
    competitors: dict[Side, list[IRI]] = {}
    # show the profiles of both knowledge graphs before the entities
    profiles: bool = False
    # the groups of the shown entities; without them queried (to_task_input passes them as they are)
    entity_memberships: EntityMemberships | None = None


class JudgeMode(StrEnum):
    ONE_SHOT = "one_shot"  # A1: no KG functions, decision from the given context
    AGENTIC = "agentic"  # A2: KG functions within a small step budget
    ESCALATING = "escalating"  # A3: one-shot, agentic only if not accepted


class JudgeVariant(BaseModel):
    """How an anchor is judged (A1-A3, each optionally with competitors = A4)."""
    model_config = ConfigDict(extra="forbid")
    mode: JudgeMode = JudgeMode.ONE_SHOT
    competitors: bool = False
    # the judge sees the profiles of both knowledge graphs
    profiles: bool = False
    # step budget of the agentic mode
    max_steps: int = 8

    @property
    def name(self) -> str:
        return (self.mode.value + ("+competitors" if self.competitors else "")
                + ("+profiles" if self.profiles else ""))


class Judgment(Verdict):
    """
    A verdict with how it came about, one per judged anchor.
    """
    variant: str
    steps: int  # LLM responses, summed over an escalation
    elapsed: float  # seconds, summed over an escalation
    error: str | None = None  # the run failed; the verdict is then unsure
    # escalating mode: verdict of the one-shot run if the agentic run followed
    first_verdict: VerdictOption | None = None


class CertificationParams(BaseModel):
    """
    Two-point sampling plan per stratum (hypergeometric): the smallest c, and
    for it the smallest n, with P(<= c rejects | p_max) <= beta and
    P(<= c rejects | p_good) >= 1 - alpha. Provisional values, to be revisited.
    """
    model_config = ConfigDict(extra="forbid")
    p_good: float = 0.01
    p_max: float = 0.05
    alpha: float = 0.10
    beta: float = 0.05
    p_fn: float = 0.05
    p_fp: float = 0.05
    # how unsure verdicts count: as rejects (conservative) or not at all (the
    # judged anchor is then replaced by the next one of the sample order)
    unsure_as_reject: bool = False
    seed: int = 0
    stop_rule: Literal["fixed", "sequential"] = "fixed"


class StopDecision(StrEnum):
    """What a stop rule says after each counted verdict of a stratum."""
    ACCEPT_STRATUM = "accept_stratum"
    REJECT_STRATUM = "reject_stratum"
    CONTINUE = "continue"


# stop rule of one stratum: (counted verdicts, rejects among them) -> decision
type StopRule = Callable[[int, int], StopDecision]


class StratumDecisionType(StrEnum):
    ACCEPTED = "accepted"  # sample passed: all pairs certified except those judged not accept
    REJECTED = "rejected"  # stop rule rejected: only the pairs judged accept are kept
    INSPECTED = "inspected"  # no decision before the end: every pair judged individually


class StratumDecision(BaseModel):
    """
    The decision on one stratum and the numbers the stop rule decided on; the
    rule and its parameters are the same for all strata of a certification.
    """
    stratum: str
    size: int
    decision: StratumDecisionType
    counted: int  # verdicts counted by the stop rule (skipped unsure and errors not)
    rejects: int  # including unsure verdicts if they count as rejects


class StratumCertification(BaseModel):
    """
    The result of certifying one stratum.
    """
    decision: StratumDecision
    judgments: list[Judgment]  # in the order of judging
    # accepted pairs of a stratum, either all inspected
    # or only a sample for big strata
    certified_pairs: list[EntityPairKey]


class CertificationResult(BaseModel):
    source_kg: str
    target_kg: str
    variant: str
    params: CertificationParams
    strata: list[StratumCertification]


# --- judging of candidate lists ------------------------------------------------
# A judge gets a unit: one or two focus entities, each with its candidate list,
# and searches the KGs with all functions; it sets equivalences (also with
# entities outside the lists) and finishes. A unit judged before is not judged
# again (JudgedCandidates); of the others, every unit is judged, or with a stop
# rule (CandidateStopParams) those of a stratum until the rule stops it (no
# acceptance sampling: every judgment stands on its own).


class ListedCandidate(BaseModel):
    """
    A candidate of a focus entity's list, 
    with the evidence of every run that found it.
    """
    model_config = ConfigDict(extra="forbid", frozen=True)
    entity: IRI
    pareto_layer: int  # global pareto rank over all runs of all rounds
    signals: list[RunEvidence] = []


class FocusEntity(BaseModel):
    """
    An entity a judge has to find the partner(s) of, with its candidates.
    """
    model_config = ConfigDict(extra="forbid", frozen=True)
    side: Side
    entity: IRI
    # the cut Pareto list of the round in rank order, then every further
    # candidate found so far, best first; empty: a bare search
    candidates: list[ListedCandidate] = []

    @property
    def candidate_entities(self) -> list[IRI]:
        return [candidate.entity for candidate in self.candidates]


class JudgingUnit(BaseModel):
    """
    What one judge run is about: a single focus entity, or the two entities
    of a mutual pair (each the other's only best candidate).
    """
    model_config = ConfigDict(extra="forbid", frozen=True)
    focus: list[FocusEntity]

    @property
    def key(self) -> str:
        """Unique per unit, e.g. "source:s1|target:t1" for a mutual pair."""
        return "|".join(sorted(f"{Side(focus.side).value}:{focus.entity}" for focus in self.focus))

    @property
    def is_mutual(self) -> bool:
        return len(self.focus) == 2

    def is_focus(self, side: Side, entity: IRI) -> bool:
        return any(Side(focus.side) == Side(side) and focus.entity == entity for focus in self.focus)

    def touches_focus(self, source_entity: IRI, target_entity: IRI) -> bool:
        """The equivalence of the two entities gives a focus entity a partner."""
        return self.is_focus(Side.SOURCE, source_entity) or self.is_focus(Side.TARGET, target_entity)


class JudgedCandidates(BaseModel):
    """
    Per side and entity: the candidates a judge has judged with it, i.e.
    shown in its candidate list to a judge that finished without error, or
    judged as a pair and rejected (AlignmentLedger.get_judged_candidates).
    They stay in the candidate lists, but a unit none of whose focus
    entities has a candidate not judged with it is not judged again, and
    the candidate stage shows how many lists that concerns (the same rule,
    there applied to the round's cut lists, see
    evaluate_merged_candidates). In the
    pilots, the same lists judged again mostly gave the same judgment, and
    the partners set the second time were mostly wrong.
    """
    model_config = ConfigDict(extra="forbid")
    candidates_by_entity: dict[Side, dict[IRI, set[IRI]]] = {}

    def has_only_judged_candidates(self, side: Side, entity: IRI, candidates: Iterable[IRI]) -> bool:
        """The entity was judged before, with every one of these candidates."""
        judged = self.candidates_by_entity.get(Side(side), {}).get(entity)
        return judged is not None and all(candidate in judged for candidate in candidates)

    def is_judged_before(self, unit: JudgingUnit) -> bool:
        """No focus entity of the unit has a candidate that was not judged with it before."""
        return all(
            self.has_only_judged_candidates(focus.side, focus.entity, focus.candidate_entities)
            for focus in unit.focus
            )


class CandidateJudgeVariant(BaseModel):
    """How a unit is shown to the judge; the ablation settings."""
    model_config = ConfigDict(extra="forbid")
    # focused: the focus entities are named; clusters: the judge only sees two
    # clusters of similar entities (the orchestration still knows the focus)
    presentation: Literal["focused", "clusters"] = "focused"
    show_signals: bool = True      # the signals that ranked the candidates
    # pareto: the candidates in rank order; random: shuffled per unit (seeded by the unit)
    candidate_order: Literal["pareto", "random"] = "pareto"
    # the judge sees the profiles of both knowledge graphs
    profiles: bool = False
    max_steps: int = 20

    @property
    def name(self) -> str:
        return "+".join([
            self.presentation,
            "signals" if self.show_signals else "no_signals",
            "ranked" if self.candidate_order == "pareto" else "shuffled",
            *(["profiles"] if self.profiles else []),
            ])


class CandidateStopParams(BaseModel):
    """
    Stop rule of a stratum of candidate units (judged in seeded random order):
    after min_units judged units (finished without error), stop as soon as
    the apparent yield (units with a partner set for a focus entity / judged
    units) falls below max(2 p_fp, 1 / max_judge_calls_per_pair). 2 p_fp: the
    stratum's pairs are more likely wrong than right (p_fp: the share of units
    without a true partner for which the judge sets one anyway);
    1 / max_judge_calls_per_pair: a pair costs more judge calls than that.
    Derived and simulated in claude_scripts/simulate_stop_rule.py. In
    parallel, the rule sees the judgments in the drawn order; units started
    before the stop are judged but not used, so the result does not depend
    on the number of workers (handle_candidate_judging.StratumJudging).
    """
    model_config = ConfigDict(extra="forbid")
    min_units: int = 10
    p_fp: float = 0.06
    max_judge_calls_per_pair: int = 10
    seed: int = 0


class UnitJudgment(BaseModel):
    """The result of judging one unit."""
    model_config = ConfigDict(extra="forbid")
    unit: JudgingUnit
    stratum: str                           # evaluation, recall counts, provenance; not shown to the judge
    equivalences: list[EntityPairKey]    # all set, also outside the lists
    unsure_focus: list[EntityKey] = []     # focus entities marked unsure at finish
    finished: bool                         # the judge called finish
    rationale: str = ""
    variant: str
    steps: int
    elapsed: float
    error: str | None = None               # the run failed


class SearchVerifyInput(BaseModel):
    """The input of om-search-verify: the unit to judge, how it is shown, and
    the alignment state (the KGs' profiles, the decisions so far)."""
    model_config = ConfigDict(extra="forbid")
    alignment_state: AlignmentState
    unit: JudgingUnit
    variant: CandidateJudgeVariant = CandidateJudgeVariant()
    # the groups of the shown entities; without them queried (to_task_input passes them as they are)
    entity_memberships: EntityMemberships | None = None


class SearchVerifyResult(BaseModel):
    """The output of om-search-verify; the orchestration makes the UnitJudgment of it."""
    model_config = ConfigDict(extra="forbid")
    equivalences: list[EntityPairKey]  # set by the judge, also outside the lists
    unsure: list[EntityKey] = []         # entities the judge marked unsure at finish
    finished: bool                       # the judge called finish
    rationale: str = ""


# --- recall estimation ------------------------------------------------------------
# A stratified random sample of the source entities without a partner (and of
# those matched only by recall rounds, which stay in the population) is
# searched by the judge without candidate lists; the share with a partner found
# per stratum, weighted with the stratum sizes, estimates the missed
# equivalences.
# strata of this population outside excluded groups, assigned in this order
# (the loss by excluded groups is measured apart, in the evaluation)
RECALL_STRATA = ("neighbours", "rest")


class RecallParams(BaseModel):
    """Recall estimation and stop criterion. Provisional values."""
    model_config = ConfigDict(extra="forbid")
    sample_size: int = 200
    # sample shares of the strata in the first round (later: Neyman allocation
    # with the shares found in the round before)
    first_round_shares: dict[str, float] = {"neighbours": 0.5, "rest": 0.5}
    min_per_stratum: int = 10
    confidence: float = 0.95
    # stop: lower confidence bound of the recall reached ...
    target_recall: float = 0.9
    # ... or the estimated missed equivalences fell by less than this share
    # since the round before ...
    min_relative_improvement: float = 0.1
    # ... or this many candidate rounds are done
    max_rounds: int = 5
    seed: int = 0


class RecallStratumEstimate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    stratum: str
    size: int                 # source entities of the population in the stratum
    judged: int               # sampled, without an error
    found: int                # of them, with a partner found, unsure or unfinished
    unfinished: int = 0       # of the found: the judge did not finish (counted as missed)
    estimated_missed: float   # size * found / judged
    missed_upper: float       # with the upper confidence bound of the share


class RecallEstimate(BaseModel):
    """
    The recall of a round, relative to the judge: accepted / (accepted +
    missed), with a lower bound from the upper bounds of the missed ones.
    The finds of earlier recall rounds are in accepted and stay in the
    population: the missed ones are then too high by at most their number
    (conservative).
    """
    model_config = ConfigDict(extra="forbid")
    round: int
    accepted: int
    strata: list[RecallStratumEstimate]
    estimated_missed: float
    missed_upper: float
    recall: float
    recall_lower: float
    confidence: float
