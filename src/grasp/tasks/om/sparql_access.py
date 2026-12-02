"""
Layer 2: generic SPARQL access (execution, VALUES, query building, lookups),
without domain logic.

Variable convention of all queries and patterns: ?s is the entity a query is
about (also where the entity is the object of a triple, e.g. incoming edges
?o ?p ?s), ?o its value, ?p the predicate between them. Any further entity gets
a speaking name (e.g. ?linked, ?usage_subject).
"""

from collections import Counter, defaultdict
import json
import re
import hashlib
from dataclasses import dataclass
from typing import Iterable, Iterator, Sequence

from grasp.manager import KgManager
from grasp.sparql.types import AskResult, SelectResult, Binding
from grasp.sparql.utils import prepare_identifier_for_sparql
from grasp.utils import FunctionCallException
from grasp.build.data import stream_json
from grasp.sparql.utils import READ_TIMEOUT, execute

from grasp.tasks.om.foundation.types import IRI, BindingType, BlankNodeTree


# IRIs per VALUES block in batch queries (blocks above MAX_INLINE_VALUES go
# in as placeholders after the prefix fixing, see as_batched_values_blocks)
BATCH_SIZE = 5000
# VALUES blocks with more IRIs are put into
# a query after its prefixes are fixed
MAX_INLINE_VALUES = 100
VALUES_PLACEHOLDER_IRI = "urn:grasp-values:"
VALUES_PLACEHOLDER_INDEX: dict[str, str] = {}
PREFIX_RE = re.compile(
    r"^\s*PREFIX\s+([^:\s]*):\s*<([^>]*)>\s*$", re.IGNORECASE
    )
IRI_REFERENCE = re.compile(r"<[^\s<>\"{}|^`\\]*>")
# characters not allowed in a SPARQL IRI reference
INVALID_IRI_CHARACTERS = re.compile(r'[\s<>"{}|^`\\]')
# statistics queries of the profile may take longer than a query of the model
STATS_TIMEOUT = (6, 120)


def split_prologue(
        manager: KgManager, sparql: str
        ) -> tuple[dict[str, str], str]:
    """
    Normalizes the prefixes of a query and splits it into (prefixes, body).
    """
    lines = manager.fix_prefixes(sparql).splitlines()
    prefixes = {}
    while lines and (m := PREFIX_RE.match(lines[0])):
        prefixes[m.group(1)] = m.group(2)
        lines.pop(0)
    return prefixes, "\n".join(lines)


def closing_brace(text: str, start: int) -> int | None:
    """
    Index of the brace closing the one at start; braces in strings and
    IRIs do not count.
    """
    depth, quote, i = 0, None, start
    while i < len(text):
        c = text[i]
        if quote:
            if c == "\\":
                i += 1
            elif c == quote:
                quote = None
        elif c in "\"'":
            quote = c
        elif c == "<" and (m := IRI_REFERENCE.match(text, i)):
            i = m.end() - 1
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return None


def extract_union_alternatives(pattern: str) -> list[str]:
    """
    The alternatives of a pattern of the form { A } UNION { B } ...; the
    pattern itself if it is not of this form.
    """
    text, parts, i = pattern.strip(), [], 0
    while True:
        if not text.startswith("{", i) or (end := closing_brace(text, i)) is None:
            return [pattern]
        parts.append(text[i + 1:end].strip())
        i = len(text) - len(text[end + 1:].lstrip())
        if i == len(text):
            return parts if len(parts) > 1 else [pattern]
        if not text.startswith("UNION", i):
            return [pattern]
        i = len(text) - len(text[i + len("UNION"):].lstrip())


def union_of(alternatives: Sequence[str]) -> str:
    """
    Returns a group pattern of alternatives: the pattern itself if only one.
    """
    return (
        alternatives[0] if len(alternatives) == 1
        else " UNION ".join(f"{{ {a} }}" for a in alternatives)
    )


def sparql_filter_by_space(space: Iterable[str]) -> str:
    space = tuple(space)
    if not space:
        return ""
    return "FILTER(" + " || ".join(
        f'STRSTARTS(STR(?s), "{name_space}")'
        for name_space in space
        ) + ")"


def make_sparql_prologue(prefixes: dict[str, str]) -> str:
    return "\n".join(
        f"PREFIX {short}: <{long}>" for short, long in prefixes.items()
        )


# escapes of a SPARQL string literal (ECHAR); the backslash first
LITERAL_ESCAPES = {"\\": "\\\\", '"': '\\"', "\n": "\\n", "\r": "\\r", "\t": "\\t"}


def sparql_literal(text: str) -> str:
    """A SPARQL string literal of the text, with quotes, backslashes and line breaks escaped."""
    for character, escape in LITERAL_ESCAPES.items():
        text = text.replace(character, escape)
    return '"' + text + '"'


def values_clause(var: str, iris: Iterable[str]) -> str:
    """
    VALUES ?var { <iri> ... }; a large one as a placeholder IRI that
    prepare_query replaces by the IRIs.
    """
    terms = " ".join(f"<{iri}>" for iri in iris)
    if terms.count("<") <= MAX_INLINE_VALUES:
        return f"VALUES ?{var} {{ {terms} }}"
    return f"VALUES ?{var} {{ {replace_values_by_placeholder(terms)} }}"


def replace_values_by_placeholder(terms: str) -> str:
    key = f"{VALUES_PLACEHOLDER_IRI}{hashlib.sha1(terms.encode()).hexdigest()}"
    VALUES_PLACEHOLDER_INDEX[key] = terms
    return f"<{key}>"


def expand_values_blocks(sparql: str) -> str:
    if VALUES_PLACEHOLDER_IRI not in sparql:
        return sparql
    return re.sub(
        rf"<({re.escape(VALUES_PLACEHOLDER_IRI)}[0-9a-f]+)>",
        lambda match: VALUES_PLACEHOLDER_INDEX[match.group(1)], sparql)


def as_batched_values_blocks(iris: Iterable[IRI]) -> Iterable[str]:
    """
    The IRIs as VALUES contents (<a> <b> ...) in blocks of BATCH_SIZE; IRIs
    that cannot be written in SPARQL (INVALID_IRI_CHARACTERS) are left out. A
    block of more than MAX_INLINE_VALUES IRIs is a placeholder that
    prepare_query replaces by the IRIs (as in values_clause).
    """
    iris = sorted({iri for iri in iris if not INVALID_IRI_CHARACTERS.search(iri)})
    for start in range(0, len(iris), BATCH_SIZE):
        block = iris[start:start + BATCH_SIZE]
        terms = " ".join(f"<{iri}>" for iri in block)
        yield terms if len(block) <= MAX_INLINE_VALUES else replace_values_by_placeholder(terms)


def prepare_query(manager: KgManager, sparql: str) -> str:
    """
    The query with fixed prefixes. Large VALUES blocks (placeholders of
    values_clause and as_batched_values_blocks) are put in only afterwards:
    the prefix fixing parses the query, and a parse of thousands of VALUES
    entries exceeds Python's recursion limit.
    """
    return expand_values_blocks(manager.fix_prefixes(sparql))


def stream_rows(manager: KgManager, sparql: str) -> Iterator[dict]:
    """
    The rows of a SELECT query, streamed (for large results). A failure is a
    ValueError with the message for the LLM (query_failure_message); the
    server's errors arrive as ValueError or RuntimeError.
    """
    try:
        yield from stream_json(
            manager.endpoint, prepare_query(manager, sparql),
            manager.params, manager.headers, manager.auth
        )
    except (ValueError, RuntimeError) as error:
        raise ValueError(query_failure_message(error)) from error


def select_rows(
        manager: KgManager, sparql: str, read_timeout: float = READ_TIMEOUT
        ) -> list[dict[str, Binding]]:
    """
    Rows of a SELECT query as variable -> binding (unbound variables are missing).
    """
    result = execute(
        prepare_query(manager, sparql),
        manager.endpoint,
        STATS_TIMEOUT,
        read_timeout,
        0,
        manager.headers, manager.params, None, manager.auth)
    if not isinstance(result, SelectResult):
        return []
    return [dict(row) for row in result.rows()]


def retrieve_values(
        manager: KgManager,
        entities: Iterable[IRI],
        branches: Sequence[str],
        literals_only: bool = True
        ) -> dict[IRI, list[Binding]]:
    """
    ?o per entity (?s) of the alternatives of a pattern (e.g. the
    sparql_branches of a PredicatePattern): one query per alternative and per
    block of entities, the alternative in the block of VALUES ?s (an
    alternative may need ?s bound, e.g. BIND(... STR(?s) ...)). Entities
    without a value are missing.
    """
    values: dict[IRI, list[Binding]] = defaultdict(list)
    literal_filter = "FILTER(isLiteral(?o))" if literals_only else ""
    for branch in branches:
        for block in as_batched_values_blocks(entities):
            sparql = f"SELECT ?s ?o WHERE {{ VALUES ?s {{ {block} }} {branch} {literal_filter} }}"
            for row in select_rows(manager, sparql):
                if "s" in row and "o" in row:
                    values[IRI(row["s"].value)].append(row["o"])
    return values


def count_entities_by_key(
        manager: KgManager, entities: Iterable[IRI], pattern: str, key: str
        ) -> Counter[str]:
    """
    Value of ?{key} -> entities (?s) with a match of the pattern binding it
    (e.g. pattern "?s ?p ?o", key "p": entities per predicate). One query per
    block of entities, the pattern in the block of VALUES ?s; the blocks are
    disjoint, so their counts add up.
    """
    counts: Counter[str] = Counter()
    for block in as_batched_values_blocks(entities):
        sparql = (
            f"SELECT ?{key} (COUNT(DISTINCT ?s) AS ?n) WHERE {{ VALUES ?s {{ {block} }} {pattern} }} "
            f"GROUP BY ?{key}"
            )
        for row in select_rows(manager, sparql):
            if key in row and "n" in row:
                counts[row[key].value] += int(row["n"].value)
    return counts


def entity_exists_in_kg(manager: KgManager, iri: str) -> bool:
    # subject and object position cover classes/instances; predicate position
    # is needed too since a property may appear only there (e.g. used in
    # triples without a separate rdf:type owl:ObjectProperty/DatatypeProperty
    # declaration triple of its own)
    wrapped = prepare_identifier_for_sparql(iri, manager.iri_literal_parser)
    sparql = (
        f"ASK {{ {{ {wrapped} ?p ?o }} UNION {{ ?s ?p {wrapped} }} "
        f"UNION {{ ?s {wrapped} ?o }} }}"
    )
    result = manager.execute_sparql(sparql)
    assert isinstance(result, AskResult)
    return result.boolean


def ensure_known(manager: KgManager, iri: str, known: set[str]) -> None:
    """
    Fast path: skip the SPARQL round-trip if the IRI was already surfaced by
    an earlier function call result during this conversation. Otherwise fall
    back to an actual live existence check against the KG, and only report
    the IRI as invalid to the LLM once that check has genuinely failed.
    """
    if iri in known:
        return

    if entity_exists_in_kg(manager, iri):
        known.add(iri)
        return

    raise FunctionCallException(
        f"The entity {iri} does not seem to exist in the knowledge graph. "
        "Double check the IRI."
    )


def retrieve_blank_nodes(
        manager: KgManager, entity: IRI, max_depth: int
        ) -> BlankNodeTree:
    """
    The blank nodes below the entity with their edges, level by level: the query
    for depth d is a chain from the entity whose every link is a blank node.
    A property path would also walk through named entities into their blank nodes.
    """
    tree: BlankNodeTree = {}
    start = prepare_identifier_for_sparql(entity, manager.iri_literal_parser)
    for depth in range(1, max_depth + 1):
        chain = f"{start} ?p0 ?b0 . FILTER(isBlank(?b0)) " + " ".join(
            f"?b{i - 1} ?p{i} ?b{i} . FILTER(isBlank(?b{i}))" for i in range(1, depth)
        )
        last = f"b{depth - 1}"
        rows = select_rows(manager, f"SELECT DISTINCT ?{last} ?p ?o WHERE {{ {chain} ?{last} ?p ?o }}")
        new_edges = False
        for row in rows:
            edge = (IRI(row["p"].value), row["o"])
            edges = tree.setdefault(row[last].value, [])
            if edge not in edges:
                edges.append(edge)
                new_edges = True
        if not new_edges or not any(row["o"].typ == BindingType.BNODE for row in rows):
            break
    return tree


@dataclass(frozen=True)
class ValueGroup:
    total_count: int  # all values in the KG
    # all values, or the first <sample_size> values for hubs (ORDER BY ?o)
    values: list[Binding]


def retrieve_value_groups(
        manager: KgManager,
        entities: Iterable[IRI],
        predicate_branches: list[str],
        sample_size: int,
        left_out_values: dict[IRI, set[Binding]] | None = None,
        # entity ->
        #   role name or predicate IRI ->
        #       value sample + total values count;
        # entities without any value are missing
        ) -> dict[IRI, dict[str, ValueGroup]]:
    """
    The values of the entities, grouped by ?predicate_ref, with the number of
    all distinct values and at most sample_size of them (sorted).
    predicate_branches: SPARQL patterns over ?s (the entity), ?predicate_ref
    (a role name bound by BIND, or the predicate IRI) and ?o (the value).
    Each is queried on its own, in the block of VALUES ?s, so that a branch
    that needs ?s bound (BIND(... STR(?s) ...)) sees it. All values are
    retrieved: the count is exact also over several branches of one group.
    left_out_values: values of an entity that are neither counted nor shown
    (e.g. the noise of the profile).
    """
    left_out_values = left_out_values or {}
    values_by_group: dict[tuple[IRI, str], set[Binding]] = defaultdict(set)
    for branch in predicate_branches:
        for entities_block in as_batched_values_blocks(entities):
            query = ("SELECT ?s ?predicate_ref ?o WHERE { VALUES ?s"
                     f"{{ {entities_block} }} {branch} }}")
            for row in select_rows(manager, query):
                if "predicate_ref" in row and "o" in row \
                        and row["o"] not in left_out_values.get(IRI(row["s"].value), set()):
                    values_by_group[
                        (IRI(row["s"].value), row["predicate_ref"].value)
                        ].add(row["o"])
    value_groups: dict[IRI, dict[str, ValueGroup]] = {}
    for (entity, predicate_ref), values in values_by_group.items():
        sorted_values = sorted(
            values, key=lambda value: (value.value, value.typ, value.lang or "")
            )
        value_groups.setdefault(entity, {})[predicate_ref] = ValueGroup(
            len(values), sorted_values[:sample_size]
            )

    return value_groups


def query_failure_message(
        error: Exception, llm_written_patterns: Sequence[str] = ()
        ) -> str:
    """
    The reason of a failed query for the LLM: QLever's "exception" text if the
    error carries its JSON body, else the first line; without positions, which
    refer to the whole built query.
    """
    error_text = str(error)
    exception = re.search(r'"exception":\s*"((?:[^"\\]|\\.)*)"', error_text)
    reason = json.loads(f'"{exception.group(1)}"') if exception else error_text.splitlines()[0]
    reason = re.sub(r"\s*at position \d+", "", reason)
    message = f"The SPARQL query failed: {reason}"
    if llm_written_patterns:
        message += (
            " Your pattern (built into a larger query): "
            + " | ".join(llm_written_patterns)
            )
    return message
