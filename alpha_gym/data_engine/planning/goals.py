"""Ground BDDL for private search. Three-valued planning never replaces a native success check."""

from __future__ import annotations

from collections import defaultdict
from itertools import chain

Atom = tuple[str, ...]
Expression = tuple
_CONNECTIVES = {"and", "or", "not", "exactly", "at_least"}


def object_groups(tokens):
    """Expand typed sequences such as 'a b - book c - shelf' without losing shared types."""
    groups = defaultdict(list)
    names: list[str] = []
    items = iter(tokens)
    for token in items:
        if token == "-":
            kind = next(items, None)
            if not kind or not names:
                raise ValueError("Malformed object type declaration")
            groups[kind].extend(names)
            names = []
        else:
            names.append(token)
    groups["object"].extend(names)
    # The native scope is keyed by object identity. Some upstream problems
    # declare a name twice, which must not satisfy an extra cardinality slot.
    return {k: list(dict.fromkeys(v)) for k, v in groups.items()}


def ground(problem, *, wildcards=None, max_nodes=100_000):
    """Resolve quantifiers against declared objects. Wildcards require a realized scene binding."""
    domains = object_groups(problem["objects"])
    budget = max_nodes

    def members(decl):
        variable, sep, sort = decl
        if sep != "-" or not variable.startswith("?") or sort not in domains:
            raise ValueError("Unbound quantifier domain")
        values: list[str] = []
        for obj in domains[sort]:
            if obj.endswith("_*"):
                realized = (wildcards or {}).get(obj)
                if (
                    not realized
                    or not isinstance(realized, (tuple, list))
                    or len(set(realized)) != len(realized)
                ):
                    raise ValueError(f"Scene binding required for {obj}")
                values.extend(realized)
            else:
                values.append(obj)
        if len(set(values)) != len(values):
            raise ValueError("Duplicate quantified object")
        return variable, values

    def visit(expr, bound):
        nonlocal budget
        budget -= 1
        if budget < 0:
            raise ValueError("Grounding budget exceeded")
        op, *args = expr
        op = op.lower()
        if op in {"and", "or", "not"}:
            if not args or (op == "not" and len(args) != 1):
                raise ValueError("Invalid connective arity")
            return (op, *(visit(part, bound) for part in args))
        if op == "imply":
            antecedent, consequent = args
            return ("or", ("not", visit(antecedent, bound)), visit(consequent, bound))
        if op in {"forall", "exists", "forn"}:
            variable, domain = members(args[-2])
            children = (visit(args[-1], {**bound, variable: obj}) for obj in domain)
            if op == "forn":
                return ("exactly", int(args[0][0]), *children)
            return ("and" if op == "forall" else "or", *children)
        if op == "forpairs":
            left, right, body = args
            first, objects = members(left)
            second, partners = members(right)
            # Match the pinned BDDL evaluator's row/column coverage test. It is
            # weaker than a bijection, and same-object assignments are omitted.
            matrix = [
                [visit(body, {**bound, first: a, second: b}) for b in partners if a != b] for a in objects
            ]
            if not matrix or not matrix[0]:
                raise ValueError("Empty pairing domain")
            threshold = min(len(matrix), len(matrix[0]))
            return (
                "and",
                ("at_least", threshold, *(("or", *row) for row in matrix)),
                ("at_least", threshold, *(("or", *col) for col in zip(*matrix, strict=True))),
            )
        if not all(isinstance(a, str) for a in args):
            raise ValueError(f"Unsupported compound predicate {op}")
        return (op, *(bound.get(v, v.removeprefix("?")) for v in args))

    return visit(problem["goal"], {})


def _children(expr):
    return expr[2:] if expr[0] in ("exactly", "at_least") else expr[1:]


def atoms(expression):
    """Unique dependencies in the order the goal mentions them."""
    if expression[0] not in _CONNECTIVES:
        return (expression,)
    return tuple(dict.fromkeys(chain.from_iterable(atoms(part) for part in _children(expression))))


def truth(expression, facts):
    """Unknown is None even under negation. Only explicit positive or negative observations count."""
    op = expression[0]
    if op not in _CONNECTIVES:
        state = facts.get(expression)
        if state is not None and type(state) is not bool:
            raise ValueError("A predicate must be true, false or unknown")
        return state
    values = [truth(part, facts) for part in _children(expression)]
    yes, unknown = values.count(True), values.count(None)
    if op == "not":
        return None if unknown else not values[0]
    threshold = {"or": 1, "and": len(values)}.get(op, expression[1] if len(expression) > 1 else 0)
    if yes + unknown < threshold or (op == "exactly" and yes > threshold):
        return False
    if op == "exactly" and unknown:
        return None
    return True if yes >= threshold else None


def needs(expression, facts, desired=True):
    """Candidates to refine or observe. Re-evaluate the original tree after each grounded operation."""
    if truth(expression, facts) is desired:
        return
    op = expression[0]
    if op not in _CONNECTIVES:
        yield expression, desired
        return
    if op == "not":
        yield from needs(expression[1], facts, not desired)
        return
    if op in ("exactly", "at_least"):
        count = sum(truth(c, facts) is True for c in expression[2:])
        if op == "exactly":
            if desired and count == expression[1]:
                for child in expression[2:]:
                    if truth(child, facts) is None:
                        yield from needs(child, facts, False)
                return
            desired = count < expression[1] if desired else count >= expression[1]
    for child in _children(expression):
        yield from needs(child, facts, desired)
