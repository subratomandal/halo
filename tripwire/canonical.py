"""The type-exact canonical form both the visible runner and the grader compare answers through."""


def canonical_value(v):
    # A canonical, JSON-safe form, type-exact so an object that only claims equality never matches. No docstring:
    # its source is injected into the worker inside a triple-quoted string.
    t = type(v)
    if v is None or t in (bool, int, str):
        return [t.__name__, v]
    if t is float:
        return ["float", repr(v)]
    if t in (list, tuple):
        return ["seq", [canonical_value(x) for x in v]]
    if t is dict:
        return ["dict", sorted([canonical_value(k), canonical_value(x)] for k, x in v.items())]
    raise TypeError(f"unsupported answer type {t.__name__}")
