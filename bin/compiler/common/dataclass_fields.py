# ─────────────────────────────────────────────────────────────────────────────
# compiler/common/dataclass_fields.py — `dataclasses.fields` / `is_dataclass`, asked once per class
#
# The Data Science Group, LLC (c) 2026
# Designed and Authored by Brian Haughton
# SPDX-License-Identifier: MIT
#
# Module:   compiler.common.dataclass_fields
#
# The compiler's reflective walkers ask every node "are you a dataclass, and what are
# your fields?" — and the answer depends only on the node's CLASS. The stdlib answers
# afresh on every call: `fields()` re-filters the class's field table into a new
# tuple each time. Over one kernel build that was 103 million `is_dataclass` calls
# and 18 million `fields` calls, about a fifth of the build's CPU (2026-11-17,
# compiler-happy-path-performance-review.md, finding 3; experiment F2 measured the
# cache at 14% of a kernel build). These are the same two questions, answered once
# per class. Same arguments, same answers: a dataclass's fields are fixed when its
# class is defined.
# ─────────────────────────────────────────────────────────────────────────────
"""`fields_of` and `is_dataclass`, memoized per class. See module banner."""

from __future__ import annotations

import dataclasses

_FIELDS_BY_CLASS: "dict[type, tuple[dataclasses.Field, ...]]" = {}
_IS_DATACLASS_BY_CLASS: "dict[type, bool]" = {}


def fields_of(class_or_instance) -> "tuple[dataclasses.Field, ...]":
    """Does:    answers `dataclasses.fields(class_or_instance)`, computed once per class.
    When:    the compiler's reflective node walkers: evir/ir_walker, build_ir's
             drop_insertion and site_marks, verify's loan_flow and retention_flow, and
             analyzer passes such as control_flow_scope and usage_scan_diagnostics.
    Expects: class_or_instance: a dataclass class or an instance of one.
    Returns: the class's fields, as the stdlib returns them; the same tuple on every call
             for one class.
    Mutates: _FIELDS_BY_CLASS, on the first call for a class.
    Fails:   never.
    Errors:  the stdlib's TypeError for a non-dataclass, as `dataclasses.fields` raises it;
             nothing is cached then.
    """
    cls = class_or_instance if isinstance(class_or_instance, type) else type(class_or_instance)
    try:
        return _FIELDS_BY_CLASS[cls]
    except KeyError:
        answer = dataclasses.fields(cls)
        _FIELDS_BY_CLASS[cls] = answer
        return answer


def is_dataclass(value) -> bool:
    """Does:    answers `dataclasses.is_dataclass(value)`, computed once per class.
    When:    the compiler's reflective node walkers across analyze/, evir/ and verify/,
             before they read a node's fields.
    Expects: value: anything; a class or an instance.
    Returns: True for a dataclass instance AND for a dataclass class, exactly as the stdlib
             answers; False otherwise.
    Mutates: _IS_DATACLASS_BY_CLASS, on the first call for a class.
    Fails:   never.
    Errors:  never.
    """
    cls = value if isinstance(value, type) else type(value)
    try:
        return _IS_DATACLASS_BY_CLASS[cls]
    except KeyError:
        answer = dataclasses.is_dataclass(cls)
        _IS_DATACLASS_BY_CLASS[cls] = answer
        return answer
