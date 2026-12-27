r"""Base protocols and ordering utilities for domain definitions."""

__all__ = [
    "Domain",
    "is_domain",
    "DomainLike",
    "DomainMapping",
    "Indeterminate",
    "Join",
    "Meet",
    "PosetEnum",
    "ScalarDomain",
    "VectorDomain",
    "MatrixDomain",
    "TensorDomain",
    "Tolerance",
]

from abc import abstractmethod
from collections.abc import (
    Collection,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
    Set as AbstractSet,
)
from dataclasses import dataclass
from enum import Enum, EnumType
from functools import cache
from types import NotImplementedType
from typing import (
    Any,
    ClassVar,
    Final,
    NamedTuple,
    Protocol,
    Self,
    TypeIs,
    _ProtocolMeta,
    final,
    get_protocol_members,
)

import torch
from torch import Tensor


@dataclass(frozen=True)
class Indeterminate:
    r"""Placeholder for an order statement whose truth cannot be decided."""

    left: object
    op: str
    right: object

    def __str__(self) -> str:
        return f"{self.left!s} {self.op} {self.right!s}"

    def __bool__(self) -> bool:
        raise TypeError(f"Truth of order statement {self!s} could not be determined.")


class DomainLike(Protocol):
    r"""Protocol for domain membership checks and order comparisons."""

    @abstractmethod
    def check(self, value: Tensor, /) -> Tensor:
        r"""Check domain membership for each item in a batch."""
        raise NotImplementedError

    def __contains__(self, item: Tensor, /) -> bool:
        return bool(self.check(item).item())

    def __le__(self, other: Any, /) -> bool | Indeterminate:
        return NotImplemented

    def __lt__(self, other: Any, /) -> bool | Indeterminate:
        return NotImplemented

    def __gt__(self, other: Any, /) -> bool | Indeterminate:
        return NotImplemented

    def __ge__(self, other: Any, /) -> bool | Indeterminate:
        return NotImplemented


class Domain(DomainLike, Protocol):
    r"""Base protocol for domain definitions."""

    @property
    @abstractmethod
    def shape(self) -> tuple[int, ...] | None:
        r"""Shape of a single element, or `None` if it is not fixed."""
        raise NotImplementedError

    def __and__(self, other: Any, /) -> Domain:
        return Meet({self, other})

    def __or__(self, other: Any, /) -> Domain:
        return Join({self, other})


def is_domain(arg: object, /) -> TypeIs[Domain]:
    r"""Check whether the type of the argument has all members of `Domain`.

    Replaces `isinstance(arg, Domain)`, since the domain protocols are not runtime
    checkable: `isinstance` cannot tell apart, for example, meets of vector domains
    and meets of matrix domains.
    """
    return all(hasattr(type(arg), name) for name in get_protocol_members(Domain))


class SymbolicDomain(Domain, Protocol):
    r"""Base protocol for domains whose meets and joins are formal expressions.

    Domains that compute them instead, such as `RealDomain`, do not use this protocol.
    """

    def __and__[D: DomainLike](self, other: D | Meet[D], /) -> Meet[Self | D]:
        return Meet({self, other})

    def __or__[D: DomainLike](self, other: D | Join[D], /) -> Join[Self | D]:
        return Join({self, other})


class _HasShape[S](DomainLike, Protocol):
    @property
    def shape(self) -> S: ...


def _meet_element(objs: Iterable[object], name: str) -> Any:
    r"""Return the value shared by all factors that specify one, else `None`."""
    vals = {getattr(obj, name) for obj in objs} - {None}
    if len(vals) > 1:
        raise ValueError(
            f"Expected all {name!r} values to be the same, but got {vals!r}."
        )
    return next(iter(vals), None)


def _join_element(objs: Iterable[object], name: str) -> Any:
    r"""Return the value if all members specify the same one, else `None`."""
    vals = {getattr(obj, name) for obj in objs}
    return vals.pop() if len(vals) == 1 else None


def _gt(a, b, /) -> bool | Indeterminate | NotImplementedType:
    try:
        result = a > b
    except TypeError:
        return NotImplemented
    assert _is_valid(result)
    return result


def _lt(a, b, /) -> bool | Indeterminate | NotImplementedType:
    try:
        result = a < b
    except TypeError:
        return NotImplemented
    assert _is_valid(result)
    return result


def _ge(a, b, /) -> bool | Indeterminate | NotImplementedType:
    try:
        result = a >= b
    except TypeError:
        return NotImplemented
    assert _is_valid(result)
    return result


def _le(a, b, /) -> bool | Indeterminate | NotImplementedType:
    try:
        result = a <= b
    except TypeError:
        return NotImplemented
    assert _is_valid(result)
    return result


def _all_true(
    results: Iterable[object],
    /,
    *,
    otherwise: Indeterminate,
) -> bool | Indeterminate:
    r"""Conjunction in three-valued logic, independent of the order of the results.

    A single `False` decides the conjunction, even if other results are undecided.
    """
    result: bool | Indeterminate = True
    for value in results:
        if value is False:
            return False
        if value is not True:
            result = otherwise
    return result


def _equivalent_nodes[T](supertypes: Mapping[T, AbstractSet[T]], /) -> dict[T, set[T]]:
    r"""Return the nodes that are supertypes of each other, given all supertypes."""
    return {
        node: equivalent
        for node, targets in supertypes.items()
        if (
            equivalent := {
                other
                for other in targets
                if other is not node and node in supertypes[other]
            }
        )
    }


@dataclass(frozen=True)
class Meet[D: DomainLike](Domain):
    r"""Formal meet expression for the generated lattice.

    When the exact meet is named in the base poset via `KNOWN_MEETS`, order
    comparisons reduce to that node. Otherwise, comparisons use structural meet
    rules only, which keeps results stable when new nodes are added to the
    base poset.
    """

    factors: Final[frozenset[D]]

    def __init__(self, args: Iterable[D | Meet[D]] = (), /) -> None:
        nodes: set[D] = set()
        for arg in args:
            match arg:
                case Meet():
                    nodes.update(arg)  # pyright: ignore[reportArgumentType]
                case _:
                    nodes.add(arg)

        object.__setattr__(self, "factors", frozenset(nodes))

    @property
    def shape[S: tuple[int, ...] | None](self: Meet[_HasShape[S]]) -> S:
        return _meet_element(self, "shape")

    def check(self, item: Tensor, /) -> Tensor:
        result = None
        for factor in self:
            factor_result = factor.check(item)
            result = factor_result if result is None else result & factor_result
        return (
            result
            if result is not None
            else item.new_full((), fill_value=True, dtype=torch.bool)
        )

    def __len__(self) -> int:
        return len(self.factors)

    def __iter__(self) -> Iterator[D]:
        return iter(self.factors)

    # @overload
    # def __and__(self, other: Join[DomainLike], /) -> Meet[DomainLike]: ...
    # @overload
    # def __and__[S: DomainLike](self: Meet[S], other: S | Meet[S], /) -> Meet[S]: ...
    def __and__(self, other: DomainLike, /) -> Meet:
        match other:
            # express in CNF (conjunctive normal form)
            case Join():
                # (A₁ ∧ … ∧ Aₙ) ∧ (B₁ ∨ … ∨ Bₙ)
                # ≡ A₁ ∧ … ∧ Aₙ ∧ (B₁ ∨ … ∨ Bₙ)
                return Meet({*self, other})
            case Meet():
                # (A₁ ∧ … ∧ Aₙ) ∧ (B₁ ∧ … ∧ Bₙ)
                # ≡ (A₁ ∧ … ∧ Aₙ ∧ B₁ ∧ … ∧ Bₙ)
                return Meet({*self, *other})
            case _:
                # (A₁ ∧ … ∧ Aₙ) ∧ B ≡ (A₁ ∧ … ∧ Aₙ ∧ B)
                return Meet({*self, other})

    def __or__(self, other: DomainLike, /) -> Join:
        match other:
            # express in DNF (disjunctive normal form)
            case Meet():
                # (A₁ ∧ … ∧ Aₙ) ∨ (B₁ ∧ … ∧ Bₘ)
                # is already in DNF as two conjunctive clauses.
                return Join({self, other})
            case Join():
                # (A₁ ∧ … ∧ Aₙ) ∨ (B₁ ∨ … ∨ Bₘ)
                # ≡ (A₁ ∧ … ∧ Aₙ) ∨ B₁ ∨ … ∨ Bₘ
                return Join({self, *other})
            case _:
                # (A₁ ∧ … ∧ Aₙ) ∨ B
                # is already in DNF as a conjunctive clause and a singleton term.
                return Join({self, other})

    def __le__(self, other: object, /) -> bool | Indeterminate:
        # (A₁ ∧ … ∧ Aₙ) ≤ B ⇐ Aᵢ ≤ B for some i (sufficient condition)
        if any(_le(member, other) is True for member in self):
            return True
        return NotImplemented

    def __lt__(self, other: object, /) -> bool | Indeterminate:
        # (A₁ ∧ … ∧ Aₙ) < B ⇐ Aᵢ < B for some i (sufficient condition)
        if any(_lt(member, other) is True for member in self):
            return True
        return self <= other and not self >= other

    def __ge__(self, other: object, /) -> bool | Indeterminate:
        # B ≤ (A₁ ∧ … ∧ Aₙ) ⟺ B ≤ A₁ and … and B ≤ Aₙ
        return _all_true(
            (_le(other, factor) for factor in self),
            otherwise=Indeterminate(other, "<=", self),
        )

    def __gt__(self, other: object, /) -> bool | Indeterminate:
        # NOTE: `!=` is structural, but A ∧ B ≡ A whenever A ≤ B.
        return self >= other and not self <= other


@dataclass(frozen=True)
class Join[D: DomainLike](Domain):
    r"""Formal join expression for the generated lattice.

    Order comparisons use structural join rules only. This keeps results stable
    when new nodes are added to the base poset.
    """

    members: Final[frozenset[D]]

    def __init__(self, args: Iterable[D | Join[D]] = (), /) -> None:
        nodes: set[D] = set()
        for arg in args:
            match arg:
                case Join():
                    nodes.update(arg)  # pyright: ignore[reportArgumentType]
                case _:
                    nodes.add(arg)

        object.__setattr__(self, "members", frozenset(nodes))

    @property
    def shape[S: tuple[int, ...] | None](self: Join[_HasShape[S]]) -> S:
        return _join_element(self, "shape")

    def check(self, item: Tensor, /) -> Tensor:
        result = None
        for member in self:
            member_result = member.check(item)
            result = member_result if result is None else result | member_result
        return (
            result
            if result is not None
            else item.new_full((), fill_value=False, dtype=torch.bool)
        )

    def __len__(self) -> int:
        return len(self.members)

    def __iter__(self) -> Iterator[D]:
        return iter(self.members)

    def __and__(self, other: DomainLike, /) -> Meet:
        match other:
            # express in CNF (conjunctive normal form)
            case Meet():
                # (A₁ ∨ … ∨ Aₙ) ∧ (B₁ ∧ … ∧ Bₙ)
                # ≡ (A₁ ∨ … ∨ Aₙ) ∧ B₁ ∧ … ∧ Bₙ
                return Meet({self, *other})
            case Join():
                # (A₁ ∨ … ∨ Aₙ) ∧ (B₁ ∨ … ∨ Bₙ)
                # is already in CNF as two disjunctive clauses.
                return Meet({self, other})
            case _:
                # (A₁ ∨ … ∨ Aₙ) ∧ B
                # ≡ (A₁ ∨ … ∨ Aₙ) ∧ B
                return Meet({self, other})

    # @overload
    # def __or__(self, other: Meet[DomainLike], /) -> Join[DomainLike]: ...
    # @overload
    # def __or__[S: DomainLike](self: Join[S], other: S | Join[S], /) -> Join[S]: ...
    def __or__(self, other: DomainLike, /) -> Join:
        match other:
            # express in DNF (disjunctive normal form)
            case Join():
                # (A₁ ∨ … ∨ Aₙ) ∨ (B₁ ∨ … ∨ Bₙ)
                # ≡ (A₁ ∨ … ∨ Aₙ ∨ B₁ ∨ … ∨ Bₙ)
                return Join({*self, *other})
            case Meet():
                # (A₁ ∨ … ∨ Aₙ) ∨ (B₁ ∧ … ∧ Bₘ)
                # is already in DNF as singleton disjuncts and one conjunctive clause.
                return Join({*self, other})
            case _:
                # (A₁ ∨ … ∨ Aₙ) ∨ B ≡ (A₁ ∨ … ∨ Aₙ ∨ B)
                return Join({*self, other})

    def __le__(self, other: object, /) -> bool | Indeterminate:
        # (A₁ ∨ … ∨ Aₙ) ≤ B ⟺ A₁ ≤ B ∧ … ∧ Aₙ ≤ B
        return _all_true(
            (_le(member, other) for member in self),
            otherwise=Indeterminate(self, "<=", other),
        )

    def __lt__(self, other: object, /) -> bool | Indeterminate:
        # NOTE: `!=` is structural, but A ∨ B ≡ B whenever A ≤ B.
        return self <= other and not self >= other

    def __ge__(self, other: object, /) -> bool | Indeterminate:
        # B ≤ (A₁ ∨ … ∨ Aₙ) ⇐ B ≤ Aᵢ for some i (sufficient condition)
        if any(_ge(member, other) is True for member in self):
            return True
        # Deliberately not dual to `Meet.__le__`, which returns `NotImplemented`:
        # `meet <= join` is reflected to this method, so it must decide the result.
        # Joins are excluded, since `other.__le__(self)` can decide those exactly.
        if is_domain(other) and not isinstance(other, Join):
            return Indeterminate(other, "<=", self)
        return NotImplemented

    def __gt__(self, other: object, /) -> bool | Indeterminate:
        # B < (A₁ ∨ … ∨ Aₙ) ⇐ B < Aᵢ for some i (sufficient condition)
        if any(_gt(member, other) is True for member in self):
            return True
        return self >= other and not self <= other


@dataclass(frozen=True)
class DomainMapping[D: Domain](Mapping[D, D]):
    r"""Immutable monotone mapping between domains.

    Lookups first try the exact key. If the key is absent, the mapping falls
    back to the unique least stored upper bound of the requested key. Undecided
    comparisons count as unordered.
    """

    domains: Final[Mapping[D, D]]

    def __init__(self, domains: Mapping[D, D], /) -> None:
        backend = dict(domains)
        self._validate(backend)
        object.__setattr__(self, "domains", frozendict(backend))

    def __len__(self) -> int:
        return len(self.domains)

    def __iter__(self) -> Iterator[D]:
        return iter(self.domains)

    @staticmethod
    def _validate(domains: Mapping[D, D], /) -> None:
        items = tuple(domains.items())
        for domain, codomain in items:
            if type(domain) is not type(codomain):
                raise TypeError(
                    "Expected domain and codomain to have the same type, got "
                    f"{type(domain)!r} and {type(codomain)!r}."
                )

        for left_domain, left_codomain in items:
            for right_domain, right_codomain in items:
                if (left_domain <= right_domain) is True and (
                    left_codomain <= right_codomain
                ) is not True:
                    raise ValueError(
                        "Expected a monotone domain mapping, but "
                        f"{left_domain!r} <= {right_domain!r} while "
                        f"{left_codomain!r} ≰ {right_codomain!r}."
                    )

    def __getitem__(self, key: D, /) -> D | Join:  # type: ignore
        if key in self.domains:
            return self.domains[key]

        upper_bounds = {
            candidate for candidate in self.domains if (key <= candidate) is True
        }
        if not upper_bounds:
            raise KeyError(key)

        least_upper_bounds = {
            candidate
            for candidate in upper_bounds
            if all(
                other == candidate or (other <= candidate) is not True
                for other in upper_bounds
            )
        }
        if not least_upper_bounds:
            raise KeyError(key)
        if len(least_upper_bounds) != 1:
            return Join(self.domains[candidate] for candidate in least_upper_bounds)

        lub = next(iter(least_upper_bounds))
        return self.domains[lub]


def _is_valid(result) -> bool:
    return (
        result is NotImplemented
        or result is True
        or result is False
        or isinstance(result, Indeterminate)
    )


class _PosetType(_ProtocolMeta, EnumType):
    # HACK: https://github.com/python/cpython/issues/149828

    @property
    def _is_protocol(cls) -> bool:
        return False

    @_is_protocol.setter
    def _is_protocol(cls, value: bool, /) -> None:
        pass


class DomainEnum(Domain, Enum, metaclass=_PosetType):
    r"""Base class for enumerations of domains."""

    def __str__(self) -> str:
        return str(self.value)


class PosetEnum(SymbolicDomain, DomainEnum):
    r"""Mixin implementing a partial order from immediate-superset edges.

    Comparisons are three-valued, since the declarations need not be complete. They
    return `True` if the statement follows from the declarations, `False` if it
    contradicts them, and `Indeterminate` otherwise. Using an `Indeterminate` as a
    condition raises a `TypeError`. Write `(a <= b) is True` to test whether the
    statement is known to hold.
    """

    # TODO: return type should be Collection[Self | Meet[Self] & Self], requiring Intersection
    KNOWN_SUPERTYPES: ClassVar[Mapping[Self, Collection[Self | Meet[Self]]]]
    r"""Declared immediate supertypes of each domain."""
    KNOWN_SUBTYPES: ClassVar[Mapping[Self, Collection[Self | Meet[Self]]]]
    r"""Declared subtypes and meet-based subtype implications."""
    KNOWN_MEETS: ClassVar[Sequence[tuple[Self, Self | Meet[Self]]]]
    r"""Named meets $m = a₁ ∧ … ∧ aₙ$: $x ≤ m$ if and only if $x ≤ aᵢ$ for every $aᵢ$.

    Declare one-directional rules $a₁ ∧ … ∧ aₙ ≤ m$ in `KNOWN_SUBTYPES` instead.
    """

    def __init_subclass__(cls) -> None:
        if getattr(cls, "KNOWN_SUPERTYPES", None) is None:
            cls.KNOWN_SUPERTYPES = {}
        if getattr(cls, "KNOWN_SUBTYPES", None) is None:
            cls.KNOWN_SUBTYPES = {}
        if getattr(cls, "KNOWN_MEETS", None) is None:
            cls.KNOWN_MEETS = []
        if "ANY" not in cls.__members__:
            raise TypeError(f"{cls} must have a top node named ANY.")
        if "EMPTY" not in cls.__members__:
            raise TypeError(f"{cls} must have a bottom node named EMPTY.")

    @classmethod
    @cache
    def _parse_known_supertypes(cls) -> Mapping[Self, frozenset[Self]]:
        r"""Parse declared supertypes into direct supertype relations.

        `KNOWN_SUPERTYPES` may contain plain nodes or meet expressions. A meet
        target $A ∧ B$ denotes the stronger statement $x ≤ A ∧ B$, so this
        parser expands it to the implied direct supertypes $A$ and $B$.
        """
        members = frozenset(cls)

        if bad_keys := {node for node in cls.KNOWN_SUPERTYPES if node not in members}:
            raise TypeError(f"Expected {cls.__name__} nodes, got {bad_keys!r}.")

        supertypes: dict[Self, frozenset[Self]] = {}
        for node, supers in cls.KNOWN_SUPERTYPES.items():
            if bad_targets := {
                target
                for target in supers
                if not isinstance(target, cls) and not isinstance(target, Meet)
            }:
                raise TypeError(
                    f"Expected {cls.__name__} or Meet targets, got {bad_targets!r}."
                )
            expanded_targets = frozenset(
                factor
                for target in supers
                for factor in (target if isinstance(target, Meet) else (target,))
            )
            if bad_targets := {
                target for target in expanded_targets if target not in members
            }:
                raise TypeError(
                    f"Expected {cls.__name__} targets, got {bad_targets!r}."
                )
            supertypes[node] = expanded_targets

        return supertypes

    @classmethod
    @cache
    def _parse_known_subtypes(
        cls,
    ) -> tuple[
        Mapping[Self, frozenset[Self]],
        tuple[tuple[Self, frozenset[Self]], ...],
    ]:
        r"""Parse declared subtype relations from `KNOWN_SUBTYPES`.

        Plain subtype entries $A$ in ``KNOWN_SUBTYPES[X]`` denote $A ≤ X$ and are
        compiled into direct supertype edges. Meet entries are handled
        separately as implication rules because $A ∧ B ≤ X$ cannot be reduced to
        direct subtype declarations.
        """
        members = frozenset(cls)

        if bad_keys := {node for node in cls.KNOWN_SUBTYPES if node not in members}:
            raise TypeError(f"Expected {cls.__name__} nodes, got {bad_keys!r}.")

        parsed_subtypes: dict[Self, frozenset[Self]] = {}
        subtype_meets: list[tuple[Self, frozenset[Self]]] = []
        for node, subtypes in cls.KNOWN_SUBTYPES.items():
            if bad_subtypes := {
                subtype
                for subtype in subtypes
                if not isinstance(subtype, cls) and not isinstance(subtype, Meet)
            }:
                raise TypeError(
                    f"Expected {cls.__name__} or Meet subtype targets, got"
                    f" {bad_subtypes!r}."
                )
            parsed = frozenset(
                subtype for subtype in subtypes if isinstance(subtype, cls)
            )
            if bad_subtypes := {
                subtype for subtype in parsed if subtype not in members
            }:
                raise TypeError(
                    f"Expected {cls.__name__} subtype targets, got {bad_subtypes!r}."
                )
            parsed_subtypes[node] = parsed
            subtype_meets.extend(
                (node, factors)
                for subtype in subtypes
                if isinstance(subtype, Meet)
                for factors in (frozenset(subtype),)
            )

        all_factors = frozenset(*factors for _, factors in subtype_meets)  # pyrefly: ignore[not-a-type]
        if bad_factors := {factor for factor in all_factors if factor not in members}:
            raise TypeError(
                f"Expected {cls.__name__} subtype-meet factors, got {bad_factors!r}."
            )

        if empty_meets := {node for node, factors in subtype_meets if not factors}:
            raise ValueError(
                f"Expected non-empty subtype-meet factors, got {empty_meets!r}."
            )

        return parsed_subtypes, tuple(subtype_meets)

    @classmethod
    @cache
    def _parse_known_subtype_edges(cls) -> Mapping[Self, frozenset[Self]]:
        r"""Parse declared plain subtypes into direct subtype relations."""
        parsed_subtypes, _ = cls._parse_known_subtypes()
        return parsed_subtypes

    @classmethod
    @cache
    def _parse_known_subtype_meets(cls) -> tuple[tuple[Self, frozenset[Self]], ...]:
        r"""Parse declared meet-based subtype implications.

        A declaration ``X: {A & B}`` in `KNOWN_SUBTYPES` denotes the implication
        $A ∧ B ≤ X$, i.e. every node below all meet factors is also below $X$.
        """
        _, subtype_meets = cls._parse_known_subtypes()
        return subtype_meets

    @classmethod
    @cache
    def _parse_known_meets(cls) -> tuple[tuple[Self, frozenset[Self]], ...]:
        members = frozenset(cls)

        if bad_keys := {node for node, _ in cls.KNOWN_MEETS if node not in members}:
            raise TypeError(f"Expected {cls.__name__} meet nodes, got {bad_keys!r}.")

        meets = tuple(
            (node, frozenset(factors))
            if isinstance(factors, Meet)
            else (node, frozenset({factors}))
            for node, factors in cls.KNOWN_MEETS
        )

        all_factors = frozenset(*factors for _, factors in meets)  # pyrefly: ignore[not-a-type]
        if bad_factors := {factor for factor in all_factors if factor not in members}:
            raise TypeError(
                f"Expected {cls.__name__} meet factors, got {bad_factors!r}."
            )

        if empty_meets := {node for node, factors in meets if not factors}:
            raise ValueError(f"Expected non-empty meet factors, got {empty_meets!r}.")

        return meets

    @classmethod
    @cache
    def _compiled_supertypes(cls) -> Mapping[Self, frozenset[Self]]:
        r"""Compile all declared supertype information into one direct map.

        This combines parsed `KNOWN_SUPERTYPES`, reverse declarations from
        `KNOWN_SUBTYPES`, structural supertype relations induced by
        `KNOWN_MEETS`, and the implicit top/bottom node conventions.

        The result still contains only direct supertype edges. Transitive
        closure is computed separately by `_saturate`.
        """
        supertypes: dict[Self, set[Self]] = {node: set() for node in cls}

        for node, supers in cls._parse_known_supertypes().items():
            supertypes[node].update(supers)

        for meet, factors in cls._parse_known_meets():
            supertypes[meet].update(factors)

        for node, subtypes in cls._parse_known_subtype_edges().items():
            for subtype in subtypes:
                supertypes[subtype].add(node)

        # make TOP a supertype of every node
        top = cls["ANY"]
        for node in cls:
            if node is not top:
                supertypes[node].add(top)

        # make BOTTOM a subtype of every node.
        bottom = cls["EMPTY"]
        supertypes[bottom].update(node for node in cls if node is not bottom)

        return {src: frozenset(targets) for src, targets in supertypes.items()}

    @classmethod
    @cache
    def _validated_closures(cls) -> Mapping[Self, frozenset[Self]]:
        r"""Return all supertypes of each node and reject cycles in the order.

        After compilation, every referenced node must still be a member of the
        enum, and no two distinct nodes may be supertypes of each other. The latter
        is checked on the closures, since cycles can also arise from meet rules: if
        $A ≤ B$ and $A ∧ B$ is empty, then $A$ is equivalent to the bottom node.
        """
        supertypes = cls._compiled_supertypes()
        members = frozenset(cls)

        if bad_keys := {node for node in supertypes if node not in members}:
            raise TypeError(f"Expected {cls.__name__} nodes, got {bad_keys!r}.")

        all_targets = frozenset(*vals for vals in supertypes.values())  # pyrefly: ignore[not-a-type]
        if bad_targets := {target for target in all_targets if target not in members}:
            raise TypeError(f"Expected {cls.__name__} targets, got {bad_targets!r}.")

        closures = {node: cls._saturate({node}) for node in cls}
        if equivalent := _equivalent_nodes(closures):
            raise ValueError(
                f"Cycle detected in {cls.__name__} order, got equivalent nodes"
                f" {equivalent!r}."
            )

        return closures

    @classmethod
    @cache
    def _closure_from(cls, nodes: AbstractSet[Self], /) -> frozenset[Self]:
        r"""Return all supertypes of the meet of the given nodes."""
        cls._validated_closures()
        return cls._saturate(nodes)

    @classmethod
    @cache
    def _implies(cls, factors: AbstractSet[Self], node: Self, /) -> bool | None:
        r"""Decide $a₁ ∧ … ∧ aₙ ≤ b$, or return `None` if it is undecided.

        The statement is true if it follows from the declared rules. It is false if
        adding it as a rule would make two distinct nodes equivalent, since distinct
        nodes denote distinct domains. This covers in particular $b < a$, as well as
        $a ∧ b$ being empty.
        """
        if node in cls._closure_from(factors):
            return True
        extended = {
            other: cls._closure_from(frozenset({other, node}))
            if factors <= closure
            else closure
            for other, closure in cls._validated_closures().items()
        }
        return False if _equivalent_nodes(extended) else None

    @classmethod
    def _saturate(cls, nodes: AbstractSet[Self], /) -> frozenset[Self]:
        r"""Apply all declared rules to the given nodes until nothing new follows."""
        supertypes = cls._compiled_supertypes()
        rules = cls._parse_known_meets() + cls._parse_known_subtype_meets()

        closure: set[Self] = set()
        # the empty meet is the top node
        stack = [cls["ANY"], *nodes]

        while stack:
            current = stack.pop()
            if current in closure:
                continue

            closure.add(current)
            stack.extend(supertypes[current])
            stack.extend(node for node, factors in rules if factors <= closure)

        return frozenset(closure)

    @property
    def supertypes(self) -> frozenset[Self]:
        return self._validated_closures()[self]

    @property
    def factorizations(self) -> frozenset[Meet[Self]]:
        return frozenset(
            Meet(factors) for node, factors in self._parse_known_meets() if node is self
        )

    def __le__(self, other: object, /) -> bool | Indeterminate:
        if isinstance(other, type(self)):
            result = self._implies(frozenset({self}), other)
            return Indeterminate(self, "<=", other) if result is None else result
        if isinstance(other, Meet):
            return _all_true(
                (_le(self, factor) for factor in other),
                otherwise=Indeterminate(self, "<=", other),
            )
        if isinstance(other, Join):
            if any(_le(self, member) is True for member in other):
                return True
            return Indeterminate(self, "<=", other)
        return NotImplemented

    def __lt__(self, other: object, /) -> bool | Indeterminate:
        if isinstance(other, type(self)):
            # distinct nodes denote distinct domains
            return self is not other and self <= other
        return NotImplemented

    def __ge__(self, other: object, /) -> bool | Indeterminate:
        if isinstance(other, type(self)):
            return other <= self
        if isinstance(other, Meet):
            if all(isinstance(factor, type(self)) for factor in other):
                result = self._implies(frozenset(other), self)
                return Indeterminate(other, "<=", self) if result is None else result
            if any(_ge(self, factor) is True for factor in other):
                return True
            return Indeterminate(self, ">=", other)
        if isinstance(other, Join):
            return _all_true(
                (_le(member, self) for member in other),
                otherwise=Indeterminate(self, ">=", other),
            )
        return NotImplemented

    def __gt__(self, other: object, /) -> bool | Indeterminate:
        if isinstance(other, type(self)):
            return self is not other and self >= other
        return NotImplemented


class ScalarDomain(Domain, Protocol):
    r"""Base class for scalar domains."""

    @property
    def shape(self) -> tuple[()]:
        return ()

    def __and__(self, other: Self, /) -> ScalarDomain | Meet[ScalarDomain]:
        return Meet({self, other})

    def __or__(self, other: Self, /) -> ScalarDomain | Join[ScalarDomain]:
        return Join({self, other})


class VectorDomain(SymbolicDomain, Protocol):
    r"""Base class for vector domains."""

    @property
    @abstractmethod
    def shape(self) -> tuple[int] | None: ...


class MatrixDomain(SymbolicDomain, Protocol):
    r"""Stub base class for matrix domains."""

    @property
    @abstractmethod
    def shape(self) -> tuple[int, int] | None: ...


class TensorDomain(SymbolicDomain, Protocol):
    r"""Base class for tensor domains."""

    @property
    @abstractmethod
    def shape(self) -> tuple[int, ...] | None: ...


@final
class Tolerance(NamedTuple):
    r"""Immutable absolute and relative tolerances for numerical comparisons.

    Fields follow the order `(rtol, atol)` when unpacked. Use `infer` to select
    dtype-dependent defaults or resolve explicit tolerances.

    Attributes:
        atol: Absolute error allowance, in the units of the compared values.
        rtol: Dimensionless relative error allowance.

    Note:
        Construction does not validate that tolerances are finite or nonnegative.
    """

    # Adapted from torch.testing._comparison (PyTorch).
    # https://github.com/pytorch/pytorch/blob/main/torch/testing/_comparison.py
    # noinspection named-tuple
    DEFAULTS = dict[torch.dtype, "Tolerance"]()  # ruff: ignore[RUF012]
    r"""Default tolerances by dtype, adapted from PyTorch's testing utilities.

    Complex dtypes use the tolerances of their real component dtype. Quantized
    dtypes use float32 tolerances because comparisons use dequantized values.
    These are empirical testing defaults, not bounds on numerical roundoff.
    Dtypes absent from this mapping cause `infer` to raise `KeyError` when
    selecting defaults; explicitly supplied tolerances bypass this lookup.
    """

    rtol: float
    atol: float

    @staticmethod
    def infer(
        *inputs: Tensor | torch.dtype,
        rtol: float | None = None,
        atol: float | None = None,
    ) -> Tolerance:
        r"""Resolve explicit tolerances or select defaults from the input dtypes.

        Args:
            *inputs: Tensors or dtypes used to select defaults from `DEFAULTS`.
            rtol: Relative tolerance. Pass `None` together with `atol=None` to
                select dtype-dependent defaults.
            atol: Absolute tolerance. Must be specified together with `rtol`,
                or both must be `None`.

        Returns:
            The supplied tolerances converted to floats, or the independent maxima
            of the default absolute and relative tolerances across all inputs.
            With no inputs and both tolerances set to `None`, returns zeros.
            Explicit tolerances bypass input inspection and preserve explicit zeros.

        Raises:
            KeyError: An input dtype has no entry in `DEFAULTS` when selecting defaults.
            TypeError: An input is neither a tensor nor a dtype when selecting defaults.
            ValueError: Exactly one of `atol` and `rtol` is `None`.

        Note:
            Adapted from `torch.testing._comparison.get_tolerances` and
            `default_tolerances`. Unlike PyTorch, empty inputs with automatic
            tolerances return zeros, and a missing tolerance raises `ValueError`
            directly rather than PyTorch's internal exception wrapper.
        """
        match atol, rtol:
            # select coarsest default tolerances from the input dtypes
            case None, None:
                atol = 0.0
                rtol = 0.0
                for arg in inputs:
                    match arg:
                        case Tensor(dtype=dtype) | (torch.dtype() as dtype):
                            # do not use .get to protect against missing keys like float8
                            default = Tolerance.DEFAULTS[dtype]  # pyrefly: ignore[bad-index]
                            atol = max(atol, default.atol)
                            rtol = max(rtol, default.rtol)
                        case _:
                            raise TypeError(
                                f"Expected a torch.Tensor or a torch.dtype,"
                                f" but got {type(arg)} instead."
                            )
                return Tolerance(rtol=rtol, atol=atol)

            case _ if atol is None or rtol is None:
                raise ValueError(
                    f"Both 'rtol' and 'atol' must be either specified or omitted, "
                    f"but got no {'rtol' if rtol is None else 'atol'}.",
                )

            case _:
                return Tolerance(rtol=float(rtol), atol=float(atol))  # pyrefly: ignore[bad-argument-type]


Tolerance.DEFAULTS |= {
    torch.float16:    Tolerance(rtol=0.001,  atol=1e-5),
    torch.bfloat16:   Tolerance(rtol=0.016,  atol=1e-5),
    torch.float32:    Tolerance(rtol=1.3e-6, atol=1e-5),
    torch.float64:    Tolerance(rtol=1e-7,   atol=1e-7),
    torch.complex32:  Tolerance(rtol=0.001,  atol=1e-5),
    torch.complex64:  Tolerance(rtol=1.3e-6, atol=1e-5),
    torch.complex128: Tolerance(rtol=1e-7,   atol=1e-7),
    # The default tolerances of torch.float32 are used for quantized dtypes,
    # because quantized tensors are compared in their dequantized and
    # floating point representation.
    torch.quint8:     Tolerance(rtol=1.3e-6, atol=1e-5),
    torch.quint2x4:   Tolerance(rtol=1.3e-6, atol=1e-5),
    torch.quint4x2:   Tolerance(rtol=1.3e-6, atol=1e-5),
    torch.qint8:      Tolerance(rtol=1.3e-6, atol=1e-5),
    torch.qint32:     Tolerance(rtol=1.3e-6, atol=1e-5),
}  # fmt: skip
