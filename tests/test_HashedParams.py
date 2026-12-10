from enum import Enum
import hashlib
import json
import numpy as np
import os
from pathlib import Path
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from robotdataprocess.params.HashedParams import HashedParams
import sys
from typing import Any, ClassVar, Dict, FrozenSet, List, Optional, Tuple, Union
import unittest


def sha_hash(resolved: Dict[str, Any]) -> str:
    """ The hash_params digest recomputed by hand: SHA-256 of sorted-key default-separator JSON, first 32 hex chars. """
    return hashlib.sha256(json.dumps(resolved, sort_keys=True).encode("utf-8")).hexdigest()[:32]


class _DummyParams(BaseModel):
    value: int = 0


class _DummyEnum(Enum):
    A = "a"
    B = "b"


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestCanonicalize(unittest.TestCase):

    def test_pydantic_model(self):
        """ value=5 is away from _DummyParams.value's default of 0, so it's kept. """
        self.assertEqual(HashedParams._canonicalize(_DummyParams(value=5)), {"value": 5})

    def test_pydantic_model_field_at_default_is_omitted(self):
        self.assertEqual(HashedParams._canonicalize(_DummyParams(value=0)), {})

    def test_dict(self):
        self.assertEqual(HashedParams._canonicalize({"a": 1, "b": {"c": 2}}), {"a": 1, "b": {"c": 2}})

    def test_list_and_tuple(self):
        self.assertEqual(HashedParams._canonicalize([1, (2, 3)]), [1, [2, 3]])

    def test_path(self):
        self.assertEqual(HashedParams._canonicalize(Path("/a/b")), "/a/b")

    def test_enum(self):
        self.assertEqual(HashedParams._canonicalize(_DummyEnum.A), "a")

    def test_numpy(self):
        self.assertEqual(HashedParams._canonicalize(np.array([1, 2, 3])), [1, 2, 3])
        self.assertEqual(HashedParams._canonicalize(np.float64(1.5)), 1.5)

    def test_primitives_and_none_pass_through(self):
        for value in ["s", 1, 1.5, True, None]:
            self.assertEqual(HashedParams._canonicalize(value), value)

    def test_unrecognized_type_raises_type_error(self):
        class Unrecognized:
            pass
        with self.assertRaises(TypeError) as ctx:
            HashedParams._canonicalize(Unrecognized())
        self.assertIn("Unrecognized", str(ctx.exception))

    def test_plain_dataclass_no_longer_supported(self):
        """ Regression guard for the migration itself: every param class HashedParams hashes is
        now a pydantic BaseModel, so _canonicalize no longer needs (and no longer has) a
        dataclasses.is_dataclass() branch. A plain dataclass now falls through to the
        unrecognized-type error, same as any other type _canonicalize doesn't know how to
        handle -- this is an intentional behavior change, not an oversight. """
        from dataclasses import dataclass

        @dataclass
        class _RealDataclass:
            value: int = 0

        with self.assertRaises(TypeError):
            HashedParams._canonicalize(_RealDataclass(value=5))


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestFieldDefault(unittest.TestCase):
    """ _field_default is what lets _canonicalize omit a field left at its default -- covering
    every way a pydantic field can (or can't) declare one. """

    def test_required_field_returns_no_default_sentinel(self):
        class _RequiredModel(BaseModel):
            value: int
        model_field = _RequiredModel.model_fields["value"]
        self.assertIs(HashedParams._field_default(model_field), HashedParams._NO_DEFAULT)

    def test_field_with_plain_default(self):
        class _DefaultModel(BaseModel):
            value: int = 7
        model_field = _DefaultModel.model_fields["value"]
        self.assertEqual(HashedParams._field_default(model_field), 7)

    def test_field_with_default_factory(self):
        class _FactoryModel(BaseModel):
            value: list = Field(default_factory=lambda: [1, 2])
        model_field = _FactoryModel.model_fields["value"]
        self.assertEqual(HashedParams._field_default(model_field), [1, 2])

    def test_default_factory_is_called_fresh_each_time(self):
        """ A mutable default (e.g. a bare list) must not be shared across calls -- each call
        re-invokes default_factory rather than caching/reusing one instance. """
        class _FactoryModel(BaseModel):
            value: list = Field(default_factory=lambda: [])
        model_field = _FactoryModel.model_fields["value"]
        first = HashedParams._field_default(model_field)
        first.append("mutated")
        second = HashedParams._field_default(model_field)
        self.assertEqual(second, [])


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestCanonicalizeDefaultOmission(unittest.TestCase):
    """ The default-omission behavior in _canonicalize's BaseModel branch, covering all three ways
    a field can relate to a default: required (never omitted), plain default, and
    default_factory -- plus nesting and multi-field mixes. """

    def test_required_field_is_never_omitted_even_if_falsy(self):
        class _RequiredModel(BaseModel):
            value: int
        self.assertEqual(HashedParams._canonicalize(_RequiredModel(value=0)), {"value": 0})

    def test_plain_default_field_at_default_is_omitted(self):
        class _DefaultModel(BaseModel):
            value: int = 7
        self.assertEqual(HashedParams._canonicalize(_DefaultModel(value=7)), {})

    def test_plain_default_field_away_from_default_is_kept(self):
        class _DefaultModel(BaseModel):
            value: int = 7
        self.assertEqual(HashedParams._canonicalize(_DefaultModel(value=8)), {"value": 8})

    def test_default_factory_field_at_default_is_omitted(self):
        class _FactoryModel(BaseModel):
            value: list = Field(default_factory=lambda: [1, 2])
        self.assertEqual(HashedParams._canonicalize(_FactoryModel(value=[1, 2])), {})

    def test_default_factory_field_away_from_default_is_kept(self):
        class _FactoryModel(BaseModel):
            value: list = Field(default_factory=lambda: [1, 2])
        self.assertEqual(HashedParams._canonicalize(_FactoryModel(value=[1, 3])), {"value": [1, 3]})

    def test_nested_basemodel_field_entirely_at_default_is_omitted(self):
        """ A nested BaseModel field is compared by canonicalized value, not identity -- an
        explicitly-constructed-but-equal-to-default instance is still omitted. """
        class _Inner(BaseModel):
            value: int = 0
        class _Outer(BaseModel):
            inner: _Inner = Field(default_factory=_Inner)
        self.assertEqual(HashedParams._canonicalize(_Outer(inner=_Inner(value=0))), {})

    def test_nested_basemodel_field_away_from_default_is_kept(self):
        class _Inner(BaseModel):
            value: int = 0
        class _Outer(BaseModel):
            inner: _Inner = Field(default_factory=_Inner)
        self.assertEqual(HashedParams._canonicalize(_Outer(inner=_Inner(value=5))), {"inner": {"value": 5}})

    def test_multiple_fields_only_non_default_or_required_survive(self):
        class _MixedModel(BaseModel):
            a: int = 1
            b: int = 2
            c: int  # required
        self.assertEqual(HashedParams._canonicalize(_MixedModel(a=1, b=99, c=0)), {"b": 99, "c": 0})


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestAmbiguousUnionRejection(unittest.TestCase):
    """ _check_no_ambiguous_union is the one piece of per-field schema checking HashedParams still
    does itself -- pydantic's own "smart union" mode picks a member type per-value rather than
    refusing an ambiguous field, so this policy has no pydantic-native equivalent. """

    def test_non_optional_union_field_raises(self):
        class _AmbiguousUnionModel(BaseModel):
            value: Union[int, float] = 0

        with self.assertRaises(TypeError):
            HashedParams._canonicalize(_AmbiguousUnionModel())

    def test_optional_union_field_still_raises(self):
        """ Union[int, float, None] is still ambiguous between int/float -- Optional only exempts
        a field from this check when None is the *only* second option. """
        class _AmbiguousOptionalUnionModel(BaseModel):
            value: Optional[Union[int, float]] = None

        with self.assertRaises(TypeError):
            HashedParams._canonicalize(_AmbiguousOptionalUnionModel())

    def test_plain_optional_field_does_not_raise(self):
        class _OptionalIntModel(BaseModel):
            value: Optional[int] = None

        HashedParams._canonicalize(_OptionalIntModel())  # should not raise

    def test_check_runs_on_the_class_not_the_instance(self):
        """ The check is schema-only: it must inspect type(value), not the instance, matching
        pydantic's own model_fields access pattern (accessing model_fields on an instance is
        deprecated as of pydantic 2.11). """
        class _AmbiguousUnionModel(BaseModel):
            value: Union[int, float] = 0

        with self.assertRaises(TypeError) as ctx:
            HashedParams._check_no_ambiguous_union(_AmbiguousUnionModel)
        self.assertIn("_AmbiguousUnionModel", str(ctx.exception))

    @unittest.skipIf(sys.version_info < (3, 10), "PEP 604 `X | Y` annotations need Python 3.10+")
    def test_pep604_union_field_raises(self):
        """ `int | float` is a types.UnionType, not typing.Union, on Python < 3.14 -- the original
        check compared get_origin against typing.Union only, so this spelling slipped through. """
        class _Pep604UnionModel(BaseModel):
            value: int | float = 3.0

        with self.assertRaises(TypeError):
            HashedParams._check_no_ambiguous_union(_Pep604UnionModel)

    @unittest.skipIf(sys.version_info < (3, 10), "PEP 604 `X | Y` annotations need Python 3.10+")
    def test_pep604_optional_union_field_still_raises(self):
        class _Pep604OptionalUnionModel(BaseModel):
            value: int | float | None = None

        with self.assertRaises(TypeError):
            HashedParams._check_no_ambiguous_union(_Pep604OptionalUnionModel)

    @unittest.skipIf(sys.version_info < (3, 10), "PEP 604 `X | Y` annotations need Python 3.10+")
    def test_pep604_plain_optional_field_does_not_raise(self):
        class _Pep604OptionalIntModel(BaseModel):
            value: int | None = None

        HashedParams._check_no_ambiguous_union(_Pep604OptionalIntModel)  # should not raise

    def test_union_nested_in_list_raises(self):
        class _ListUnionModel(BaseModel):
            values: List[Union[int, float]] = []

        with self.assertRaises(TypeError):
            HashedParams._check_no_ambiguous_union(_ListUnionModel)

    def test_union_nested_in_dict_value_raises(self):
        class _DictUnionModel(BaseModel):
            values: Dict[str, Union[int, float]] = {}

        with self.assertRaises(TypeError):
            HashedParams._check_no_ambiguous_union(_DictUnionModel)

    def test_union_nested_under_optional_raises(self):
        """ The outer Optional is fine on its own; the check must still recurse into its non-None member. """
        class _OptionalListUnionModel(BaseModel):
            values: Optional[List[Union[int, float]]] = None

        with self.assertRaises(TypeError):
            HashedParams._check_no_ambiguous_union(_OptionalListUnionModel)

    def test_optional_nested_in_list_does_not_raise(self):
        class _ListOptionalModel(BaseModel):
            values: List[Optional[int]] = []

        HashedParams._check_no_ambiguous_union(_ListOptionalModel)  # should not raise

@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestResolvedParamsDict(unittest.TestCase):

    def test_merges_multiple_sources(self):
        merged = HashedParams.resolved_params_dict({"a": 1}, {"b": 2}, _DummyParams(value=3))
        self.assertEqual(merged, {"a": 1, "b": 2, "value": 3})

    def test_order_does_not_affect_result(self):
        forward = HashedParams.resolved_params_dict({"a": 1}, {"b": 2})
        backward = HashedParams.resolved_params_dict({"b": 2}, {"a": 1})
        self.assertEqual(forward, backward)

    def test_duplicate_key_across_sources_raises(self):
        with self.assertRaises(ValueError) as ctx:
            HashedParams.resolved_params_dict({"a": 1}, {"a": 2})
        self.assertIn("a", str(ctx.exception))


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestHashParams(unittest.TestCase):

    def test_deterministic_and_order_independent(self):
        h1 = HashedParams.hash_params({"a": 1}, {"b": 2})
        h2 = HashedParams.hash_params({"b": 2}, {"a": 1})
        self.assertEqual(h1, h2)

    def test_changing_a_field_changes_the_hash(self):
        h1 = HashedParams.hash_params({"a": 1})
        h2 = HashedParams.hash_params({"a": 2})
        self.assertNotEqual(h1, h2)

    def test_equivalent_content_built_two_different_ways_hashes_identically(self):
        h1 = HashedParams.hash_params(_DummyParams(value=7))
        h2 = HashedParams.hash_params({"value": 7})
        self.assertEqual(h1, h2)

    def test_default_length(self):
        self.assertEqual(len(HashedParams.hash_params({"a": 1})), 32)

    def test_custom_length(self):
        self.assertEqual(len(HashedParams.hash_params({"a": 1}, length=8)), 8)


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestParseOverrideStrings(unittest.TestCase):
    """ parse_override_strings JSON-parses each VALUE (raw string if not JSON) and rejects malformed or repeated keys. """

    def test_values_parsed_by_json_type(self):
        overrides = HashedParams.parse_override_strings(
            ["a=35", "b=0.4", "c=true", "d=[1, 2]", "e=1e-05", "f=mean", 'g=""', 'h="35"'])
        self.assertEqual(overrides, {"a": 35, "b": 0.4, "c": True, "d": [1, 2], "e": 1e-05, "f": "mean", "g": "", "h": "35"})
        self.assertIsInstance(overrides["a"], int)
        self.assertIsInstance(overrides["h"], str)

    def test_value_may_contain_equals(self):
        self.assertEqual(HashedParams.parse_override_strings(["a.b=x=y"]), {"a.b": "x=y"})

    def test_empty_list_gives_empty_dict(self):
        self.assertEqual(HashedParams.parse_override_strings([]), {})

    def test_missing_equals_raises(self):
        with self.assertRaisesRegex(ValueError, "not of the form KEY=VALUE"):
            HashedParams.parse_override_strings(["noequals"])

    def test_empty_key_raises(self):
        with self.assertRaisesRegex(ValueError, "not of the form KEY=VALUE"):
            HashedParams.parse_override_strings(["=5"])

    def test_empty_value_raises(self):
        with self.assertRaisesRegex(ValueError, "has an empty VALUE"):
            HashedParams.parse_override_strings(["a="])

    def test_repeated_key_raises(self):
        with self.assertRaisesRegex(ValueError, "overridden more than once"):
            HashedParams.parse_override_strings(["a=1", "a=2"])


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestFormatOverrideStrings(unittest.TestCase):
    """ format_override_strings is parse_override_strings' inverse, so overrides survive being forwarded to a subprocess. """

    def test_exact_strings(self):
        self.assertEqual(HashedParams.format_override_strings({"a.b": 35, "s": "35", "t": True, "e": ""}),
                         ['a.b=35', 's="35"', 't=true', 'e=""'])

    def test_round_trip_preserves_values_and_types(self):
        overrides: dict = {"i": 35, "f": 1e-05, "b": True, "l": [1, 2], "s": "mean", "e": "", "n": "35", "q": "x=y"}
        round_tripped: dict = HashedParams.parse_override_strings(HashedParams.format_override_strings(overrides))
        self.assertEqual(round_tripped, overrides)
        for key, value in overrides.items():
            self.assertIs(type(round_tripped[key]), type(value), key)

    def test_empty_dict_gives_empty_list(self):
        self.assertEqual(HashedParams.format_override_strings({}), [])


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestHashingCoreLock(unittest.TestCase):
    """ Exact messages and by-hand digests for the merge, hash and override-string helpers. """

    def test_resolved_params_dict_non_dict_source_message(self):
        for bad, shown in [([1, 2], "[1, 2]"), (5, "5"), ("s", "'s'")]:
            with self.subTest(source=bad):
                with self.assertRaises(ValueError) as ctx:
                    HashedParams.resolved_params_dict({'a': 1}, bad)
                self.assertEqual(str(ctx.exception), f"resolved_params_dict: source {shown} did not canonicalize to a dict")

    def test_resolved_params_dict_collisions_sorted_and_empty(self):
        with self.assertRaises(ValueError) as ctx:
            HashedParams.resolved_params_dict({'b': 1, 'a': 1}, {'c': 0, 'b': 3, 'a': 2})
        self.assertEqual(str(ctx.exception), "resolved_params_dict: duplicate key(s) ['a', 'b'] across sources")
        self.assertEqual(HashedParams.resolved_params_dict(), {})
        self.assertEqual(HashedParams.resolved_params_dict({1: (2, Path("p"))}), {'1': [2, 'p']})

    def test_hash_params_by_hand(self):
        self.assertEqual(HashedParams.hash_params({'a': 1}), 'f9d86028c6e0d64e225186f96acb6933')
        self.assertEqual(HashedParams.hash_params({'a': 1}), sha_hash({'a': 1}))
        full: str = hashlib.sha256(b'{"a": 1, "b": [1.5, null]}').hexdigest()
        self.assertEqual(HashedParams.hash_params({'b': (1.5, None)}, {'a': 1}, length=64), full)
        self.assertEqual(HashedParams.hash_params({'b': (1.5, None)}, {'a': 1}, length=100), full)
        self.assertEqual(HashedParams.hash_params({'a': 1}, length=0), '')
        self.assertEqual(HashedParams.hash_params(length=8), '44136fa3')
        self.assertEqual(HashedParams.hash_params(length=8), hashlib.sha256(b'{}').hexdigest()[:8])

    def test_parse_override_strings_exact(self):
        parsed: Dict[str, Any] = HashedParams.parse_override_strings(
            ['a=null', 'b=""', 'c=1e-05', 'd=mean', 'e=x=y', 'f=[1, 2.5]', 'g=true', 'h={"k": 1}', 'i=35'])
        self.assertEqual(parsed, {'a': None, 'b': '', 'c': 1e-05, 'd': 'mean', 'e': 'x=y', 'f': [1, 2.5], 'g': True,
                                  'h': {'k': 1}, 'i': 35})
        self.assertIs(type(parsed['i']), int)
        self.assertIs(type(parsed['c']), float)
        cases: List[Tuple[str, str]] = [
            ('noeq', "parse_override_strings: 'noeq' is not of the form KEY=VALUE"),
            ('=1', "parse_override_strings: '=1' is not of the form KEY=VALUE"),
            ('k=', "parse_override_strings: 'k=' has an empty VALUE (e.g. an unset shell variable); write k=\"\" for an intentional empty string")]
        for override_str, message in cases:
            with self.subTest(override_str=override_str):
                with self.assertRaises(ValueError) as ctx:
                    HashedParams.parse_override_strings([override_str])
                self.assertEqual(str(ctx.exception), message)
        with self.assertRaises(ValueError) as ctx:
            HashedParams.parse_override_strings(['k=1', 'k=2'])
        self.assertEqual(str(ctx.exception), "parse_override_strings: 'k' is overridden more than once")

    def test_format_override_strings_exact(self):
        overrides: Dict[str, Any] = {'a': None, 'b': '', 'c': True, 'd': [1, 2.5], 'e': 'mean'}
        self.assertEqual(HashedParams.format_override_strings(overrides),
                         ['a=null', 'b=""', 'c=true', 'd=[1, 2.5]', 'e="mean"'])
        self.assertEqual(HashedParams.parse_override_strings(HashedParams.format_override_strings(overrides)), overrides)


class _Inner(BaseModel):
    model_config = ConfigDict(strict=True, validate_assignment=True)
    budget: float = 5.0
    count: int = 0


class _Group(BaseModel):
    model_config = ConfigDict(strict=True, validate_assignment=True)
    size: int = 1
    inner: _Inner = Field(default_factory=_Inner)


class _LockedParams(HashedParams):
    """ A subclass with non-overridable keys, mirroring how a dataset-identifying field is protected. """
    NON_OVERRIDABLE_KEYS: ClassVar[FrozenSet[str]] = frozenset({'version', 'name'})
    name: str
    version: str
    group: _Group
    seed: int = 0


class _OpenParams(HashedParams):
    """ A subclass leaving NON_OVERRIDABLE_KEYS at the base's empty default and model_config unset. """
    group: _Group
    seed: int = 0


class _Tagged:
    """ A value type the base has no canonicalization rule for. """

    def __init__(self, tag: str) -> None:
        self.tag: str = tag


class _TaggedParams(HashedParams):
    """ A subclass that extends canonicalization with a rule for _Tagged. """

    @classmethod
    def _canonicalize(cls, value: Any) -> Any:
        """ _Tagged reduces to its tag; everything else uses the base rules. """
        if isinstance(value, _Tagged):
            return "tag:" + value.tag
        return super()._canonicalize(value)


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestApplyOverrides(unittest.TestCase):
    """ apply_overrides walks a dotted key to the innermost model, assigns there, and refuses NON_OVERRIDABLE_KEYS. """

    def _locked(self) -> _LockedParams:
        return _LockedParams(name="ds", version="v1", group=_Group())

    def test_base_default_is_empty(self):
        self.assertEqual(HashedParams.NON_OVERRIDABLE_KEYS, frozenset())
        self.assertEqual(_OpenParams.NON_OVERRIDABLE_KEYS, frozenset())

    def test_top_level_and_nested_assignment_only_changes_target(self):
        params: _LockedParams = self._locked()
        params.apply_overrides({"seed": 3, "group.size": 4, "group.inner.budget": 10})
        self.assertEqual(params.seed, 3)
        self.assertEqual(params.group.size, 4)
        self.assertIsInstance(params.group.inner.budget, float)
        self.assertEqual(params.group.inner.budget, 10.0)
        self.assertEqual(params.group.inner.count, 0)
        self.assertEqual((params.name, params.version), ("ds", "v1"))

    def test_empty_overrides_change_nothing(self):
        params: _LockedParams = self._locked()
        params.apply_overrides({})
        self.assertEqual(params, self._locked())

    def test_wrong_type_raises_validation_error(self):
        for key, value in [("seed", 1.0), ("seed", True), ("group.size", "4"), ("group.inner.count", 4.5)]:
            with self.subTest(key=key, value=value):
                with self.assertRaises(ValidationError):
                    self._locked().apply_overrides({key: value})

    def test_base_model_config_is_strict_with_validated_assignment(self):
        params: _OpenParams = _OpenParams(group=_Group())
        with self.assertRaises(ValidationError):
            params.apply_overrides({"seed": 1.0})
        with self.assertRaises(ValidationError):
            _OpenParams(group=_Group(), seed="1")

    def test_non_overridable_exact_message(self):
        for key in ["name", "version", "nope", "name.x"]:
            with self.subTest(key=key):
                with self.assertRaises(ValueError) as ctx:
                    self._locked().apply_overrides({key: "x"})
                top: str = key.split('.')[0]
                self.assertEqual(str(ctx.exception), f"apply_overrides: '{key}' -- '{top}' is not an overridable "
                                                     f"_LockedParams field (name, version cannot be overridden)")

    def test_unknown_key_message_without_non_overridable_keys(self):
        with self.assertRaises(ValueError) as ctx:
            _OpenParams(group=_Group()).apply_overrides({"nope": 1})
        self.assertEqual(str(ctx.exception), "apply_overrides: 'nope' -- 'nope' is not an overridable _OpenParams field")

    def test_path_errors_exact_message(self):
        cases: List[Tuple[str, str]] = [
            ("group.nope.x", "_Group has no field 'nope'"),
            ("group.size.x", "'group.size' is not a param group"),
            ("group.inner.nope", "_Inner has no field 'nope'"),
            ("group.inner.budget.x", "'group.inner.budget' is not a param group"),
            ("seed.x", "'seed' is not a param group")]
        for key, detail in cases:
            with self.subTest(key=key):
                with self.assertRaises(ValueError) as ctx:
                    self._locked().apply_overrides({key: 1})
                self.assertEqual(str(ctx.exception), f"apply_overrides: '{key}' -- {detail}")

    def test_applied_in_order_without_rollback(self):
        params: _LockedParams = self._locked()
        with self.assertRaises(ValueError):
            params.apply_overrides({"seed": 7, "nope": 1, "group.size": 9})
        self.assertEqual(params.seed, 7)
        self.assertEqual(params.group.size, 1)


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestHashedResultDir(unittest.TestCase):
    """ hashed_result_dir builds <root>/<stage>/<name>_<version>/<group>/<hash_params(resolved)>. """

    def test_layout_and_hash_by_hand(self):
        resolved: Dict[str, Any] = {"b": [1.5, None], "a": 1}
        expected: Path = Path("res/mapping/ds_v1/robotA") / sha_hash(resolved)
        self.assertEqual(HashedParams.hashed_result_dir("res", "mapping", "ds", "v1", "robotA", resolved), expected)
        self.assertEqual(HashedParams.hashed_result_dir(Path("res"), "mapping", "ds", "v1", "robotA", resolved), expected)
        self.assertEqual(expected.name, 'a103d152eabe3776c216dfe93c36bcc4')

    def test_each_component_lands_in_its_own_place(self):
        path: Path = HashedParams.hashed_result_dir("R", "align", "name", "ver", "a_b", {})
        self.assertEqual(path.parts, ("R", "align", "name_ver", "a_b", sha_hash({})))

    def test_empty_group_drops_component(self):
        self.assertEqual(HashedParams.hashed_result_dir("R", "rpgo", "ds", "v1", "", {"a": 1}),
                         Path("R/rpgo/ds_v1") / sha_hash({"a": 1}))

    def test_resolved_is_canonicalized_before_hashing(self):
        self.assertEqual(HashedParams.hashed_result_dir("R", "s", "d", "v", "g", {"p": Path("x"), "t": (1, 2)}).name,
                         sha_hash({"p": "x", "t": [1, 2]}))


@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestSubclassDispatch(unittest.TestCase):
    """ The helpers dispatch through cls, so a subclass extending _canonicalize applies at every nesting level. """

    def test_subclass_rule_used_by_hash_and_result_dir(self):
        self.assertEqual(_TaggedParams.resolved_params_dict({"k": [_Tagged("x")]}), {"k": ["tag:x"]})
        self.assertEqual(_TaggedParams.hash_params({"k": _Tagged("x")}), sha_hash({"k": "tag:x"}))
        self.assertEqual(_TaggedParams.hashed_result_dir("R", "s", "d", "v", "g", {"k": _Tagged("x")}).name,
                         sha_hash({"k": "tag:x"}))
        with self.assertRaises(TypeError):
            HashedParams.hash_params({"k": _Tagged("x")})

    def test_no_default_sentinel_shared_with_subclasses(self):
        self.assertIs(_TaggedParams._NO_DEFAULT, HashedParams._NO_DEFAULT)
        self.assertIs(_LockedParams._field_default(_LockedParams.model_fields["name"]), HashedParams._NO_DEFAULT)


if __name__ == '__main__':
    unittest.main()
