from __future__ import annotations

from enum import Enum
import hashlib
import json
from pathlib import Path
from pydantic import BaseModel, ConfigDict
from pydantic.fields import FieldInfo
import types
from typing import Any, ClassVar, FrozenSet, get_args, get_origin, Union


class HashedParams(BaseModel):
    """
    Generic base for a parameter set whose results are cached on disk under a content hash. A
    subclass declares its own param-group fields and stage definitions; this base supplies the
    canonicalization and hashing of those params, dotted-path overrides, CLI override-string
    parsing/formatting, and the hash-addressed result-directory rule.

    Attributes:
        NON_OVERRIDABLE_KEYS: Top-level fields apply_overrides refuses to touch (e.g. ones that
            identify which data was loaded rather than tunable params); empty by default.
    """

    # Every hashed param class is expected to be strict with validated assignment (see _canonicalize)
    model_config = ConfigDict(strict=True, validate_assignment=True)

    # Sentinel: a required field (no default, no default_factory) has no value to compare
    # against, so it can never be omitted from a hash regardless of what it's set to. ClassVar
    # so pydantic treats it as a plain class attribute, not a model field.
    _NO_DEFAULT: ClassVar[object] = object()

    # Top-level fields that identify loaded data (and where its results live), not tunable params
    NON_OVERRIDABLE_KEYS: ClassVar[FrozenSet[str]] = frozenset()

    def apply_overrides(self, overrides: dict[str, Any]) -> None:
        """
        Applies overrides in place, each keyed by a dotted path to a field: "<field>" for a
        top-level field (e.g. {"seed": 3}), "<param_group>.<field>" (e.g.
        {"group_params.max_size": 35}), or deeper for nested param models (e.g.
        {"group_params.sub_config.budget_sec": 10}). Each assignment goes through
        pydantic's validate_assignment on the innermost model, so a wrong type raises.

        Args:
            overrides: Maps a dotted field path to its new value.
        Raises:
            ValueError: If a key names an unknown field/group, a path part before the last is not a
                param group, or the key targets one of NON_OVERRIDABLE_KEYS.
        """
        non_overridable_keys: FrozenSet[str] = type(self).NON_OVERRIDABLE_KEYS
        overridable_top_level_keys = set(type(self).model_fields.keys()) - non_overridable_keys
        reason: str = ""
        if non_overridable_keys:
            reason = f" ({', '.join(sorted(non_overridable_keys))} cannot be overridden)"
        for key, value in overrides.items():
            parts = key.split('.')
            if parts[0] not in overridable_top_level_keys:
                raise ValueError(f"apply_overrides: '{key}' -- '{parts[0]}' is not an overridable "
                                 f"{type(self).__name__} field{reason}")
            target = self
            for depth, part in enumerate(parts[:-1]):
                if part not in type(target).model_fields:
                    raise ValueError(f"apply_overrides: '{key}' -- {type(target).__name__} has no field '{part}'")
                target = getattr(target, part)
                if not isinstance(target, BaseModel):
                    raise ValueError(f"apply_overrides: '{key}' -- '{'.'.join(parts[:depth + 1])}' is not a param group")
            field_name = parts[-1]
            if field_name not in type(target).model_fields:
                raise ValueError(f"apply_overrides: '{key}' -- {type(target).__name__} has no field '{field_name}'")
            setattr(target, field_name, value)

    @staticmethod
    def parse_override_strings(override_strs: list[str]) -> dict[str, Any]:
        """
        Parses CLI "KEY=VALUE" strings into an overrides dict (see apply_overrides). Each VALUE is
        JSON-parsed (35 -> int, 0.4 -> float, true -> bool, [1, 2] -> list), falling back to the
        raw string if it isn't valid JSON (e.g. mean). Not YAML, since PyYAML reads 1e-05 back as a string.

        Args:
            override_strs: "KEY=VALUE" strings; VALUE may itself contain '='.
        Returns:
            Maps each KEY to its parsed VALUE.
        Raises:
            ValueError: If a string has no '=', an empty KEY, or an empty VALUE (an empty string
                must be written explicitly as KEY=""), or a KEY appears twice.
        """
        overrides: dict[str, Any] = {}
        for override_str in override_strs:
            key, sep, value_str = override_str.partition('=')
            if not sep or not key:
                raise ValueError(f"parse_override_strings: '{override_str}' is not of the form KEY=VALUE")
            if not value_str:
                raise ValueError(f"parse_override_strings: '{override_str}' has an empty VALUE (e.g. an unset "
                                 f"shell variable); write {key}=\"\" for an intentional empty string")
            if key in overrides:
                raise ValueError(f"parse_override_strings: '{key}' is overridden more than once")
            try:
                overrides[key] = json.loads(value_str)
            except json.JSONDecodeError:
                overrides[key] = value_str
        return overrides

    @staticmethod
    def format_override_strings(overrides: dict[str, Any]) -> list[str]:
        """ Inverse of parse_override_strings, used to forward overrides to subprocesses. """
        return [f"{key}={json.dumps(value)}" for key, value in overrides.items()]

    @classmethod
    def _check_no_ambiguous_union(cls, model_cls: type) -> None:
        """
        Reject any field on `model_cls` declared as a non-`Optional` `Union` -- e.g.
        `Union[int, float]`, with or without a `None` member beyond that. Pydantic's own "smart
        union" mode picks a member type per-value rather than refusing the field, so such a field
        would still be free to hold either representation depending on which value it happens to
        be constructed/assigned with, hashing inconsistently between two runs that are otherwise
        logically identical. `Optional[X]` (i.e. `Union[X, None]`) is fine, since `None` is a
        legitimate value in its own right, not a second competing representation.

        This is a schema check, not a value check -- it inspects each field's declared annotation
        only, so it applies uniformly regardless of what a given instance happens to hold (and
        catches the ambiguity even before any instance of `model_cls` is ever constructed).

        Both union spellings are caught -- `typing.Union[X, Y]` and PEP 604's `X | Y` (a distinct
        `types.UnionType` on Python < 3.14) -- including when nested inside another annotation's
        type args (e.g. `List[int | float]`).

        Args:
            model_cls: A pydantic `BaseModel` subclass to audit.
        Raises:
            TypeError: If any field on `model_cls` is declared as, or nests, a non-`Optional` `Union`.
        """
        for name, model_field in model_cls.model_fields.items():
            annotation = model_field.annotation
            ambiguous_union = cls._find_ambiguous_union(annotation)
            if ambiguous_union is not None:
                raise TypeError(
                    f"_check_no_ambiguous_union: {model_cls.__name__}.{name} is declared as "
                    f"{annotation!r}, which contains {ambiguous_union!r}, a union with more than one "
                    f"non-None type -- there is no single canonical form to hash a runtime value "
                    f"against, so this field could hash inconsistently depending on which member "
                    f"type it happens to hold. Declare '{name}' with a single type (wrap in "
                    f"Optional[...] if None is also legitimate)."
                )

    @classmethod
    def _find_ambiguous_union(cls, annotation: Any) -> Any:
        """ The first union with more than one non-None member (`typing.Union` or `X | Y`) found in
        annotation itself or recursively in its type args, or None if there is none. """
        # A union of 2+ non-None types (e.g. int | float) is ambiguous; one type plus None (Optional[int]) is fine
        # types.UnionType (PEP 604 `X | Y`) only exists on Python >= 3.10; older versions only have typing.Union
        if get_origin(annotation) in (Union, getattr(types, 'UnionType', Union)):
            non_none_args = [a for a in get_args(annotation) if a is not type(None)]
            if len(non_none_args) > 1:
                return annotation
        # Recurse into type args (e.g. List[X] -> X, Dict[K, V] -> K, V); plain types like int have none
        for arg in get_args(annotation):
            ambiguous_union = cls._find_ambiguous_union(arg)
            if ambiguous_union is not None:
                return ambiguous_union
        return None

    @classmethod
    def _field_default(cls, model_field: FieldInfo) -> Any:
        """ model_field's declared default (evaluating default_factory if that's how it's declared),
        or HashedParams._NO_DEFAULT if the field is required. """
        if model_field.is_required():
            return cls._NO_DEFAULT
        if model_field.default_factory is not None:
            return model_field.default_factory()
        return model_field.default

    @classmethod
    def _canonicalize(cls, value: Any) -> Any:
        """ Recursively reduce a pydantic model / dict / list / primitive to a plain, JSON-serializable structure.

        A BaseModel field left at its declared default is omitted, at every nesting level, so
        adding/removing a field whose default matches prior behavior leaves existing hashes
        unchanged -- see resolved_params_dict.

        No per-field type-checking happens here -- every param class a HashedParams subclass hashes
        is expected to be a pydantic BaseModel with `strict=True, validate_assignment=True`, so a
        field's runtime value is already guaranteed to match its declared type by
        construction/assignment. The one thing pydantic doesn't enforce on its own is rejecting an
        ambiguous non-Optional Union field, which is why _check_no_ambiguous_union runs here instead.
        """
        if isinstance(value, BaseModel):
            cls._check_no_ambiguous_union(type(value))
            result = {}
            for name, model_field in type(value).model_fields.items():
                canon_value = cls._canonicalize(getattr(value, name))
                default = cls._field_default(model_field)
                if default is not cls._NO_DEFAULT and canon_value == cls._canonicalize(default):
                    continue
                result[name] = canon_value
            return result
        if isinstance(value, dict):
            return {str(k): cls._canonicalize(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [cls._canonicalize(v) for v in value]
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, Enum):
            return value.value
        if hasattr(value, "tolist"):  # numpy arrays/scalars
            return value.tolist()
        if isinstance(value, (str, int, float, bool)) or value is None:
            return value
        raise TypeError(f"_canonicalize: no canonicalization rule for {type(value).__name__} ({value!r}); add one explicitly.")

    @classmethod
    def resolved_params_dict(cls, *sources: Any) -> dict[str, Any]:
        """
        Merge one or more param sources (pydantic models or dicts) into a single canonical dict.
        Sources must contribute disjoint keys, so the result does not depend on the order sources
        are passed in.

        Args:
            *sources: Any number of pydantic models or dicts to merge. Order does not affect the result.
        Returns:
            The merged, canonicalized dict.
        Raises:
            ValueError: If two sources define the same key -- silently letting one shadow the
                other would drop that field from the hash entirely, so this is a hard error rather
                than a "last source wins" resolution.
        """
        merged: dict[str, Any] = {}
        for source in sources:
            canon = cls._canonicalize(source)
            if not isinstance(canon, dict):
                raise ValueError(f"resolved_params_dict: source {source!r} did not canonicalize to a dict")
            collisions = merged.keys() & canon.keys()
            if collisions:
                raise ValueError(f"resolved_params_dict: duplicate key(s) {sorted(collisions)} across sources")
            merged.update(canon)
        return merged

    @classmethod
    def hash_params(cls, *sources: Any, length: int = 32) -> str:
        """
        Compute a deterministic content hash over one or more param sources. Two calls with the same
        resolved content always hash identically regardless of which objects produced it or what
        order they're passed in (see resolved_params_dict); changing any field changes the hash.

        Args:
            *sources: Any number of pydantic models or dicts to merge and hash. Order does not affect the result.
            length: Number of hex characters to truncate the SHA-256 digest to (default 32, i.e. 128 bits).
        Returns:
            A hex digest string of the requested length.
        """
        merged = cls.resolved_params_dict(*sources)
        encoded = json.dumps(merged, sort_keys=True).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()[:length]

    @classmethod
    def hashed_result_dir(cls, results_root: str | Path, stage: str, dataset_name: str, dataset_version: str,
                          group: str, resolved: dict[str, Any]) -> Path:
        """
        Where a stage's result lives (or would live), hash-addressed: the single source of truth for
        the path convention <results_root>/<stage>/<dataset_name>_<dataset_version>/<group>/<hash>,
        so writers and lookup tooling never recompute it independently.

        Args:
            results_root: The results directory root.
            stage: The pipeline stage the result belongs to (e.g. "mapping").
            dataset_name: Which dataset family the result was computed on.
            dataset_version: The dataset version/sequence.
            group: The robot (or robot set) the result is for; an empty string drops this path component.
            resolved: The stage's resolved params, hashed (via hash_params) into the final path component.
        Returns:
            The hash-addressed directory path.
        """
        return Path(results_root) / stage / f"{dataset_name}_{dataset_version}" / group / cls.hash_params(resolved)
