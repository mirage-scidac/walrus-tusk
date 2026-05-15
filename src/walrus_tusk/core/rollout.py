from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Iterable, Tuple


@dataclass(frozen=True)
class RolloutRequest:
    """Input bundle for global-local style autoregressive rollout.

    Inputs are schema-driven and must align with channel metadata ordering.
    """

    n_steps: int
    input_fields: Any
    constant_fields: Any
    variable_field_names: tuple[str, ...]
    constant_field_names: tuple[str, ...]
    return_fields: Optional[tuple[str, ...]] = None
    include_auxiliary_fields: bool = False


def resolve_return_fields(
    request_return_fields: Optional[Iterable[str]],
    *,
    variable_field_names: Iterable[str] | None = None,
) -> tuple[str, ...]:
    """Resolve which fields should be returned for a rollout.

    Resolution order:
    1. Explicit `request_return_fields` if provided.
    2. `variable_field_names` from schema/manifest if provided (all predicted channels).
    3. Raise if neither source declares return fields.
    """
    if request_return_fields:
        return tuple(request_return_fields)
    if variable_field_names:
        return tuple(variable_field_names)
    raise ValueError(
        "Rollout return fields could not be resolved; provide outputs.return_fields "
        "or a schema/manifest with variable_field_names."
    )


@dataclass
class RolloutResult:
    """Typed rollout output with optional dict conversion."""

    fields: dict[str, Any] | None = None
    auxiliary: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if self.fields:
            out.update(self.fields)
        if self.auxiliary:
            out["auxiliary"] = self.auxiliary
        return out
