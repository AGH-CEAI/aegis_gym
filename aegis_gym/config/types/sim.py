from dataclasses import dataclass

from .base_cfg import BaseCfg

# Genesis `RigidOptions` entries that may be overridden through `rigid_contact`: contact detection and the
# constraint solver. The scene sets the rest itself (dt, solver type, batching, collision and joint limit switches).
# TODO(issue #199): Generalize simulator configuration beyond Genesis
RIGID_CONTACT_KEYS: dict[str, type] = {
    "box_box_detection": bool,
    "enable_multi_contact": bool,
    "enable_contact_patch": bool,
    "use_gjk_collision": bool,
    "enable_torsional_friction": bool,
    "enable_rolling_friction": bool,
    "solver_iterations": int,
    "line_search_iterations": int,
    "no_slip_iterations": int,
    "max_collision_pairs": int,
    "max_contacts": int,
    "constraint_timeconst": float,
    "tolerance": float,
    "ls_tolerance": float,
    "noslip_tolerance": float,
    "impratio": float,
    "contact_pruning_tolerance": float,
}

# Maps sim config key
GENESIS_FIELD_MAP: dict[str, str] = {
    "solver_iterations": "iterations",
    "line_search_iterations": "ls_iterations",
    "no_slip_iterations": "noslip_iterations",
}


def genesis_field_name(config_key: str) -> str:
    """Returns the Genesis `RigidOptions` field name for a sim config key."""
    return GENESIS_FIELD_MAP.get(config_key, config_key)


@dataclass(slots=True)
class SimCfg(BaseCfg):
    # overrides of the simulator `RigidOptions` (see RIGID_CONTACT_KEYS); None keeps the defaults
    rigid_contact: dict | None = None

    def __post_init__(self) -> None:
        validate_rigid_contact(self.rigid_contact)


def validate_rigid_contact(overrides: dict | None) -> None:
    """Raises a `ValueError` for keys outside `RIGID_CONTACT_KEYS` or values of the wrong type."""
    errors = []
    for key, value in (overrides or {}).items():
        expected = RIGID_CONTACT_KEYS.get(key)
        if expected is None:
            errors.append(f"unknown key {key!r}")
        elif expected is bool and not isinstance(value, bool):
            errors.append(f"{key!r} must be a bool, got {value!r}")
        elif expected is int and (
            isinstance(value, bool) or not isinstance(value, int)
        ):
            errors.append(f"{key!r} must be an int, got {value!r}")
        elif expected is float and (
            isinstance(value, bool) or not isinstance(value, (int, float))
        ):
            errors.append(f"{key!r} must be a number, got {value!r}")
    if errors:
        raise ValueError(
            "Invalid `sim.rigid_contact`: "
            + "; ".join(errors)
            + f". Allowed keys: {', '.join(RIGID_CONTACT_KEYS)}."
        )


def rigid_contact_to_genesis(overrides: dict | None) -> dict:
    """Translates sim config keys to Genesis `RigidOptions` field names."""
    return {genesis_field_name(k): v for k, v in (overrides or {}).items()}
