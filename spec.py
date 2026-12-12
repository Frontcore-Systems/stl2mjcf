"""Vehicle spec (TOML): what the parts are, beyond their shape.

An STL cannot say where the motors are or which part is an aileron. The spec does, and
this module reads and checks it, and merges it with the command line options.
"""

from __future__ import annotations

from pathlib import Path

TEMPLATE_DIR = Path(__file__).resolve().parent / "templates"
TEMPLATES = sorted(p.stem for p in TEMPLATE_DIR.glob("*.toml"))


UNIT_SCALE = {"m": 1.0, "cm": 0.01, "mm": 0.001, "in": 0.0254}


SPEC_SCHEMA = {
    "vehicle": {"type", "name", "units", "up", "origin", "mass", "density", "joint", "collision", "shell_thickness"},
    "parts": None,  # part name -> mass in kg
    "rotor_model": {"k_thrust", "k_torque", "tau", "omega_idle", "omega_max", "diameter", "zero_thrust_j",
                    "prop_mass", "thrust_min"},
    "rotor": {"pos", "offset", "axis", "spin", "parts"},
    "servo": {"throw", "range", "frequency", "armature", "force"},
    "surface": {"name", "parts", "hinge", "pivot", "axis", "servo_index", "range"},
    "imu": {"pos"},
    "camera": {"name", "pos", "look", "up", "uptilt", "fovy"},
    "point_mass": {"name", "pos", "mass", "size"},
}


LISTS = {"rotor", "surface", "camera", "point_mass"}


VEHICLE_TYPES = {"quadcopter": "quadcopter", "fixedwing": "fixedwing", "generic": None}


ROTOR_DEFAULTS = {"k_thrust": 1.563e-06, "k_torque": 1.909e-08, "tau": 0.033, "omega_idle": 150.0,
                  "omega_max": 2800.0, "prop_mass": 0.005, "zero_thrust_j": 0.85}


SERVO_DEFAULTS = {"throw": 0.436332, "range": 35.0, "frequency": 12.0, "armature": 2e-05, "force": 0.3}


def load_spec(path: str | None) -> dict:
    if path is None:
        return {}
    import tomllib

    with open(path, "rb") as f:
        spec = tomllib.load(f)
    for key, value in spec.items():
        if key not in SPEC_SCHEMA:
            raise SystemExit(f"error: {path}: unknown section [{key}]; known: {sorted(SPEC_SCHEMA)}")
        allowed = SPEC_SCHEMA[key]
        if key in LISTS:
            if not isinstance(value, list):
                raise SystemExit(f"error: {path}: write [[{key}]], one table per {key}")
            tables = value
        else:
            tables = [value]
        if allowed is None:
            continue
        for t in tables:
            unknown = set(t) - allowed
            if unknown:
                raise SystemExit(f"error: {path}: [{key}] has unknown keys {sorted(unknown)}; known: {sorted(allowed)}")
    vtype = spec.get("vehicle", {}).get("type", "generic")
    if vtype not in VEHICLE_TYPES:
        raise SystemExit(f"error: vehicle.type must be one of {sorted(VEHICLE_TYPES)}")
    return spec


DEFAULTS = {"units": "auto", "up": "z", "origin": "com", "density": 1240.0, "joint": "free",
            "collision": "hull", "shell_thickness": 0.001, "mass": None, "name": None}


def resolve(args, spec: dict) -> None:
    """Fill options the command line left out from the spec, then from the defaults."""
    vehicle = spec.get("vehicle", {})
    for key, default in DEFAULTS.items():
        if getattr(args, key) is None:
            setattr(args, key, vehicle.get(key, default))
    if args.mass is not None and "density" in vehicle and "mass" in vehicle:
        raise SystemExit("error: give vehicle.mass or vehicle.density, not both")
    choices = {"units": ["auto", *UNIT_SCALE], "up": ["z", "y", "x"], "origin": ["cad", "com", "bottom", "center"],
               "joint": ["free", "none"], "collision": ["hull", "coacd", "box", "none"]}
    for key, allowed in choices.items():
        if getattr(args, key) not in allowed:
            raise SystemExit(f"error: {key} must be one of {allowed}")
