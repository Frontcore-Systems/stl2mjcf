#!/usr/bin/env python3
"""Convert STL parts into an MJCF model that loads directly in MuJoCo.

Inputs can be one STL, several STLs, or a directory of STLs. Each input is cleaned
(units, welded vertices, degenerate faces, face orientation), copied into the output
mesh folder, and placed in a model with explicit mass and inertia computed here.

Modes
  assembly  (default for several files) all parts are geoms of one body and keep
            their relative CAD positions; the body carries the combined inertia.
  separate  every part is its own body, placed where it sits in the CAD frame.

Collision
  hull   (default) a convex hull of every part, which is what MuJoCo uses for a mesh
  coacd  convex decomposition with CoACD (pip install coacd), for concave parts
  box    one oriented box per part, the cheapest and most stable contact
  none   visual only

Vehicle spec (--spec vehicle.toml, template: --init-spec quadcopter|fixedwing)
  Adds what an STL cannot say: rotors (spinning props with motor_N / thrust_N
  actuators), hinged control surfaces with servos, point masses without a mesh,
  the IMU site and cameras. Names follow inference-suite, so viewer/rotor_model.py,
  viewer/prop_model.py and viewer/plane_actuators.py can drive the result.

Only numpy and mujoco are required. Run with -h for all options.

Files
  stl_to_mjcf.py  command line and the conversion steps (this file)
  mesh.py         STL reading and writing, mesh repair, mass properties
  spec.py         vehicle spec: schema, loading, defaults
  mjcf.py         XML writing
  checks.py       MuJoCo load, drop, servo and hover checks
"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from checks import check, check_vehicle, log, warn
from mesh import (MassProps, MeshReport, clean, combine, mass_props, read_stl, shift_inertia, unit,  # noqa: F401
                  write_stl)
from mjcf import build_xml, fmt
from spec import (ROTOR_DEFAULTS, SERVO_DEFAULTS, TEMPLATE_DIR, TEMPLATES, UNIT_SCALE, VEHICLE_TYPES,  # noqa: F401
                  load_spec, resolve)


# --------------------------------------------------------------------------- parts and frames


@dataclass
class Part:
    name: str
    source: Path
    verts: np.ndarray
    faces: np.ndarray
    report: MeshReport
    props: MassProps | None = None
    mass: float = 0.0
    owner: str = "root"       # "root", "rotor<i>" or "surface<i>"
    collision_meshes: list[str] = field(default_factory=list)


@dataclass
class Frame:
    """Takes spec coordinates (CAD units and axes) into the model frame."""
    scale: float
    rot: np.ndarray
    origin: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def cad(self, p) -> np.ndarray:  # scaled and rotated, before the origin shift
        return self.rot @ (np.asarray(p, dtype=float) * self.scale)

    def point(self, p) -> np.ndarray:
        return self.cad(p) - self.origin

    def direction(self, d) -> np.ndarray:
        return unit(self.rot @ np.asarray(d, dtype=float))


@dataclass
class Rotor:
    index: int
    hub: np.ndarray
    axis: np.ndarray
    spin: int               # +1 counter-clockwise seen from where the thrust points
    parts: list[Part]
    mass: float = 0.0
    com: np.ndarray = None
    inertia: np.ndarray = None  # about the com
    axial_inertia: float = 0.0


@dataclass
class Surface:
    name: str
    pivot: np.ndarray
    axis: np.ndarray
    parts: list[Part]
    servo_index: int
    range_deg: float
    mass: float = 0.0
    com: np.ndarray = None
    inertia: np.ndarray = None
    hinge_inertia: float = 0.0


@dataclass
class PointMass:
    name: str
    pos: np.ndarray
    mass: float
    half: np.ndarray
    rot: np.ndarray

    def inertia(self) -> np.ndarray:
        a, b, c = 2 * self.half
        box = self.mass / 12 * np.diag([b * b + c * c, a * a + c * c, a * a + b * b])
        return self.rot @ box @ self.rot.T


def sanitize(name: str, taken: set[str]) -> str:
    base = re.sub(r"[^A-Za-z0-9_]", "_", name).strip("_") or "part"
    if base[0].isdigit():
        base = "p_" + base
    out, k = base, 1
    while out in taken:
        k += 1
        out = f"{base}_{k}"
    taken.add(out)
    return out


def collect_inputs(paths: list[str], recursive: bool) -> list[Path]:
    files: list[Path] = []
    for p in map(Path, paths):
        if p.is_dir():
            pattern = "**/*" if recursive else "*"
            files += sorted(f for f in p.glob(pattern) if f.suffix.lower() == ".stl" and f.is_file())
        elif p.is_file():
            files.append(p)
        else:
            raise SystemExit(f"error: {p} does not exist")
    if not files:
        raise SystemExit("error: no STL files found")
    return files


def guess_units(extent: float) -> str:
    # CAD tools export mm unless told otherwise; a part above 5 units is almost never metres.
    return "mm" if extent > 5.0 else "m"


def up_rotation(up: str) -> np.ndarray:
    """Rotation that brings the given CAD up axis onto +z."""
    return {
        "z": np.eye(3),
        "y": np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=float),
        "x": np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]], dtype=float),
    }[up]


def run_coacd(part: Part, threshold: float, mesh_dir: Path) -> list[str]:
    try:
        import coacd
    except ImportError as e:
        raise SystemExit("error: --collision coacd needs CoACD: pip install coacd") from e
    coacd.set_log_level("error")
    result = coacd.run_coacd(coacd.Mesh(part.verts, part.faces), threshold=threshold)
    names = []
    for i, piece in enumerate(result):
        v, f = np.asarray(piece[0], float), np.asarray(piece[1], np.int64)
        if len(f) < 4:
            continue
        name = f"{part.name}_col{i}"
        write_stl(mesh_dir / f"{name}.stl", v, f)
        names.append(name)
    return names


def parts_by_name(parts: list[Part], names, where: str) -> list[Part]:
    index = {p.name: p for p in parts}
    out = []
    for n in names or []:
        key = sanitize(n, set())
        if key not in index:
            raise SystemExit(f"error: {where} names part {n!r}, which is not an input; parts: {sorted(index)}")
        out.append(index[key])
    return out


def anchor_point(spec_pos, parts: list[Part], frame: Frame, axis_cad: np.ndarray, where: str) -> np.ndarray:
    """A spec position in the scaled, rotated CAD frame: a point, or the name of a part,
    which means the top of its bounding box along the axis."""
    if isinstance(spec_pos, str):
        part = parts_by_name(parts, [spec_pos], where)[0]
        lo, hi = part.verts.min(0), part.verts.max(0)
        centre = (lo + hi) / 2
        top = float((part.verts @ axis_cad).max())
        return centre + axis_cad * (top - centre @ axis_cad)
    if not (isinstance(spec_pos, list) and len(spec_pos) == 3):
        raise SystemExit(f"error: {where}: pos must be [x, y, z] or a part name")
    return frame.cad(spec_pos)


def body_mass_props(items: list[tuple[float, np.ndarray, np.ndarray]]):
    items = [it for it in items if it[0] > 0]
    if not items:
        return 0.0, np.zeros(3), np.zeros((3, 3))
    return combine(items)


# --------------------------------------------------------------------------- command line


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="*", help="STL files and/or directories of STL files")
    ap.add_argument("-o", "--out", default="mjcf_out", help="output directory (default: mjcf_out)")
    ap.add_argument("-s", "--spec", help="vehicle spec (TOML): rotors, control surfaces, IMU, cameras")
    ap.add_argument("--init-spec", choices=TEMPLATES, help="write a commented spec template and exit")
    ap.add_argument("-n", "--name", help="model name (default: from the spec, the part or the folder)")
    ap.add_argument("-r", "--recursive", action="store_true", help="search directories recursively")
    ap.add_argument("--mode", choices=["auto", "assembly", "separate"], default="auto",
                    help="assembly: one body; separate: one body per part (auto: assembly)")
    ap.add_argument("--units", choices=["auto", *UNIT_SCALE], help="units of the STL coordinates (default auto)")
    ap.add_argument("--up", choices=["z", "y", "x"], help="up axis of the CAD frame, rotated onto +z (default z)")
    ap.add_argument("--origin", choices=["cad", "com", "bottom", "center"],
                    help="body origin: CAD origin, centre of mass (default), bottom centre of the bbox, bbox centre")
    ap.add_argument("--mass", type=float, help="total mass in kg, split between parts by volume")
    ap.add_argument("--density", type=float, help="kg/m^3 when no mass is given (default 1240, PLA)")
    ap.add_argument("--part-mass", action="append", default=[], metavar="NAME=KG",
                    help="fix the mass of one part by file stem; repeatable")
    ap.add_argument("--shell-thickness", type=float,
                    help="wall thickness in m for open (non watertight) meshes (default 0.001)")
    ap.add_argument("--joint", choices=["free", "none"],
                    help="free (default): 6-DOF body (drones, loose objects); none: fixed to the world")
    ap.add_argument("--pos", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"),
                    help="placement of the model origin in the world (default: on the floor for the scene)")
    ap.add_argument("--collision", choices=["hull", "coacd", "box", "none"], help="collision shapes (default hull)")
    ap.add_argument("--coacd-threshold", type=float, default=0.05, help="CoACD concavity threshold (lower = more pieces)")
    ap.add_argument("--maxhullvert", type=int, default=64, help="vertex limit of each collision hull")
    ap.add_argument("--friction", type=float, default=0.8)
    ap.add_argument("--rgba", type=float, nargs=4, default=None, help="one colour for every part")
    ap.add_argument("--no-scene", action="store_true", help="do not write scene.xml (floor + light)")
    ap.add_argument("--no-check", action="store_true", help="skip the MuJoCo load, drop and actuator tests")
    args = ap.parse_args(argv)
    if args.init_spec:
        return args
    if not args.inputs:
        ap.error("give STL files or directories (or --init-spec)")
    return args


# --------------------------------------------------------------------------- conversion steps


def write_template(kind: str, out: str) -> Path:
    """--init-spec: copy a commented spec template next to the user's files."""
    path = Path(out if out.endswith(".toml") else f"{kind}.toml")
    if path.exists():
        raise SystemExit(f"error: {path} exists; not overwriting it")
    path.write_text((TEMPLATE_DIR / f"{kind}.toml").read_text())
    log(f"Wrote {path}: edit it, then run with --spec {path}")
    return path


def model_names(args, spec: dict, files: list[Path]) -> tuple[str, str]:
    """Name of the model and of its root body."""
    vtype = spec.get("vehicle", {}).get("type", "generic")
    if args.name:
        model_name = sanitize(args.name, set())
    elif VEHICLE_TYPES.get(vtype):
        model_name = VEHICLE_TYPES[vtype]
    elif len(files) == 1:
        model_name = sanitize(files[0].stem, set())
    else:
        first = Path(args.inputs[0])
        model_name = sanitize(first.resolve().stem if first.is_dir() else "assembly", set())
    return model_name, VEHICLE_TYPES.get(vtype) or model_name


def load_parts(args, files: list[Path]) -> tuple[list[Part], Frame]:
    """Steps 1 and 2: read every STL, bring it to metres and z up, and repair it."""
    raw = [(f, read_stl(f)) for f in files]
    extent = max(float((t.reshape(-1, 3).max(0) - t.reshape(-1, 3).min(0)).max()) for _, t in raw)
    units = args.units
    if units == "auto":
        units = guess_units(extent)
        log(f"Units: largest extent is {extent:.4g}, assuming {units}. Pass --units to override.")
    frame = Frame(UNIT_SCALE[units], up_rotation(args.up))

    taken: set[str] = set()
    parts: list[Part] = []
    for f, tris in raw:
        log(f"Part {f.name}: {len(tris)} faces")
        tris = (tris * frame.scale) @ frame.rot.T
        verts, faces, rep = clean(tris)
        name = sanitize(f.stem, taken)
        if rep.degenerate or rep.duplicate:
            log(f"  removed {rep.degenerate} degenerate and {rep.duplicate} duplicate faces")
        if rep.reoriented:
            log(f"  reoriented {rep.reoriented} faces to a consistent winding")
        if rep.flipped:
            log("  normals pointed inwards; flipped them outwards")
        if not rep.watertight:
            warn(f"not watertight ({rep.boundary_edges} open edges, {rep.nonmanifold_edges} non-manifold edges); "
                 f"inertia uses a {args.shell_thickness * 1000:g} mm shell")
        if len(faces) > 200_000:
            warn(f"{len(faces)} faces is heavy for rendering; consider decimating in CAD/MeshLab")
        parts.append(Part(name, f, verts, faces, rep))
    return parts, frame


def apply_spec(spec: dict, parts: list[Part], frame: Frame) -> dict:
    """Step 3: read rotors, surfaces and point masses from the spec, and mark which
    parts spin with a rotor or swing with a surface."""
    rotor_model = {**ROTOR_DEFAULTS, **spec.get("rotor_model", {})}
    servo = {**SERVO_DEFAULTS, **spec.get("servo", {})}
    rotors: list[Rotor] = []
    for i, r in enumerate(spec.get("rotor", []), start=1):
        where = f"rotor {i}"
        axis_cad = frame.direction(r.get("axis", [0, 0, 1]))
        if r.get("spin") not in ("cw", "ccw"):
            raise SystemExit(f"error: {where}: spin must be \"cw\" or \"ccw\"")
        hub = anchor_point(r.get("pos"), parts, frame, axis_cad, where)
        offset = r.get("offset", 0)
        hub = hub + (axis_cad * offset * frame.scale if np.isscalar(offset) else frame.cad(offset))
        rotors.append(Rotor(i, hub, axis_cad, 1 if r["spin"] == "ccw" else -1,
                            parts_by_name(parts, r.get("parts"), where)))
    surfaces: list[Surface] = []
    for i, s_ in enumerate(spec.get("surface", []), start=1):
        name = sanitize(s_.get("name", f"surface_{i}"), set())
        where = f"surface {name}"
        if "hinge" in s_:
            p1, p2 = s_["hinge"]
            pivot, axis = frame.cad(p1), unit(frame.cad(p2) - frame.cad(p1))
        elif "pivot" in s_ and "axis" in s_:
            pivot, axis = frame.cad(s_["pivot"]), frame.direction(s_["axis"])
        else:
            raise SystemExit(f"error: {where}: give hinge = [p1, p2], or pivot and axis")
        sparts = parts_by_name(parts, s_.get("parts"), where)
        if not sparts:
            raise SystemExit(f"error: {where}: list the parts that move with it")
        surfaces.append(Surface(name, pivot, axis, sparts, int(s_.get("servo_index", i)),
                                float(s_.get("range", servo["range"]))))
    owners: dict[str, str] = {}
    for tag, group in [(f"rotor{r.index}", r.parts) for r in rotors] + [(f"surface:{s.name}", s.parts) for s in surfaces]:
        for p in group:
            if p.name in owners:
                raise SystemExit(f"error: part {p.name} is listed by both {owners[p.name]} and {tag}")
            owners[p.name] = tag
            p.owner = tag
    point_masses = []
    for i, pm in enumerate(spec.get("point_mass", []), start=1):
        if "pos" not in pm or "mass" not in pm:
            raise SystemExit(f"error: point_mass {i} needs pos and mass")
        half = np.abs(frame.rot @ (np.asarray(pm.get("size", [0, 0, 0]), float) * frame.scale)) / 2
        point_masses.append(PointMass(sanitize(pm.get("name", f"mass_{i}"), set()), frame.cad(pm["pos"]),
                                      float(pm["mass"]), half, np.eye(3)))
    return dict(type=spec.get("vehicle", {}).get("type", "generic"), rotors=rotors, surfaces=surfaces,
                point_masses=point_masses, rotor_model=rotor_model, servo=servo,
                diameter=rotor_model.get("diameter"))


def assign_masses(args, spec: dict, parts: list[Part], point_masses: list[PointMass]) -> None:
    """Step 4: fixed masses first, then the rest of the total by volume, or the density."""
    fixed = {}
    for item in args.part_mass:
        key, _, val = item.partition("=")
        fixed[sanitize(key, set())] = float(val)
    for key, val in spec.get("parts", {}).items():
        fixed.setdefault(sanitize(key, set()), float(val))
    for p in parts:
        p.props = mass_props(p.verts, p.faces, p.report.watertight, args.shell_thickness)
        if p.props.measure <= 0:
            raise SystemExit(f"error: {p.source.name} has no volume or area")
    unknown = set(fixed) - {p.name for p in parts}
    if unknown:
        raise SystemExit(f"error: fixed masses name {sorted(unknown)}, which match no part ({[p.name for p in parts]})")
    free_parts = [p for p in parts if p.name not in fixed]
    for p in parts:
        if p.name in fixed:
            p.mass = fixed[p.name]
    point_total = sum(pm.mass for pm in point_masses)
    if args.mass is not None:
        left = args.mass - sum(fixed.values()) - point_total
        if free_parts and left <= 0:
            raise SystemExit("error: fixed part masses and point masses use up the whole mass")
        total_measure = sum(p.props.measure for p in free_parts)
        for p in free_parts:
            p.mass = left * p.props.measure / total_measure
    else:
        for p in free_parts:
            p.mass = args.density * p.props.measure


def place_origin(args, mode: str, parts: list[Part], vehicle: dict, frame: Frame,
                 mesh_dir: Path) -> tuple[list[list[Part]], list[np.ndarray]]:
    """Step 5: pick the body origin, move everything into the model frame, and write
    the cleaned meshes there."""
    point_masses = vehicle["point_masses"]

    def origin_of(group: list[Part], with_points: bool) -> np.ndarray:
        if args.origin == "cad":
            return np.zeros(3)
        if args.origin == "com":
            items = [(p.mass, p.props.com, np.zeros((3, 3))) for p in group]
            if with_points:
                items += [(pm.mass, pm.pos, np.zeros((3, 3))) for pm in point_masses]
            return combine(items)[1]
        pts = np.vstack([p.verts for p in group])
        lo, hi = pts.min(0), pts.max(0)
        c = (lo + hi) / 2
        return np.array([c[0], c[1], lo[2]]) if args.origin == "bottom" else c

    groups = [parts] if mode == "assembly" else [[p] for p in parts]
    origins = [origin_of(g, mode == "assembly") for g in groups]
    if mode == "assembly":
        o = origins[0]
        frame.origin = o
        for r in vehicle["rotors"]:
            r.hub = r.hub - o
        for s_ in vehicle["surfaces"]:
            s_.pivot = s_.pivot - o
        for pm in point_masses:
            pm.pos = pm.pos - o
    for group, o in zip(groups, origins):
        for p in group:
            p.verts = p.verts - o
            p.props.com = p.props.com - o
            write_stl(mesh_dir / f"{p.name}.stl", p.verts, p.faces)
            if args.collision == "coacd" and p.owner == "root":
                p.collision_meshes = run_coacd(p, args.coacd_threshold, mesh_dir)
                log(f"  {p.name}: CoACD made {len(p.collision_meshes)} convex pieces")
    return groups, origins


def inertia_of(p: Part) -> np.ndarray:
    return p.props.unit_inertia * (p.mass / p.props.measure)


def moving_bodies(vehicle: dict) -> None:
    """Step 6a: mass, centre of mass and inertia of every rotor and surface, and their
    inertia about the spin axis or the hinge."""
    rotor_model = vehicle["rotor_model"]
    for r in vehicle["rotors"]:
        if r.parts:
            r.mass, r.com, r.inertia = combine([(p.mass, p.props.com, inertia_of(p)) for p in r.parts])
        else:
            if vehicle["diameter"] is None:
                vehicle["diameter"] = 0.127
                warn("rotor_model.diameter is not set; using 0.127 m (5 inch) for the prop discs")
            diameter = vehicle["diameter"]
            m, a = float(rotor_model["prop_mass"]), r.axis
            # Disc of thickness d/20: a zero thickness sits exactly on MuJoCo's A + B >= C limit.
            h = diameter / 20
            ax, perp = m * diameter ** 2 / 8, m * diameter ** 2 / 16 + m * h * h / 12
            r.mass, r.com = m, r.hub.copy()
            r.inertia = perp * (np.eye(3) - np.outer(a, a)) + ax * np.outer(a, a)
        r.axial_inertia = float(r.axis @ shift_inertia(r.mass, r.com, r.inertia, r.hub) @ r.axis)
    for s_ in vehicle["surfaces"]:
        s_.mass, s_.com, s_.inertia = combine([(p.mass, p.props.com, inertia_of(p)) for p in s_.parts])
        s_.hinge_inertia = float(s_.axis @ shift_inertia(s_.mass, s_.com, s_.inertia, s_.pivot) @ s_.axis)


def build_bodies(mode: str, groups, origins, point_masses: list[PointMass], root_name: str) -> list[dict]:
    """Step 6b: the fixed body or bodies, with the parts that neither spin nor swing."""
    bodies = []
    for group, o in zip(groups, origins):
        root_parts = [p for p in group if p.owner == "root"]
        items = [(p.mass, p.props.com, inertia_of(p)) for p in root_parts]
        if mode == "assembly":
            items += [(pm.mass, pm.pos, pm.inertia()) for pm in point_masses]
        mass, com, inertia = body_mass_props(items)
        if mass <= 0:
            raise SystemExit("error: the root body has no mass: every part is a rotor or a surface")
        bottom = min(p.verts[:, 2].min() for p in group)
        name = root_name if mode == "assembly" else group[0].name
        pos = o if mode == "separate" else np.zeros(3)
        bodies.append(dict(name=name, pos=pos, mass=mass, com=com, inertia=inertia, parts=root_parts, bottom=bottom))
    return bodies


def imu_and_cameras(spec: dict, frame: Frame, bodies: list[dict], mode: str):
    """Step 6c: IMU site (default at the centre of mass) and cameras in the model frame."""
    imu = frame.point(spec["imu"]["pos"]) if "imu" in spec else (bodies[0]["com"] if mode == "assembly" else None)
    cameras = []
    for i, c in enumerate(spec.get("camera", []), start=1):
        look, up = frame.direction(c.get("look", [1, 0, 0])), frame.direction(c.get("up", [0, 0, 1]))
        right = unit(np.cross(look, up))
        up = np.cross(right, look)
        t = np.radians(c.get("uptilt", 0.0))
        look, up = np.cos(t) * look + np.sin(t) * up, np.cos(t) * up - np.sin(t) * look
        right = unit(np.cross(look, up))
        cameras.append(dict(name=sanitize(c.get("name", f"camera_{i}"), set()), pos=frame.point(c["pos"]),
                            xyaxes=np.concatenate([right, np.cross(right, look)]), fovy=c.get("fovy", 90)))
    return imu, cameras


def write_outputs(args, out: Path, model_name: str, parts, bodies, vehicle: dict, mode: str) -> Path:
    """Steps 7 to 10: the model file, and the scene with a floor where the model rests
    on it (a free body starts 5 cm up)."""
    diameter = vehicle["diameter"]
    floor_lift = max(-(b["pos"][2] + b["bottom"]) for b in bodies)
    for r in vehicle["rotors"]:
        if diameter:
            floor_lift = max(floor_lift, -(r.hub[2] - diameter / 2 * np.linalg.norm(np.cross(r.axis, [0, 0, 1]))))

    def render(scene: bool) -> str:
        if args.pos is not None:
            shift = np.asarray(args.pos)
        elif scene:
            shift = np.array([0, 0, floor_lift + (0.05 if args.joint == "free" else 0.0)])
        else:
            shift = np.zeros(3)
        return build_xml(model_name, parts, args, bodies, vehicle, shift, scene, mode)

    model_path = out / f"{model_name}.xml"
    model_path.write_text(render(False))
    log(f"Wrote {model_path}")
    if not args.no_scene:
        (out / "scene.xml").write_text(render(True))
        log(f"Wrote {out / 'scene.xml'}")
    return model_path


def print_summary(mode: str, parts: list[Part], bodies: list[dict], vehicle: dict) -> None:
    point_masses = vehicle["point_masses"]
    total = sum(p.mass for p in parts) + sum(pm.mass for pm in point_masses)
    log(f"Mode {mode}, {len(parts)} part(s), {len(bodies)} body(ies), total mass {total:.6g} kg")
    for p in parts:
        lo, hi = p.verts.min(0), p.verts.max(0)
        kind = "volume" if p.report.watertight else "shell"
        owner = "" if p.owner == "root" else f"  -> {p.owner}"
        log(f"  {p.name:24s} {p.mass:10.6g} kg  size {fmt((hi - lo) * 1000)} mm  ({kind}){owner}")
    for pm in point_masses:
        log(f"  {pm.name:24s} {pm.mass:10.6g} kg  point mass at {fmt(pm.pos * 1000)} mm")
    for r in vehicle["rotors"]:
        log(f"  rotor {r.index}: hub {fmt(r.hub * 1000)} mm, axis {fmt(r.axis)}, {'ccw' if r.spin > 0 else 'cw'}, "
            f"spinning mass {r.mass:.4g} kg, axial inertia {r.axial_inertia:.4g} kg m^2")
    for s_ in vehicle["surfaces"]:
        log(f"  surface {s_.name}: pivot {fmt(s_.pivot * 1000)} mm, axis {fmt(s_.axis)}, mass {s_.mass:.4g} kg, "
            f"servo {s_.servo_index}")


def convert(args) -> Path:
    """Run every step. Each step is one function above, in this order."""
    if args.init_spec:
        return write_template(args.init_spec, args.out)

    # Step 0: options from the command line, then the spec, then the defaults
    spec = load_spec(args.spec)
    resolve(args, spec)
    files = collect_inputs(args.inputs, args.recursive)
    out = Path(args.out)
    mesh_dir = out / "meshes"
    mesh_dir.mkdir(parents=True, exist_ok=True)
    mode = args.mode if args.mode != "auto" else "assembly"
    if spec and mode == "separate":
        raise SystemExit("error: a vehicle spec builds one vehicle; it cannot be used with --mode separate")
    model_name, root_name = model_names(args, spec, files)

    parts, frame = load_parts(args, files)                                    # steps 1 and 2
    vehicle = apply_spec(spec, parts, frame)                                  # step 3
    assign_masses(args, spec, parts, vehicle["point_masses"])                 # step 4
    groups, origins = place_origin(args, mode, parts, vehicle, frame, mesh_dir)  # step 5
    moving_bodies(vehicle)                                                    # step 6
    bodies = build_bodies(mode, groups, origins, vehicle["point_masses"], root_name)
    vehicle["root"] = root_name
    vehicle["imu"], vehicle["cameras"] = imu_and_cameras(spec, frame, bodies, mode)
    check_vehicle(vehicle)

    model_path = write_outputs(args, out, model_name, parts, bodies, vehicle, mode)  # steps 7 to 10
    print_summary(mode, parts, bodies, vehicle)
    if not args.no_check:                                                     # step 11
        check(model_path, out / "scene.xml" if not args.no_scene else None, bodies, vehicle, args)
    return model_path


def main(argv=None) -> None:
    args = parse_args(argv)
    convert(args)


if __name__ == "__main__":
    main()
