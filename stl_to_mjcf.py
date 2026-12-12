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

Only numpy and mujoco are required. Run with -h for all options.
"""

from __future__ import annotations

import argparse
import re
import struct
import sys
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

UNIT_SCALE = {"m": 1.0, "cm": 0.01, "mm": 0.001, "in": 0.0254}
PALETTE = [
    (0.80, 0.80, 0.78), (0.95, 0.45, 0.12), (0.20, 0.45, 0.80), (0.30, 0.65, 0.35),
    (0.75, 0.30, 0.55), (0.85, 0.75, 0.25), (0.35, 0.70, 0.75), (0.55, 0.40, 0.30),
]


def log(msg: str) -> None:
    print(msg, flush=True)


def warn(msg: str) -> None:
    print(f"  WARNING: {msg}", flush=True)


# --------------------------------------------------------------------------- STL I/O


def read_stl(path: Path) -> np.ndarray:
    """Return triangles as an (n, 3, 3) float64 array. Handles binary and ASCII STL."""
    data = path.read_bytes()
    if len(data) >= 84:
        (count,) = struct.unpack_from("<I", data, 80)
        if 84 + 50 * count == len(data):
            rec = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
            tris = np.frombuffer(data, dtype=rec, count=count, offset=84)["v"]
            return tris.astype(np.float64)
    text = data.decode("ascii", errors="ignore")
    if "vertex" not in text:
        raise ValueError(f"{path}: neither a valid binary STL nor an ASCII STL")
    num = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
    verts = re.findall(rf"vertex\s+({num})\s+({num})\s+({num})", text)
    if len(verts) % 3:
        raise ValueError(f"{path}: ASCII STL has {len(verts)} vertices, not a multiple of 3")
    return np.asarray(verts, dtype=np.float64).reshape(-1, 3, 3)


def write_stl(path: Path, verts: np.ndarray, faces: np.ndarray) -> None:
    """Write a binary STL."""
    tris = verts[faces].astype(np.float32)
    normals = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.divide(normals, lengths, out=np.zeros_like(normals), where=lengths > 0)
    rec = np.zeros(len(faces), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
    rec["n"] = normals
    rec["v"] = tris
    with open(path, "wb") as f:
        f.write(b"stl_to_mjcf".ljust(80, b" "))
        f.write(struct.pack("<I", len(faces)))
        f.write(rec.tobytes())


# --------------------------------------------------------------------------- cleaning


@dataclass
class MeshReport:
    raw_faces: int = 0
    degenerate: int = 0
    duplicate: int = 0
    boundary_edges: int = 0
    nonmanifold_edges: int = 0
    reoriented: int = 0
    flipped: bool = False
    components: int = 1

    @property
    def watertight(self) -> bool:
        return self.boundary_edges == 0 and self.nonmanifold_edges == 0


def weld(tris: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Merge vertices that coincide up to a tolerance relative to the mesh size."""
    pts = tris.reshape(-1, 3)
    diag = float(np.linalg.norm(pts.max(0) - pts.min(0))) or 1.0
    tol = diag * 1e-8
    keys = np.round(pts / tol).astype(np.int64)
    _, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    return pts[first], inverse.reshape(-1, 3)


def edge_faces(faces: np.ndarray) -> dict[tuple[int, int], list[int]]:
    table: dict[tuple[int, int], list[int]] = defaultdict(list)
    for fi, (a, b, c) in enumerate(faces.tolist()):
        for u, v in ((a, b), (b, c), (c, a)):
            table[(u, v) if u < v else (v, u)].append(fi)
    return table


def make_orientation_consistent(faces: np.ndarray, table) -> tuple[np.ndarray, int, int]:
    """Flood-fill across manifold edges so that neighbours traverse a shared edge in
    opposite directions. Returns faces, number of faces flipped, number of components."""
    faces = faces.copy()
    n = len(faces)
    neighbours: list[list[int]] = [[] for _ in range(n)]
    for fs in table.values():
        if len(fs) == 2:
            neighbours[fs[0]].append(fs[1])
            neighbours[fs[1]].append(fs[0])

    def directed(f):
        a, b, c = faces[f]
        return {(a, b), (b, c), (c, a)}

    seen = np.zeros(n, dtype=bool)
    flipped = components = 0
    for start in range(n):
        if seen[start]:
            continue
        components += 1
        seen[start] = True
        queue = deque([start])
        while queue:
            f = queue.popleft()
            df = directed(f)
            for g in neighbours[f]:
                if seen[g]:
                    continue
                if df & directed(g):  # same directed edge: g runs the wrong way
                    faces[g] = faces[g][::-1]
                    flipped += 1
                seen[g] = True
                queue.append(g)
    return faces, flipped, components


def clean(tris: np.ndarray) -> tuple[np.ndarray, np.ndarray, MeshReport]:
    rep = MeshReport(raw_faces=len(tris))
    verts, faces = weld(tris)

    # Degenerate faces: a repeated vertex after welding. Zero-area slivers with three
    # distinct vertices stay, since they can be what closes a seam; they add no volume.
    bad = (faces[:, 0] == faces[:, 1]) | (faces[:, 1] == faces[:, 2]) | (faces[:, 0] == faces[:, 2])
    rep.degenerate = int(bad.sum())
    faces = faces[~bad]

    # Duplicate faces (same vertex set, any order).
    _, keep = np.unique(np.sort(faces, axis=1), axis=0, return_index=True)
    rep.duplicate = len(faces) - len(keep)
    faces = faces[np.sort(keep)]
    if len(faces) == 0:
        raise ValueError("no faces left after cleaning")

    table = edge_faces(faces)
    counts = np.fromiter((len(v) for v in table.values()), dtype=np.int64)
    rep.boundary_edges = int((counts == 1).sum())
    rep.nonmanifold_edges = int((counts > 2).sum())

    faces, rep.reoriented, rep.components = make_orientation_consistent(faces, table)

    # Outward normals: a closed surface must enclose a positive volume. Fix each
    # connected component on its own, since parts may be exported inside out separately.
    if rep.watertight:
        labels = component_labels(len(faces), table)
        for comp in np.unique(labels):
            sel = labels == comp
            t = verts[faces[sel]]
            vol = np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() / 6.0
            if vol < 0:
                faces[sel] = faces[sel][:, ::-1]
                rep.flipped = True

    used = np.unique(faces)
    remap = np.full(len(verts), -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    return verts[used], remap[faces], rep


def component_labels(n: int, table) -> np.ndarray:
    parent = np.arange(n)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for fs in table.values():
        r = find(fs[0])
        for g in fs[1:]:
            parent[find(g)] = r
    return np.array([find(i) for i in range(n)])


# --------------------------------------------------------------------------- mass properties


@dataclass
class MassProps:
    measure: float          # volume (closed) or area * thickness (open), in m^3
    com: np.ndarray         # centre of mass in the mesh frame
    unit_inertia: np.ndarray  # inertia about the com for unit density, 3x3


def mass_props(verts: np.ndarray, faces: np.ndarray, closed: bool, thickness: float) -> MassProps:
    t = verts[faces]
    a, b, c = t[:, 0], t[:, 1], t[:, 2]
    s = a + b + c
    outer = lambda x: np.einsum("ni,nj->nij", x, x)  # noqa: E731
    if closed:
        # Signed tetrahedra against the origin.
        w = np.einsum("ij,ij->i", a, np.cross(b, c)) / 6.0
        measure = w.sum()
        com = (w[:, None] * s).sum(0) / 4.0 / measure
        cov = (w[:, None, None] * (outer(a) + outer(b) + outer(c) + outer(s))).sum(0) / 20.0
    else:
        # Thin shell: area-weighted triangles times a wall thickness.
        w = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1) * thickness
        measure = w.sum()
        com = (w[:, None] * s).sum(0) / 3.0 / measure
        cov = (w[:, None, None] * (outer(a) + outer(b) + outer(c) + outer(s))).sum(0) / 12.0
    cov = cov - measure * np.outer(com, com)
    inertia = np.trace(cov) * np.eye(3) - cov
    return MassProps(float(measure), com, inertia)


def combine(parts: list[tuple[float, np.ndarray, np.ndarray]]) -> tuple[float, np.ndarray, np.ndarray]:
    """Combine (mass, com, inertia about com) tuples with the parallel axis theorem."""
    total = sum(m for m, _, _ in parts)
    com = sum(m * c for m, c, _ in parts) / total
    inertia = np.zeros((3, 3))
    for m, c, i in parts:
        d = c - com
        inertia += i + m * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
    return total, com, inertia


# --------------------------------------------------------------------------- model building


@dataclass
class Part:
    name: str
    source: Path
    verts: np.ndarray
    faces: np.ndarray
    report: MeshReport
    props: MassProps | None = None
    mass: float = 0.0
    collision_meshes: list[str] = field(default_factory=list)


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


def fmt(v) -> str:
    return " ".join(f"{x:.9g}" for x in np.atleast_1d(v))


def oriented_box(verts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Smaller of the axis-aligned box and the box on the principal axes of the
    vertices: centre, half sizes, quaternion."""
    mean = verts.mean(0)
    _, _, vt = np.linalg.svd(verts - mean, full_matrices=False)
    pca = vt.T
    if np.linalg.det(pca) < 0:
        pca[:, 2] *= -1
    best = None
    for rot in (np.eye(3), pca):
        local = verts @ rot
        lo, hi = local.min(0), local.max(0)
        vol = float(np.prod(hi - lo))
        if best is None or vol < best[0] * (1 - 1e-6):
            best = (vol, rot, lo, hi)
    _, rot, lo, hi = best
    centre = rot @ ((lo + hi) / 2)
    half = np.maximum((hi - lo) / 2, 1e-5)
    return centre, half, mat_to_quat(rot)


def mat_to_quat(r: np.ndarray) -> np.ndarray:
    import mujoco

    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, r.flatten())
    return q


def run_coacd(part: Part, threshold: float, mesh_dir: Path, prefix: str) -> list[str]:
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
        name = f"{prefix}{part.name}_col{i}"
        write_stl(mesh_dir / f"{name}.stl", v, f)
        names.append(name)
    return names


def build_xml(model_name, parts, args, mesh_rel, bodies, scene: bool) -> str:
    L = []
    L.append('<?xml version="1.0" encoding="utf-8"?>')
    L.append(f"<!-- Generated by stl_to_mjcf.py from: {', '.join(p.source.name for p in parts)} -->")
    L.append(f"<!-- Units SI, z up. Mass {sum(p.mass for p in parts):.6g} kg. Collision: {args.collision}. -->")
    L.append(f'<mujoco model="{model_name}">')
    L.append(f'  <compiler angle="radian" meshdir="{mesh_rel}" autolimits="true"/>')
    if scene:
        L.append('  <option timestep="0.002" integrator="implicitfast"/>')
        L.append('  <visual><headlight diffuse="0.6 0.6 0.6" ambient="0.3 0.3 0.3"/><global azimuth="135" elevation="-25"/></visual>')
    L.append("  <default>")
    L.append(f'    <default class="{model_name}">')
    L.append('      <default class="visual"><geom type="mesh" contype="0" conaffinity="0" group="2" density="0"/></default>')
    L.append(f'      <default class="collision"><geom group="3" density="0" friction="{args.friction} 0.005 0.0001" '
             'rgba="0.9 0.25 0.25 0.35"/></default>')
    L.append("    </default>")
    L.append("  </default>")
    L.append("  <asset>")
    if scene:
        L.append('    <texture name="grid" type="2d" builtin="checker" rgb1="0.25 0.27 0.3" rgb2="0.3 0.32 0.36" width="512" height="512"/>')
        L.append('    <material name="grid" texture="grid" texrepeat="1 1" texuniform="true" reflectance="0.1"/>')
    for i, p in enumerate(parts):
        rgb = args.rgba[:3] if args.rgba else PALETTE[i % len(PALETTE)]
        alpha = args.rgba[3] if args.rgba else 1.0
        L.append(f'    <material name="{p.name}_mat" rgba="{fmt(rgb)} {alpha:g}" specular="0.3" shininess="0.4"/>')
    for p in parts:
        inertia = "" if p.report.watertight else ' inertia="shell"'
        L.append(f'    <mesh name="{p.name}" file="{p.name}.stl"{inertia}/>')
        for c in p.collision_meshes:
            L.append(f'    <mesh name="{c}" file="{c}.stl" maxhullvert="{args.maxhullvert}"/>')
    L.append("  </asset>")
    L.append("  <worldbody>")
    if scene:
        L.append('    <light pos="0 0 4" dir="0 0 -1" directional="true"/>')
        L.append('    <geom name="floor" type="plane" size="0 0 0.05" material="grid"/>')
    for body in bodies:
        L += body
    L.append("  </worldbody>")
    L.append("</mujoco>")
    return "\n".join(L) + "\n"


def geom_lines(p: Part, args, indent: str) -> list[str]:
    out = [f'{indent}<geom name="{p.name}_visual" class="visual" mesh="{p.name}" material="{p.name}_mat"/>']
    if args.collision == "hull":
        out.append(f'{indent}<geom name="{p.name}_collision" class="collision" type="mesh" mesh="{p.name}"/>')
    elif args.collision == "coacd":
        for c in p.collision_meshes:
            out.append(f'{indent}<geom name="{c}" class="collision" type="mesh" mesh="{c}"/>')
    elif args.collision == "box":
        centre, half, quat = oriented_box(p.verts)
        out.append(f'{indent}<geom name="{p.name}_collision" class="collision" type="box" '
                   f'pos="{fmt(centre)}" size="{fmt(half)}" quat="{fmt(quat)}"/>')
    return out


def body_lines(name, pos, mass, com, inertia, geoms, args, cls) -> list[str]:
    ii = inertia
    full = fmt([ii[0, 0], ii[1, 1], ii[2, 2], ii[0, 1], ii[0, 2], ii[1, 2]])
    out = [f'    <body name="{name}" pos="{fmt(pos)}" childclass="{cls}">']
    if args.joint == "free":
        out.append(f'      <freejoint name="{name}_root"/>')
    out.append(f'      <inertial pos="{fmt(com)}" mass="{mass:.9g}" fullinertia="{full}"/>')
    out.append(f'      <site name="{name}_origin" type="sphere" size="0.003" group="4" rgba="1 0.8 0 1"/>')
    out += geoms
    out.append("    </body>")
    return out


# --------------------------------------------------------------------------- main


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="STL files and/or directories of STL files")
    ap.add_argument("-o", "--out", default="mjcf_out", help="output directory (default: mjcf_out)")
    ap.add_argument("-n", "--name", help="model name (default: the single part or the folder name)")
    ap.add_argument("-r", "--recursive", action="store_true", help="search directories recursively")
    ap.add_argument("--mode", choices=["auto", "assembly", "separate"], default="auto",
                    help="assembly: one body; separate: one body per part (auto: assembly)")
    ap.add_argument("--units", choices=["auto", *UNIT_SCALE], default="auto", help="units of the STL coordinates")
    ap.add_argument("--up", choices=["z", "y", "x"], default="z", help="up axis of the CAD frame (rotated onto +z)")
    ap.add_argument("--origin", choices=["cad", "com", "bottom", "center"], default="com",
                    help="body origin: CAD origin, centre of mass, bottom centre of the bbox, bbox centre")
    mass = ap.add_mutually_exclusive_group()
    mass.add_argument("--mass", type=float, help="total mass in kg, split between parts by volume")
    mass.add_argument("--density", type=float, default=1240.0, help="kg/m^3 (default 1240, PLA)")
    ap.add_argument("--part-mass", action="append", default=[], metavar="NAME=KG",
                    help="fix the mass of one part by file stem; repeatable")
    ap.add_argument("--shell-thickness", type=float, default=0.001,
                    help="wall thickness in m for open (non watertight) meshes (default 0.001)")
    ap.add_argument("--joint", choices=["free", "none"], default="free",
                    help="free: 6-DOF body (drones, loose objects); none: fixed to the world")
    ap.add_argument("--pos", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"),
                    help="placement of the model origin in the world (default: on the floor for --scene)")
    ap.add_argument("--collision", choices=["hull", "coacd", "box", "none"], default="hull")
    ap.add_argument("--coacd-threshold", type=float, default=0.05, help="CoACD concavity threshold (lower = more pieces)")
    ap.add_argument("--maxhullvert", type=int, default=64, help="vertex limit of each collision hull")
    ap.add_argument("--friction", type=float, default=0.8)
    ap.add_argument("--rgba", type=float, nargs=4, default=None, help="one colour for every part")
    ap.add_argument("--no-scene", action="store_true", help="do not write scene.xml (floor + light)")
    ap.add_argument("--no-check", action="store_true", help="skip the MuJoCo load and drop test")
    return ap.parse_args(argv)


def convert(args) -> Path:
    files = collect_inputs(args.inputs, args.recursive)
    out = Path(args.out)
    mesh_dir = out / "meshes"
    mesh_dir.mkdir(parents=True, exist_ok=True)

    mode = args.mode if args.mode != "auto" else "assembly"
    if args.name:
        model_name = sanitize(args.name, set())
    elif len(files) == 1:
        model_name = sanitize(files[0].stem, set())
    else:
        model_name = sanitize(Path(args.inputs[0]).resolve().stem if Path(args.inputs[0]).is_dir() else "assembly", set())

    raw = [(f, read_stl(f)) for f in files]
    extent = max(float((t.reshape(-1, 3).max(0) - t.reshape(-1, 3).min(0)).max()) for _, t in raw)
    units = args.units
    if units == "auto":
        units = guess_units(extent)
        log(f"Units: largest extent is {extent:.4g}, assuming {units}. Pass --units to override.")
    scale = UNIT_SCALE[units]
    rot = up_rotation(args.up)

    taken: set[str] = set()
    parts: list[Part] = []
    for f, tris in raw:
        log(f"Part {f.name}: {len(tris)} faces")
        tris = (tris * scale) @ rot.T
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

    # Mass properties per part.
    fixed = {}
    for item in args.part_mass:
        key, _, val = item.partition("=")
        fixed[sanitize(key, set())] = float(val)
    for p in parts:
        p.props = mass_props(p.verts, p.faces, p.report.watertight, args.shell_thickness)
        if p.props.measure <= 0:
            raise SystemExit(f"error: {p.source.name} has no volume or area")
    unknown = set(fixed) - {p.name for p in parts}
    if unknown:
        raise SystemExit(f"error: --part-mass names {sorted(unknown)} match no part ({[p.name for p in parts]})")
    free_parts = [p for p in parts if p.name not in fixed]
    for p in parts:
        if p.name in fixed:
            p.mass = fixed[p.name]
    if args.mass is not None:
        left = args.mass - sum(fixed.values())
        if left <= 0 and free_parts:
            raise SystemExit("error: --part-mass values use up the whole --mass")
        total_measure = sum(p.props.measure for p in free_parts)
        for p in free_parts:
            p.mass = left * p.props.measure / total_measure
    else:
        for p in free_parts:
            p.mass = args.density * p.props.measure

    # Origin of each body, in the (scaled, rotated) CAD frame.
    def origin_of(group: list[Part]) -> np.ndarray:
        if args.origin == "cad":
            return np.zeros(3)
        if args.origin == "com":
            return combine([(p.mass, p.props.com, np.zeros((3, 3))) for p in group])[1]
        pts = np.vstack([p.verts for p in group])
        lo, hi = pts.min(0), pts.max(0)
        c = (lo + hi) / 2
        return np.array([c[0], c[1], lo[2]]) if args.origin == "bottom" else c

    groups = [parts] if mode == "assembly" else [[p] for p in parts]
    floor_lift = 0.0
    bodies = []
    for group in groups:
        o = origin_of(group)
        for p in group:
            p.verts = p.verts - o
            p.props.com = p.props.com - o
            write_stl(mesh_dir / f"{p.name}.stl", p.verts, p.faces)
            if args.collision == "coacd":
                p.collision_meshes = run_coacd(p, args.coacd_threshold, mesh_dir, "")
                log(f"  {p.name}: CoACD made {len(p.collision_meshes)} convex pieces")
        mass, com, inertia = combine([(p.mass, p.props.com, p.props.unit_inertia * (p.mass / p.props.measure))
                                      for p in group])
        bottom = min(p.verts[:, 2].min() for p in group)
        name = model_name if mode == "assembly" else group[0].name
        pos = o if mode == "separate" else np.zeros(3)
        geoms = [g for p in group for g in geom_lines(p, args, "      ")]
        bodies.append((name, pos, mass, com, inertia, geoms, bottom))
        floor_lift = max(floor_lift, -(pos[2] + bottom))

    # Model file: placed at --pos or the origin. Scene file: on the floor, dropped from 5 cm.
    def render(scene: bool) -> str:
        if args.pos is not None:
            shift = np.asarray(args.pos)
        elif scene:
            shift = np.array([0, 0, floor_lift + (0.05 if args.joint == "free" else 0.0)])
        else:
            shift = np.zeros(3)
        blocks = [body_lines(n, pos + shift, m, c, i, g, args, model_name) for n, pos, m, c, i, g, _ in bodies]
        return build_xml(model_name, parts, args, "meshes", blocks, scene)

    model_path = out / f"{model_name}.xml"
    model_path.write_text(render(False))
    log(f"Wrote {model_path}")
    if not args.no_scene:
        (out / "scene.xml").write_text(render(True))
        log(f"Wrote {out / 'scene.xml'}")

    total = sum(p.mass for p in parts)
    log(f"Mode {mode}, {len(parts)} part(s), {len(bodies)} body(ies), total mass {total:.6g} kg")
    for p in parts:
        lo, hi = p.verts.min(0), p.verts.max(0)
        kind = "volume" if p.report.watertight else "shell"
        log(f"  {p.name:24s} {p.mass:10.6g} kg  size {fmt((hi - lo) * 1000)} mm  ({kind})")

    if not args.no_check:
        check(model_path, out / "scene.xml" if not args.no_scene else None, bodies, args)
    return model_path


def check(model_path: Path, scene_path: Path | None, bodies, args) -> None:
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(model_path))
    log(f"Check: {model_path.name} loads ({model.nbody - 1} body, {model.ngeom} geoms, {model.nmesh} meshes)")
    for name, _, mass, _, inertia, _, _ in bodies:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        eig = np.sort(np.linalg.eigvalsh(inertia))
        log(f"  {name}: mass {model.body_mass[bid]:.6g} kg, principal inertia {fmt(model.body_inertia[bid])} kg m^2")
        if eig[0] + eig[1] < eig[2] * (1 - 1e-6):
            warn(f"{name}: inertia breaks the triangle inequality; MuJoCo may reject or rebalance it")
    if scene_path is None or args.joint != "free":
        return
    scene = mujoco.MjModel.from_xml_path(str(scene_path))
    data = mujoco.MjData(scene)
    for _ in range(int(2.0 / scene.opt.timestep)):
        mujoco.mj_step(scene, data)
    if not np.all(np.isfinite(data.qpos)):
        warn("drop test diverged (NaN state); try --collision box or a larger mass")
        return
    speed = float(np.abs(data.qvel).max())
    z = data.qpos[2::7] if len(data.qpos) % 7 == 0 else data.qpos[2:3]
    state = "settled" if speed < 0.05 else f"still moving (max |qvel| {speed:.3g})"
    log(f"Check: drop test in scene.xml for 2 s: {state}, body heights {fmt(z)} m")


def main(argv=None) -> None:
    args = parse_args(argv)
    convert(args)


if __name__ == "__main__":
    main()
