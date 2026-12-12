"""Mesh math: STL reading and writing, mesh repair, and mass properties.

Nothing here knows about vehicles or MJCF: triangles go in, clean meshes, volumes,
centres of mass and inertia tensors come out.
"""

from __future__ import annotations

import re
import struct
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np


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


def shift_inertia(mass: float, com: np.ndarray, inertia: np.ndarray, point: np.ndarray) -> np.ndarray:
    """Inertia about another point, from the inertia about the com."""
    r = com - point
    return inertia + mass * (np.dot(r, r) * np.eye(3) - np.outer(r, r))


def unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    if n == 0:
        raise SystemExit("error: a direction in the spec has zero length")
    return v / n


def mat_to_quat(r: np.ndarray) -> np.ndarray:
    import mujoco

    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(r).flatten())
    return q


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
