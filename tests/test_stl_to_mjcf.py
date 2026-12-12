"""Tests for stl_to_mjcf.py on synthetic meshes with known mass properties."""

import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import stl_to_mjcf as s  # noqa: E402

CUBE_FACES = np.array([
    [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
    [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7],
])


def box_verts(lx, ly, lz, offset=(0, 0, 0)):
    v = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                  [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], float)
    return v * [lx, ly, lz] + offset


def write_ascii(path, verts, faces):
    lines = ["solid test"]
    for f in faces:
        lines += ["facet normal 0 0 0", "outer loop"]
        lines += [f"vertex {x:.6f} {y:.6f} {z:.6f}" for x, y, z in verts[f]]
        lines += ["endloop", "endfacet"]
    path.write_text("\n".join(lines + ["endsolid test"]))


def run(tmp_path, *argv):
    out = tmp_path / "out"
    model_path = s.convert(s.parse_args([*map(str, argv), "-o", str(out)]))
    return out, mujoco.MjModel.from_xml_path(str(model_path))


def test_box_mass_and_inertia_in_mm(tmp_path):
    stl = tmp_path / "brick.stl"
    s.write_stl(stl, box_verts(100, 50, 20), CUBE_FACES)  # mm
    _, m = run(tmp_path, stl, "--mass", "0.3")
    a, b, c = 0.1, 0.05, 0.02
    expected = 0.3 / 12 * np.array([b * b + c * c, a * a + c * c, a * a + b * b])
    assert m.body_mass[1] == pytest.approx(0.3)
    assert np.sort(m.body_inertia[1]) == pytest.approx(np.sort(expected), rel=1e-6)
    assert m.nq == 7  # free joint by default


def test_density_and_explicit_units(tmp_path):
    stl = tmp_path / "cube.stl"
    s.write_stl(stl, box_verts(2, 2, 2), CUBE_FACES)
    _, m = run(tmp_path, stl, "--units", "cm", "--density", "1000", "--joint", "none")
    assert m.body_mass[1] == pytest.approx(1000 * 0.02 ** 3)
    assert m.nq == 0


def test_ascii_and_inverted_normals(tmp_path):
    stl = tmp_path / "inside_out.stl"
    write_ascii(stl, box_verts(0.1, 0.1, 0.1), CUBE_FACES[:, ::-1])
    v, f, rep = s.clean(s.read_stl(stl))
    assert rep.watertight and rep.flipped
    assert s.mass_props(v, f, True, 0).measure == pytest.approx(1e-3, rel=1e-5)


def test_inconsistent_winding_is_repaired(tmp_path):
    faces = CUBE_FACES.copy()
    faces[[1, 4, 7]] = faces[[1, 4, 7], ::-1]
    v, f, rep = s.clean(box_verts(1, 1, 1)[faces])
    assert rep.reoriented == 3 and rep.watertight
    assert s.mass_props(v, f, True, 0).measure == pytest.approx(1.0)


def test_open_mesh_uses_shell(tmp_path):
    stl = tmp_path / "tray.stl"
    s.write_stl(stl, box_verts(0.1, 0.1, 0.05), CUBE_FACES[2:])  # no bottom
    out, m = run(tmp_path, stl, "--mass", "0.05")
    assert m.body_mass[1] == pytest.approx(0.05)
    assert 'inertia="shell"' in (out / "tray.xml").read_text()


def test_assembly_combines_parts_at_their_cad_positions(tmp_path):
    d = tmp_path / "parts"
    d.mkdir()
    s.write_stl(d / "left.stl", box_verts(10, 10, 10, (-60, 0, 0)), CUBE_FACES)
    s.write_stl(d / "right.stl", box_verts(10, 10, 10, (50, 0, 0)), CUBE_FACES)
    _, m = run(tmp_path, d, "--mass", "0.2", "--part-mass", "left=0.15")
    assert m.nbody == 2 and m.body_mass[1] == pytest.approx(0.2)
    geoms = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i): i for i in range(m.ngeom)}
    # Body origin is the com: left part (0.15 kg at x=-55 mm) and right (0.05 kg at 55 mm).
    com = (0.15 * -0.055 + 0.05 * 0.055) / 0.2
    d_lr = m.geom_pos[geoms["right_visual"]][0] - m.geom_pos[geoms["left_visual"]][0]
    assert d_lr == pytest.approx(0.11, abs=1e-6)
    assert m.geom_pos[geoms["left_visual"]][0] == pytest.approx(-0.055 - com, abs=1e-6)


def test_separate_mode_and_box_collision_drop(tmp_path):
    d = tmp_path / "parts"
    d.mkdir()
    s.write_stl(d / "a.stl", box_verts(0.05, 0.05, 0.05), CUBE_FACES)
    s.write_stl(d / "b.stl", box_verts(0.05, 0.05, 0.05, (0.2, 0, 0)), CUBE_FACES)
    out, m = run(tmp_path, d, "--mode", "separate", "--collision", "box", "--units", "m")
    assert m.nbody == 3 and m.nq == 14
    scene = mujoco.MjModel.from_xml_path(str(out / "scene.xml"))
    data = mujoco.MjData(scene)
    for _ in range(1000):
        mujoco.mj_step(scene, data)
    assert data.qpos[2] == pytest.approx(0.025, abs=2e-3)  # resting on the floor
    assert data.qpos[9] == pytest.approx(0.025, abs=2e-3)


def test_y_up_rotation(tmp_path):
    stl = tmp_path / "tall.stl"
    s.write_stl(stl, box_verts(0.01, 0.1, 0.01), CUBE_FACES)  # tall along y
    out, _ = run(tmp_path, stl, "--up", "y", "--origin", "bottom")
    v, _, _ = s.clean(s.read_stl(out / "meshes" / "tall.stl"))
    size = v.max(0) - v.min(0)
    assert size[2] == pytest.approx(0.1, rel=1e-5) and v[:, 2].min() == pytest.approx(0, abs=1e-6)


def test_unit_guess():
    assert s.guess_units(250.0) == "mm"
    assert s.guess_units(0.25) == "m"
