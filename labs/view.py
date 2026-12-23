"""The arm on a web page while a lab runs, real or simulated, on viser: turn it with the mouse. Labs can add marks, lines, a
see-through second arm, a coloured light and plots. Everything is in the arm's work frame, in mm.

On its own, `uv run labs/view.py` is the arm's maths to play with, no arm needed: sliders for the joints, a target to drag
that a see-through arm follows with kinematics.py's ik, and the touches calibrate.py measured.
"""
import json
import sys
import time
from pathlib import Path

import mujoco
import numpy as np
import viser

sys.path.insert(0, str(Path(__file__).parents[1]))
from kinematics import ARM, Kinematics, calibration_path  # noqa: E402

PORT = 8011


class Arm:
    """The arm's parts, placed by kinematics.py's own model, so the picture can't disagree with the lab's maths."""

    def __init__(self, server, kin, name, color=None, opacity=None):
        self.server, self.kin, self.d = server, kin, mujoco.MjData(kin.m)
        m = kin.m
        self.root = server.scene.add_frame(name, show_axes=False, position=-kin.origin / 1000)
        self.parts = {b: server.scene.add_frame(f"{name}/{b}", show_axes=False) for b in range(1, m.nbody)}
        for g in np.flatnonzero(m.geom_group == 2):  # the meshes that are for looking at
            i = m.geom_dataid[g]
            v, f = m.mesh_vertadr[i], m.mesh_faceadr[i]
            server.scene.add_mesh_simple(f"{name}/{m.geom_bodyid[g]}/{g}", m.mesh_vert[v:v + m.mesh_vertnum[i]],
                                         m.mesh_face[f:f + m.mesh_facenum[i]], flat_shading=True, opacity=opacity,
                                         color=color or tuple(m.mat_rgba[m.geom_matid[g], :3].astype(float)),
                                         position=m.geom_pos[g], wxyz=m.geom_quat[g])

    def show(self, q, grip=10.0):
        """q: the ARM joints, in LeRobot's degrees. grip: % open."""
        self.d.qpos[self.kin.qadr] = np.radians(np.asarray(q, float)[:5] + self.kin.offsets)
        self.d.qpos[self.kin.m.joint("gripper").qposadr[0]] = np.radians(grip * 1.33 - 10)
        mujoco.mj_kinematics(self.kin.m, self.d)
        with self.server.atomic():  # the page gets the whole pose at once
            for b, frame in self.parts.items():
                frame.position, frame.wxyz = self.d.xpos[b], self.d.xquat[b]


class View:
    def __init__(self, kin):
        self.server = s = viser.ViserServer(host="127.0.0.1", port=PORT, label="SO-101 labs", verbose=False)  # this PC only
        self.url, self.kin, self.n = f"http://localhost:{s.get_port()}", kin, 0
        s.gui.configure_theme(show_share_button=False, show_logo=False)
        s.initial_camera.position, s.initial_camera.look_at, s.initial_camera.fov = (.70, -.40, .44), (.17, .03, .08), np.radians(45)
        s.scene.add_grid("/desk", .8, .8, cell_size=.05, section_size=.1, position=(.2, 0, 0))
        self.arm, self.others, self.lamp = Arm(s, kin, "/arm"), {}, None

    def show(self, q, bus=None):
        """The arm at these readings, and in sim the ink its pen has left."""
        self.arm.show(q, bus._get("Goal_Position", "gripper") and bus._norm("gripper", bus._raw("gripper")) if hasattr(bus, "ink") else 10)
        ink = getattr(bus, "ink", None)
        if ink and len(ink) != self.n:
            self.n = len(ink)
            self.dots("ink", np.c_[np.array(ink), np.full(self.n, .5)], (30, 30, 40), 2)

    def ghost(self, name, q, color=(0, 184, 148)):
        """A see-through arm at q, to show where something thinks the arm will be. q=None hides it."""
        if name not in self.others:
            self.others[name] = Arm(self.server, self.kin, f"/{name}", color, .3)
        self.others[name].root.visible = q is not None
        if q is not None:
            self.others[name].show(q)

    def dots(self, name, points, color=(230, 70, 60), size=8):
        """Points (n, 3)."""
        self.server.scene.add_point_cloud(f"/{name}", np.atleast_2d(points) / 1000, color, point_size=size / 1000, point_shape="circle", precision="float32")

    def line(self, name, points, color=(40, 110, 220), width=2):
        """A path through points (n, 3)."""
        p = np.asarray(points, float) / 1000
        self.server.scene.add_line_segments(f"/{name}", np.stack([p[:-1], p[1:]], 1), color, thickness=width / 1000)

    def box(self, name, x, y, width, depth, height, color=(190, 150, 110), opacity=None):
        """Something standing on the desk."""
        self.server.scene.add_box(f"/{name}", color, (width / 1000, depth / 1000, height / 1000), opacity=opacity, position=(x / 1000, y / 1000, height / 2000))

    def label(self, name, text, point):
        self.server.scene.add_label(f"/{name}", text, position=np.asarray(point, float) / 1000)

    def light(self, color, text=""):
        """A big block of colour in the side panel: a traffic light, say."""
        html = f'<div style="background:{color};height:150px;border-radius:12px;margin:8px;display:flex;align-items:center;justify-content:center;font:600 28px sans-serif;color:white">{text}</div>'
        if self.lamp is None:
            self.lamp = self.server.gui.add_html(html)
        else:
            self.lamp.content = html

    def plot(self, name, x, lines, xlabel="", ylabel=""):
        """Lines against x in the side panel: {"label": values}."""
        colors = ["#257de0", "#f47230", "#1a9e6b", "#a04fd0", "#c43d3d"]
        data = (np.asarray(x, float), *(np.asarray(v, float) for v in lines.values()))
        series = ({"label": xlabel}, *({"label": k, "stroke": c, "width": 2} for k, c in zip(lines, colors)))
        if name in self.others:
            self.others[name].data = data
        else:
            self.others[name] = self.server.gui.add_uplot(data, series, scales={"x": {"time": False}}, axes=({"label": xlabel}, {"label": ylabel}), title=name, aspect=1.5)


def main(arm_id="makecu"):
    kin = Kinematics.load(arm_id)
    view, touches = View(kin), {}
    if (file := calibration_path(arm_id)).exists():
        cal = json.loads(file.read_text())
        for n, t in enumerate(cal["touches"]):
            q, corner = [t["q_deg"][j] for j in ARM], np.array(cal["sheet_corners_mm"][t["corner"]])
            tip = kin.fk(q)[0]
            touches[f"{t['corner']} {n % 2 + 1}, off by {np.linalg.norm(tip - corner):.0f} mm"] = q
            view.dots(f"touch {n}", tip, size=5)
            view.line(f"off {n}", [corner, tip], (230, 70, 60))
        view.line("sheet", [cal["sheet_corners_mm"][c] for c in ("near left", "near right", "far right", "far left", "near left")], (90, 90, 90))
    gui, start = view.server.gui, (0, -40, 45, 60, 0)
    joints = [gui.add_slider(j, int(lo), int(hi), .5, v) for j, lo, hi, v in zip(ARM, kin.lo, kin.hi, start)]
    pick = gui.add_dropdown("a touch", ["none", *touches])
    pick.on_update(lambda _: [setattr(s, "value", v) for s, v in zip(joints, touches.get(pick.value, start))])
    pitch, says = gui.add_slider("target: deg below level", 0, 90, 1, 90), gui.add_markdown("")
    target = view.server.scene.add_transform_controls("/target", scale=.08, disable_rotations=True, depth_test=False, position=(.2, .1, .05))
    print(f"Open {view.url}. Ctrl+C stops it.")
    while True:
        q, want = np.array([s.value for s in joints]), target.position * 1000
        view.show(q)
        there, off = kin.ik(want, pitch.value, q)
        apart, height = kin.clearance(there)
        view.ghost("ik", there)
        says.content = (f"Tip: {', '.join(f'{x:.0f}' for x in kin.fk(q)[0])} mm  \nTarget: {', '.join(f'{x:.0f}' for x in want)} mm  \n"
                        + (f"**Out of reach by {off:.0f} mm**" if off > 1 else f"The arm would be {height:.0f} mm off the desk and {apart:.0f} mm from itself"))
        time.sleep(.03)


if __name__ == "__main__":
    main(*sys.argv[1:])
