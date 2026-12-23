"""The arm on a web page while a lab runs, real or simulated, on viser: turn it with the mouse. Labs can add marks, lines, a
see-through second arm, a coloured light and plots. Everything is in the arm's work frame, in mm."""
import mujoco
import numpy as np
import viser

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
