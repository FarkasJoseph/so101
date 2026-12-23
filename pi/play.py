"""Tell a trained mini pi1 what to do, in the browser: `uv run play.py runs/final/model.pt`, then open http://localhost:8012.

Type an instruction ("put red cube on blue pad then green cube on red pad") or a question ("where is red cube", "what is
on blue pad", "list"). Drag the cubes and pads around, even while it works, and see if it copes.

The blue lines are 20 guesses at where the fingertips go in the next 1.6 s, each from its own noise. It follows the orange one.
"""
import argparse
import time

import cv2
import mujoco
import numpy as np
import torch
import viser

import data as D
import evaluate as E
import render
import world as W

QUESTIONS = ("where", "what", "list")
GUESSES = 20


class Page:
    """The table in the browser: the arm, and cubes and pads that can be dragged. Whatever was dragged is in `moved`."""

    def __init__(self, server, model):
        self.server, self.m, self.moved, self.handles = server, model, {}, {}
        self.bodies = {b: server.scene.add_frame(f"/{model.body(b).name}", show_axes=False) for b in range(1, model.nbody)
                       if not model.body(b).name.startswith(("cube", "pad"))}
        for g in np.flatnonzero((model.geom_group == 2) & (model.geom_type == mujoco.mjtGeom.mjGEOM_MESH)):
            i = model.geom_dataid[g]
            v, f = model.mesh_vertadr[i], model.mesh_faceadr[i]
            server.scene.add_mesh_simple(f"/{model.body(model.geom_bodyid[g]).name}/{g}", model.mesh_vert[v:v + model.mesh_vertnum[i]],
                                         model.mesh_face[f:f + model.mesh_facenum[i]], flat_shading=True, position=model.geom_pos[g],
                                         wxyz=model.geom_quat[g], color=tuple(model.mat_rgba[model.geom_matid[g], :3].astype(float)))
        server.scene.add_grid("/table", .6, .6, cell_size=.05, section_size=.1, position=(.2, 0, 0))
        self.look, self.tip = mujoco.MjData(model), model.site("grasp").id
        self.guesses, self.follows = (server.scene.add_line_segments(f"/{name}", np.zeros((1, 2, 3), np.float32), color, thickness=wide)
                                      for name, color, wide in (("guesses", (106, 171, 241), .0012), ("follows", (214, 84, 20), .0035)))

    def paint(self, cubes, pads):
        for name, colors, size in (("cube", cubes, [2 * W.CUBE] * 3), ("pad", pads, [2 * W.PAD, 2 * W.PAD, .001])):
            for i, c in enumerate(colors):
                key = f"{name}{i}"
                self.handles[key] = h = self.server.scene.add_transform_controls(
                    f"/{key}", scale=.05, active_axes=(True, True, False), disable_rotations=True, disable_sliders=name == "cube")
                self.server.scene.add_box(f"/{key}/box", W.COLORS[W.NAMES[c]], size)
                h.on_update(lambda _, h=h, key=key: self.moved.__setitem__(key, np.array(h.position)))

    def fan(self, guesses):
        """Draws where each guess (n, actions, 6) would take the fingertips."""
        path = np.empty((*guesses.shape[:2], 3), np.float32)
        for i in np.ndindex(path.shape[:2]):
            self.look.qpos[:6] = guesses[i]
            mujoco.mj_kinematics(self.m, self.look)
            path[i] = self.look.site_xpos[self.tip]
        lines = np.stack([path[:, :-1], path[:, 1:]], 2)
        self.guesses.points, self.follows.points = lines[1:].reshape(-1, 2, 3), lines[0]

    def show(self, env):
        with self.server.atomic():
            for b, frame in self.bodies.items():
                frame.position, frame.wxyz = env.d.xpos[b], env.d.xquat[b]
            for key, h in self.handles.items():
                b = self.m.body(key).id
                if key not in self.moved and np.abs(h.position - env.d.xpos[b]).max() > 5e-4:
                    h.position, h.wxyz = env.d.xpos[b], env.d.xquat[b]


def words(text):
    """The words of `text` the model knows, and those it doesn't."""
    said = [w for w in text.lower().replace(",", " ").replace("?", " ").split() if w not in ("the", "a", "and", "please")]
    return [w for w in said if w in D.ID], [w for w in said if w not in D.ID]


def main(file, execute, port):
    policy, rng = E.Policy(file), np.random.default_rng()
    see, env = render.Renderer(1), W.Env(W.build().compile())
    server = viser.ViserServer(host="127.0.0.1", port=port, label="mini pi1", verbose=False)
    server.gui.configure_theme(show_share_button=False, show_logo=False)
    server.initial_camera.position, server.initial_camera.look_at, server.initial_camera.fov = (.70, -.36, .46), (.16, .02, .05), np.radians(40)
    page, gui, blank = Page(server, env.m), server.gui, np.full((192, 256, 3), 235, np.uint8)
    text, go = gui.add_text("say", "", multiline=True), gui.add_button("go")
    status, new = gui.add_markdown(""), gui.add_button("another table")
    sees, wrist, dream = (gui.add_image(blank, label=x) for x in ("it sees", "from the wrist", "it expects, 1.6 s from now"))
    large = lambda pic, k: pic.repeat(k, 0).repeat(k, 1)
    todo = {"new": True, "go": False}
    go.on_click(lambda _: todo.update(go=True))
    new.on_click(lambda _: todo.update(new=True))
    print(f"Open {file} at http://localhost:{server.get_port()}. Ctrl+C stops it.")
    ask, k, actions = None, 0, None
    cuda = lambda x: torch.tensor(np.asarray(x)[None], dtype=torch.float32).cuda()

    while True:
        tick = time.time()
        if todo["new"]:
            cubes, pads = rng.permutation(len(W.NAMES))[:3], rng.permutation(D.KNOWN)[:3]
            env.reset(rng, cubes, pads)
            page.paint(cubes, pads)
            text.value = f"put {W.NAMES[cubes[0]]} cube on {W.NAMES[pads[0]]} pad then {W.NAMES[cubes[1]]} cube on {W.NAMES[pads[1]]} pad"
            ask, todo["new"], status.content = None, False, "Say something, then press go."
        for key, p in list(page.moved.items()):  # dragged by you
            i = int(key[-1])
            if key.startswith("pad"):
                env.d.mocap_pos[i, :2] = p[:2]
            else:
                a, v = env.cq[i], env.m.joint(f"cube{i}").dofadr[0]
                env.d.qpos[a:a + 3], env.d.qvel[v:v + 6] = [p[0], p[1], W.CUBE], 0
            del page.moved[key]
        if todo["go"]:
            todo["go"], (known, unknown) = False, words(text.value)
            if unknown or not 0 < len(known) <= D.ASK:
                status.content = f"It doesn't know **{' '.join(unknown)}**. It knows: {', '.join(D.WORDS[2:14 + len(W.NAMES)])}."
            else:
                ask, k = torch.tensor([D.say(" ".join(known), D.ASK)]).cuda(), 0
        if ask is not None and k % execute == 0:
            q = cuda(env.d.qpos)
            front, hand = see(q, cuda(env.d.mocap_pos[:, :2]), torch.tensor(cubes[None]).cuda(), torch.tensor(pads[None]).cuda())
            picture = front[0].cpu().numpy().copy()
            with torch.autocast("cuda", torch.bfloat16):
                if known[0] in QUESTIONS:
                    said = [D.WORDS[i] for i in policy.net.say(front, ask, length=D.ANSWER)[0].tolist()]
                    said = said[:said.index("<end>")] if "<end>" in said else said
                    if known[0] == "where" and len(said) == 2 and said[0][1:].isdigit() and said[1][1:].isdigit():
                        x, y = (int((int(w[1:]) + .5) * 4) for w in said)
                        cv2.circle(picture, (x, y), 6, (255, 255, 255), 1)
                    ask, status.content = None, f"It answers: **{' '.join(said)}**"
                else:
                    a, steps = policy(*(x.expand(GUESSES, *x.shape[1:]) for x in (front, hand, q[:, :6], ask)))
                    step = None if steps is None else steps[:1]
                    future = policy.net.imagine(front, ask, hand, q[:, :6], step, D.encode(a[:1], q[:, :6], policy.stats))
                    actions, dream.image = a[0].cpu().numpy(), large((future[0] * 255).byte().cpu().numpy(), 4)
                    page.fan(a.cpu().numpy())
                    if step is not None:
                        now = " ".join(D.WORDS[i] for i in step[0].tolist() if i > 1)
                        status.content = f"It says: **{now}**"
                        ask = None if now == "nothing" and k > 0 else ask
            sees.image, wrist.image = large(picture, 2), large(hand[0].cpu().numpy(), 2)
        if ask is not None and actions is not None:
            env.step(actions[k % execute])
            k += 1
        else:
            env.step(env.goal)
        page.show(env)
        time.sleep(max(0, 1 / W.HZ - (time.time() - tick)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file")
    ap.add_argument("--execute", type=int, default=8)
    ap.add_argument("--port", type=int, default=8012)
    args = ap.parse_args()
    main(args.file, args.execute, args.port)
