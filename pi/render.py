"""Pictures of many tables at once, on the GPU, with MuJoCo Warp's ray tracer: about 50 times faster here than MuJoCo's own
renderer on the same card, so no image is ever stored. Training draws each frame from joint angles and object poses.

    see = Renderer(256)
    front, wrist = see(qpos, pads, cube_colors, pad_colors)   # torch uint8 on the GPU, (256, 96, 128, 3) and (256, 64, 64, 3)

hand=True swaps the robot for a hand doing the same thing: the "human video" of the training mix. varied=True lets vary()
give every table a look of its own, for a model that has to cope with a room it hasn't seen.
"""
import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp

import world as W

wp.config.quiet = True
SLIM = W.ROOT / ".cache" / "meshes"
RGB = torch.tensor([W.COLORS[n] for n in W.NAMES])
SKIN = [.87, .66, .52, 1]
TOPS = 48  # how many table tops vary() picks from


def slim_meshes(cell=.003):
    """The arm's 322,000 triangles cut to 15,000 by snapping corners to a 3 mm grid: the same picture at 128 pixels."""
    SLIM.mkdir(parents=True, exist_ok=True)
    for path in (W.MODEL.parent / "assets").glob("*.stl"):
        if (SLIM / path.name).exists():
            continue
        tri = np.frombuffer(path.read_bytes()[84:], np.dtype([("n", "<3f4"), ("v", "<9f4"), ("_", "<u2")]))["v"].reshape(-1, 3)
        _, corner = np.unique(np.floor(tri / cell).astype(int), axis=0, return_inverse=True)
        corner = corner.ravel()
        at = np.stack([np.bincount(corner, tri[:, k]) / np.bincount(corner) for k in range(3)], 1).astype("<f4")
        f = corner.reshape(-1, 3)
        f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
        f = f[np.unique(np.sort(f, 1), axis=0, return_index=True)[1]]
        out = np.zeros(len(f), np.dtype([("n", "<3f4"), ("v", "<9f4"), ("_", "<u2")]))
        out["v"] = at[f].reshape(-1, 9)
        (SLIM / path.name).write_bytes(bytes(80) + np.uint32(len(f)).tobytes() + out.tobytes())
    return SLIM


def model(hand, tops=None):
    if not hand:
        spec = mujoco.MjSpec.from_file(str(W.MODEL))
        spec.meshdir = str(slim_meshes())
        spec = W.build(spec)
        if tops is not None:
            add_tops(spec, tops)
        return spec.compile()
    spec = W.build()
    if tops is not None:
        add_tops(spec, tops)
    spec.delete(spec.body("base"))
    for a in list(spec.actuators):
        spec.delete(a)
    cap, ball = mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_ELLIPSOID
    look = dict(rgba=SKIN, contype=0, conaffinity=0)
    palm = spec.worldbody.add_body(name="palm", mocap=True)
    palm.add_geom(type=ball, pos=[.012, 0, .085], size=[.036, .024, .030], **look)
    palm.add_geom(type=cap, fromto=[.02, 0, .10, -.10, 0, .22], size=[.024, 0, 0], **look)
    for name, sides in (("thumb", [0]), ("fingers", [-.011, .011])):
        b = spec.worldbody.add_body(name=name, mocap=True)
        for y in sides:
            b.add_geom(type=cap, fromto=[0, y, .002, .006 if name == "fingers" else -.006, y * 1.3, .072], size=[.0085, 0, 0], **look)
    return spec.compile()


def add_tops(spec, seed, size=128):
    """Made-up patterns that darken a table top: noise, some of it drawn out into a grain, some cut into patches."""
    rng, (fx, fy) = np.random.default_rng(seed), np.meshgrid(np.fft.fftfreq(size), np.fft.fftfreq(size))
    for i in range(TOPS):
        rough = (np.hypot(fx * rng.choice([1, 1, 8, 20]), fy) + 1 / size) ** -rng.uniform(.8, 2.5)
        p = np.fft.ifft2(np.fft.fft2(rng.normal(size=(size, size))) * rough).real
        p = (p - p.min()) / np.ptp(p)
        p = p > .5 if i % 4 == 0 else p
        rgb = 255 * (1 - p[..., None] * rng.uniform(.1, .7) * rng.uniform(.5, 1, 3))
        spec.add_texture(name=f"top{i}", type=mujoco.mjtTexture.mjTEXTURE_2D, width=size, height=size, nchannel=3).data = rgb.astype(np.uint8).tobytes()
        spec.add_material(name=f"top{i}", texrepeat=[rng.uniform(2, 10)] * 2).textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = f"top{i}"


class Renderer:
    def __init__(self, n, hand=False, front=(128, 96), wrist=(64, 64), smooth=1, varied=False, tops=0):
        self.n, self.hand, self.res = n, hand, [front] if hand else [front, wrist]  # width, height
        mj = model(hand, tops if varied else None)
        self.m = mjw.put_model(mj)
        self.d = mjw.make_data(mj, nworld=n)
        self.rc = mjw.create_render_context(mj, nworld=n, cam_res=self.res, render_rgb=True, render_depth=False,
                                            use_textures=varied, use_shadows=True, samples_per_pixel=smooth)
        rgba = torch.tensor(mj.geom_rgba).repeat(n, 1, 1)
        for g in range(mj.ngeom):  # materials don't vary per world: their colours move onto the geoms
            if mj.geom_matid[g] >= 0:
                rgba[:, g] = torch.tensor(mj.mat_rgba[mj.geom_matid[g]])
        self.m.geom_matid = wp.full_like(self.m.geom_matid, -1)
        self.m.geom_rgba = wp.array(rgba.numpy(), dtype=wp.vec4)
        self.rgba = wp.to_torch(self.m.geom_rgba)
        self.cube_geoms = [mj.geom(f"cube{i}").id for i in range(W.NCUBE)]
        self.pad_geoms = [mj.geom(f"pad{i}").id for i in range(W.NPAD)]
        self.pads = [mj.body(f"pad{i}").mocapid[0] for i in range(W.NPAD)]
        self.parts = [mj.body(b).mocapid[0] for b in ("palm", "thumb", "fingers")] if hand else []
        self.cam, self.fovy = mj.camera("front").id, mj.cam_fovy[mj.camera("front").id]
        self.m.cam_pos = wp.array(np.repeat(mj.cam_pos[None], n, 0), dtype=wp.vec3)
        self.m.cam_quat = wp.array(np.repeat(mj.cam_quat[None], n, 0), dtype=wp.quat)
        self.cam_pos, self.cam_quat = wp.to_torch(self.m.cam_pos), wp.to_torch(self.m.cam_quat)
        self.cam0 = mj.cam_pos[self.cam].copy(), mj.cam_quat[self.cam].copy()
        self.palette, self.shade, self.gain, self.grain = RGB.cuda(), 0, None, None
        if varied:
            self.table, self.tops = mj.geom("table").id, [mj.material(f"top{i}").id for i in range(TOPS)]
            self.plastic = [g for g in range(mj.ngeom) if mj.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and rgba[0, g, 0] > .5]
            self.m.geom_matid = wp.full((n, mj.ngeom), -1, dtype=int)
            self.m.light_pos, self.m.light_dir, self.m.light_diffuse = (wp.zeros((n, 1), dtype=wp.vec3) for _ in range(3))
            self.matid, self.lamp = wp.to_torch(self.m.geom_matid), [wp.to_torch(a) for a in (self.m.light_pos, self.m.light_dir, self.m.light_diffuse)]
            self.wrist = 1 - self.cam
            self.wrist0 = [torch.tensor(a[self.wrist], dtype=torch.float32).cuda() for a in (mj.cam_pos, mj.cam_quat)] if not hand else None

    def vary(self, rng):
        """Every table gets another table top, lamp, and shade of everything on it, its arm is printed in another colour, its wrist
        camera sits a little off, and its pictures are brighter or darker, warmer or colder, and grainy."""
        new = lambda lo, hi, *shape: torch.tensor(rng.uniform(lo, hi, (self.n, *shape)), dtype=torch.float32).cuda()
        self.rgba[:, self.table, :3] = new(.1, 1, 1) * new(.4, 1, 3)
        self.matid[:, self.table] = torch.tensor(rng.choice(self.tops, self.n), dtype=torch.int32).cuda()
        self.rgba[:, self.plastic, :3] = (new(.1, 1, 1) * new(.2, 1, 3))[:, None]
        self.shade, self.gain, self.grain = new(-.06, .06, 6, 3), new(.7, 1.6, 1, 1, 1) * new(.88, 1.12, 1, 1, 3), new(0, 10, 1, 1, 1)
        pos, way, bright = self.lamp
        pos[:, 0] = torch.stack([new(-.3, .8), new(-.6, .6), new(.7, 1.4)], 1)
        way[:, 0] = torch.nn.functional.normalize(torch.tensor([.2, 0, 0]).cuda() + new(-.1, .1, 3) - pos[:, 0], dim=1)
        bright[:, 0] = new(.5, 1, 1)
        if self.wrist0:
            self.cam_pos[:, self.wrist] = self.wrist0[0] + new(-.005, .005, 3)
            self.cam_quat[:, self.wrist] = torch.nn.functional.normalize(self.wrist0[1] + new(-.045, .045, 4), dim=1)

    def __call__(self, qpos, pads, cubes, pad_colors, tip=None, camera=None):
        """qpos (n, 27), pads (n, 3, 2), cubes and pad_colors (n, 3) colour indices. tip (n, 5): the grasp point, its
        turn and how far apart the fingertips are, for the hand. camera: the front camera's poses, from nudge()."""
        qp, mp, mq = (wp.to_torch(a) for a in (self.d.qpos, self.d.mocap_pos, self.d.mocap_quat))
        qp.copy_(qpos[:, 6:] if self.hand else qpos)
        mp[:, self.pads, :2], mp[:, self.pads, 2] = pads, .0005
        self.rgba[:, self.cube_geoms + self.pad_geoms, :3] = (self.palette[torch.cat([cubes, pad_colors], 1)] + self.shade).clamp(0, 1)
        if self.hand:
            c, s, gap = tip[:, 3].cos(), tip[:, 3].sin(), tip[:, 4]
            turn = torch.stack([(tip[:, 3] / 2).cos(), 0 * c, 0 * c, (tip[:, 3] / 2).sin()], 1)
            for part, x in zip(self.parts, (0 * gap, -.0085 - W.CUBE + 0 * gap, gap - W.CUBE + .0085)):
                mp[:, part] = tip[:, :3] + torch.stack([x * c, x * s, 0 * x], 1)
                mq[:, part] = turn
        if camera is not None:
            self.cam_pos[:, self.cam], self.cam_quat[:, self.cam] = (torch.tensor(c, dtype=torch.float32).cuda() for c in camera)
        mjw.kinematics(self.m, self.d)
        mjw.camlight(self.m, self.d)
        mjw.refit_bvh(self.m, self.d, self.rc)
        mjw.render(self.m, self.d, self.rc)
        px = wp.to_torch(self.rc.rgb_data.view(wp.int32)).view(torch.uint8).reshape(self.n, -1, 4)[..., [2, 1, 0]]
        out, at = [], 0
        for w, h in self.res:
            out.append(px[:, at:at + w * h].reshape(self.n, h, w, 3))
            at += w * h
        if self.gain is not None:
            out = [(p * self.gain + self.grain * torch.randn_like(p, dtype=torch.float32)).clamp(0, 255).byte() for p in out]
        return out

    def nudge(self, rng, size):
        """A slightly different front camera for each table: size 1 is about 1 cm and 1 degree."""
        q = self.cam0[1] + .006 * size * rng.normal(size=(self.n, 4))
        return self.cam0[0] + .01 * size * rng.normal(size=(self.n, 3)), q / np.linalg.norm(q, axis=1, keepdims=True)

    def pixel(self, camera, p):
        """Where points p (n, k, 3) fall in the front pictures, as fractions of the width and height (n, k, 2)."""
        w, h = self.res[0]
        R = np.zeros((self.n, 9))
        for r, q in zip(R, camera[1]):
            mujoco.mju_quat2Mat(r, q)
        x, y, z = np.moveaxis((p - camera[0][:, None]) @ R.reshape(-1, 3, 3), -1, 0)
        f = .5 / np.tan(np.radians(self.fovy) / 2)
        return np.stack([.5 - f * x / z * h / w, .5 + f * y / z], -1)


def tips(qpos, env):
    """What the hand needs from the arm's joint angles: grasp point, turn, gap between the fingertips (numpy, any batch)."""
    flat, out = qpos.reshape(-1, qpos.shape[-1]), []
    for q in flat:
        env.ik.qpos[:] = q
        mujoco.mj_kinematics(env.m, env.ik)
        R = env.ik.site_xmat[env.grasp]
        out.append([*env.ik.site_xpos[env.grasp], np.arctan2(R[3], R[0]), .0145 + .073 * q[5]])
    return np.array(out, np.float32).reshape(*qpos.shape[:-1], 5)
