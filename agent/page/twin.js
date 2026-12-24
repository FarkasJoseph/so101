// The arm as a hologram, as its encoders have it, and the keyboard where its map says. In metres, in kinematics.py's work frame: x
// ahead, y to the arm's left, z up. The arm itself comes from model/so101_new_calib.xml: a chain of bodies that each turn around their own z.
import * as THREE from "three";
import { OrbitControls } from "./three/OrbitControls.js";

const TIP = new THREE.Vector3(-.0102, -.0002, -.1042);  // kinematics.py's, in the gripper
const IS = 0x54dcff, TO = 0xffb547, NO = 0xff4b45, TRAIL = 150, SPOTS = 80;
const numbers = text => text.split(" ").map(Number), rad = THREE.MathUtils.degToRad;
const add = { transparent: true, depthWrite: false, blending: THREE.AdditiveBlending };
const lines = (points, color, opacity) => new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(points), new THREE.LineBasicMaterial({ color, opacity, ...add }));

// Faces that glow where they turn away from the eye, with the thin lines of a projection
const glow = (color, face, rim) => new THREE.ShaderMaterial({
  ...add, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1,
  uniforms: { color: { value: new THREE.Color(color) }, face: { value: face }, rim: { value: rim } },
  vertexShader: "varying vec3 at; void main() { vec4 p = modelViewMatrix * vec4(position, 1.); at = p.xyz; gl_Position = projectionMatrix * p; }",
  fragmentShader: `uniform vec3 color; uniform float face, rim; varying vec3 at;
    void main() {
      vec3 n = normalize(cross(dFdx(at), dFdy(at)));
      float away = 1. - abs(dot(n, normalize(at)));
      gl_FragColor = vec4(color, (face * (1. + max(n.y, 0.)) + rim * away * away) * (mod(gl_FragCoord.y, 3.) < 1. ? .6 : 1.));
      #include <colorspace_fragment>
    }`,
});
const HIDES = new THREE.MeshBasicMaterial({ colorWrite: false, transparent: true, polygonOffset: true, polygonOffsetFactor: 2, polygonOffsetUnits: 2 });

async function stl(name) {
  const data = new DataView(await (await fetch(`/model/assets/${name}.stl`)).arrayBuffer()), n = data.getUint32(80, true);
  const at = new Float32Array(9 * n);
  for (let i = 0; i < n; i++) for (let j = 0; j < 9; j++) at[9 * i + j] = data.getFloat32(96 + 50 * i + 4 * j, true);
  const faces = new THREE.BufferGeometry().setAttribute("position", new THREE.BufferAttribute(at, 3));
  return [faces, new THREE.EdgesGeometry(faces, 35)];
}

class Arm {
  constructor(xml, shapes, paint, solid) {
    Object.assign(this, { shapes, paint, solid, joints: {} });
    this.root = new THREE.Group().add(this.body(xml.querySelector("worldbody > body")));
  }

  body(el) {
    const place = (thing, el) => {
      const [w, x, y, z] = numbers(el.getAttribute("quat"));
      thing.position.fromArray(numbers(el.getAttribute("pos")));
      thing.quaternion.set(x, y, z, w).normalize();
      return thing;
    };
    const turns = new THREE.Group();
    for (const part of el.children) {
      if (part.tagName === "joint") this.joints[part.getAttribute("name")] = turns;
      if (part.tagName === "body") turns.add(this.body(part));
      if (part.getAttribute("class") !== "visual") continue;
      const name = part.getAttribute("mesh"), look = this.paint(name, this.joints), thing = place(new THREE.Group(), part);
      if (!look) continue;
      this.shapes(name).then(([faces, edges]) => {
        const all = [new THREE.Mesh(faces, look[0]), new THREE.LineSegments(edges, look[1]), ...this.solid ? [new THREE.Mesh(faces, HIDES)] : []];
        all.forEach((mesh, i) => { mesh.renderOrder = [5, 6, 4][i]; });  // first what hides the lines behind it
        thing.add(...all);
      });
      turns.add(thing);
    }
    if (el.getAttribute("name") === "gripper") this.gripper = turns;
    return place(new THREE.Group(), el).add(turns);
  }

  pose(q, offsets) {  // LeRobot's degrees, and % open for the gripper
    Object.entries(this.joints).forEach(([name, turns], i) => { turns.rotation.z = rad(i < 5 ? q[i] + offsets[i] : q[5] * 1.33 - 10); });
    this.root.updateMatrixWorld(true);
  }

  tip() { return this.gripper.localToWorld(TIP.clone()); }
}

class Keyboard {  // its frame: x to the right for whoever types, y towards the numbers, z up, and 0 where the tip is when a key goes down
  constructor(keys, name) {
    this.root = new THREE.Group();
    this.caps = {};
    this.place = keys;
    this.name = name;
    this.marks = new THREE.InstancedMesh(new THREE.CircleGeometry(.0017, 16), new THREE.MeshBasicMaterial(add), SPOTS);
    this.marks.count = 0;
    this.marks.frustumCulled = false;
  }

  build(pitch, row) {
    this.pitch = pitch, this.row = row;
    this.root.clear();
    const edges = [], outline = (box, x, y, z) => { const at = new THREE.EdgesGeometry(box).attributes.position; for (let i = 0; i < at.count; i++) edges.push(new THREE.Vector3(at.getX(i) + x, at.getY(i) + y, at.getZ(i) + z)); };
    outline(new THREE.BoxGeometry(15.4 * pitch, 5.5 * row, .012), 6.95 * pitch, -2 * row, -.0125);
    const c = Object.assign(document.createElement("canvas"), { width: 1540, height: 550 }), g = c.getContext("2d");
    g.textAlign = "center", g.textBaseline = "middle", g.fillStyle = "#fff";
    for (const [key, [x, y, wide]] of Object.entries(this.place)) {
      const box = new THREE.BoxGeometry(wide * pitch - .0016, row - .0016, .008), at = box.attributes.position, text = this.name(key);
      for (let i = 0; i < at.count; i++) if (at.getZ(i) > 0) at.setXY(i, at.getX(i) - Math.sign(at.getX(i)) * .002, at.getY(i) - Math.sign(at.getY(i)) * .0022);
      outline(box, x * pitch, -y * row, 0);
      const cap = this.caps[key] = new THREE.Mesh(box, new THREE.MeshBasicMaterial({ color: IS, ...add }));
      cap.position.set(x * pitch, -y * row, 0);
      this.root.add(cap);
      g.font = `600 ${text.length > 1 ? 28 : 50}px Bahnschrift, sans-serif`;
      g.fillText(text, 100 * x + 75, 100 * y + 78);
    }
    const names = new THREE.Mesh(new THREE.PlaneGeometry(15.4 * pitch, 5.5 * row), new THREE.MeshBasicMaterial({ map: Object.assign(new THREE.CanvasTexture(c), { anisotropy: 4 }), color: 0xc4f2ff, ...add }));
    names.position.set(6.95 * pitch, -2 * row, .0042);
    this.root.add(lines(edges, IS, .4), names, this.marks);
  }

  show(map, spots) {  // map: mm = map @ [1, across, down]
    const [at, across, down] = [0, 1, 2].map(i => new THREE.Vector3(...map.map(r => r[i] / 1000)));
    if (!this.pitch || Math.abs(this.pitch - across.length()) > 1e-5) this.build(across.length(), down.length());
    const x = across.clone().normalize(), z = down.clone().cross(across).normalize();
    this.root.matrixAutoUpdate = false;
    this.root.matrix.makeBasis(x, z.clone().cross(x), z).setPosition(at);
    this.root.updateMatrixWorld(true);
    this.marks.count = Math.min(spots.length, SPOTS);
    spots.slice(-SPOTS).forEach(([a, b, right], i) => {
      this.marks.setMatrixAt(i, new THREE.Matrix4().makeTranslation(a * this.pitch, -b * this.row, .0045));
      this.marks.setColorAt(i, new THREE.Color(right ? IS : NO));
    });
    this.marks.instanceMatrix.needsUpdate = true;
    if (this.marks.instanceColor) this.marks.instanceColor.needsUpdate = true;
  }

  where(tip) {  // across and down in keys, and mm over them
    const p = this.root.worldToLocal(tip.clone());
    return [p.x / this.pitch, -p.y / this.row, p.z * 1000];
  }

  under(tip) {  // the caps give way to the fingertip. Returns where() that is
    const p = this.root.worldToLocal(tip.clone());
    for (const [key, cap] of Object.entries(this.caps)) {
      const [x, y, wide] = this.place[key], over = Math.abs(p.x / this.pitch - x) < wide / 2 && Math.abs(-p.y / this.row - y) < .5;
      cap.position.z = over ? Math.min(0, Math.max(-.004, p.z)) : 0;
    }
    return this.where(tip);
  }

  light(key, down, right) {
    for (const [k, { material }] of Object.entries(this.caps)) {
      const hit = down.includes(k);
      material.color.set(hit ? right ? IS : NO : k === key ? TO : IS);
      material.opacity = hit ? .9 : k === key ? .6 : ["\b", "\t", "\n", "shift"].includes(k) ? .16 : .06;
    }
  }
}

function desk() {  // rings every 10 cm around the arm's own axis, and a tick every 10 deg
  const at = [], on = (r, a) => new THREE.Vector3(r * Math.cos(rad(a)), r * Math.sin(rad(a)), 0);
  for (const r of [.1, .2, .3, .4]) for (let a = 0; a < 360; a += 4) at.push(on(r, a), on(r, a + (r === .3 ? 4 : 2)));
  for (let a = 0; a < 360; a += 10) at.push(on(.3, a), on(a % 30 ? .308 : .32, a));
  return lines(at, IS, .28);
}

export class Twin {
  constructor(el, name, turned) {  // turned(deg): the joints have moved by that much together
    Object.assign(this, { el, name, turned });
    this.renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "low-power" });
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 1.5));
    el.prepend(this.renderer.domElement);
    const s = this.scene = new THREE.Scene();
    s.background = new THREE.Color(0x03090f);
    this.camera = new THREE.PerspectiveCamera(32, 1, .02, 5);
    this.camera.up.set(0, 0, 1);
    this.camera.position.set(-.4, .54, .47);
    this.orbit = new OrbitControls(this.camera, this.renderer.domElement);
    this.orbit.target.set(.104, -.009, .09);
    this.orbit.addEventListener("change", () => { this.stale = true; });
    this.orbit.update();

    const dots = new THREE.BufferGeometry();
    dots.setAttribute("position", new THREE.BufferAttribute(new Float32Array(3 * TRAIL), 3));
    dots.setAttribute("color", new THREE.BufferAttribute(new Float32Array(4 * TRAIL).map((_, i) => i % 4 < 3 ? [.6, .95, 1][i % 4] : (i >> 2) / TRAIL), 4));
    this.trail = new THREE.Points(dots, new THREE.PointsMaterial({ size: .0036, vertexColors: true, ...add }));
    const ring = [...Array(48).keys()].flatMap(i => [i, i + 1].map(j => new THREE.Vector3(.013 * Math.cos(j * Math.PI / 24), .013 * Math.sin(j * Math.PI / 24), .005)));
    this.beam = lines([...ring, new THREE.Vector3(0, 0, .005), new THREE.Vector3(0, 0, .06)], TO, 1);
    this.reach = lines([0, 0, 0, 0].map(() => new THREE.Vector3()), IS, .5);  // from the arm's axis to under its tip, and up to that
    this.trail.frustumCulled = this.reach.frustumCulled = this.beam.visible = this.reach.visible = false;
    this.trail.renderOrder = this.beam.renderOrder = 7;
    s.add(desk(), this.reach, this.trail, this.beam);
    this.was = [], this.q = null, this.seen = 0;
    new ResizeObserver(() => this.resize()).observe(el);
    this.load();
  }

  async load() {
    const xml = new DOMParser().parseFromString(await (await fetch("/model/so101_new_calib.xml")).text(), "text/xml"), known = {};
    const shapes = name => known[name] ??= stl(name).then(shape => { this.stale = true; return shape; });
    const paint = (color, face, rim, edge) => [glow(color, face, rim), new THREE.LineBasicMaterial({ color, opacity: edge, ...add })];
    const shell = paint(IS, .09, .6, .7), motor = paint(IS, .03, .25, .3), amber = paint(TO, .05, .4, .3);
    this.arm = new Arm(xml, shapes, name => name.startsWith("sts3215") ? motor : shell, true);
    this.ghost = new Arm(xml, shapes, (_, joints) => joints.wrist_flex && amber);  // only from the wrist on: the whole of it would hide the arm
    this.ghost.root.visible = false;
    this.scene.add(this.arm.root, this.ghost.root);
    this.arm.pose([0, -75, 60, 60, 0, 5], [0, 0, 0, 0, 0]);
    this.arm.root.position.set(-.0388, 0, 0);
    this.stale = true;
    requestAnimationFrame(t => this.draw(t));
  }

  resize() {
    const { clientWidth: w, clientHeight: h } = this.el;
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h, this.camera.zoom = Math.min(1, w / h / 1.38);  // the arm fits between the dials
    this.camera.updateProjectionMatrix();
    this.stale = true;
  }

  show(q, state, key, spots, down, right) {  // q: the six joints as measured, if they were. key: the one it goes for. down: the ones that just went down
    this.known ||= !!q;  // the server hasn't asked the joints yet when it has just started
    this.want = q ?? this.want ?? [0, -75, 60, 60, 0, 5], this.state = state;
    const news = JSON.stringify([key, spots, down, right, state.points, !!state.typing?.map, this.known]);
    if (news !== this.news) this.news = news, this.now = { key, spots, down, right }, this.fresh = true;
  }

  tipAt(q) {  // where() the tip would be with the joints at q
    if (!this.keyboard) return null;
    this.arm.pose(q, this.state.offsets);
    const p = this.keyboard.where(this.arm.tip());
    this.arm.pose(this.q, this.state.offsets);
    return p;
  }

  draw(t) {
    requestAnimationFrame(t => this.draw(t));
    if (t - this.seen < 30) return;  // about 30 pictures a second are plenty
    const dt = t - this.seen, s = this.state;
    this.seen = t;
    if (s) {
      const near = 1 - Math.exp(-dt / 45), q = this.q ? this.q.map((v, i) => v + (this.want[i] - v) * near) : [...this.want];
      const far = this.q ? q.reduce((sum, v, i) => sum + Math.abs(v - this.q[i]), 0) : 1;
      if (far > .01 || this.fresh) {
        if (far > .05 && this.q) this.turned(far);
        this.q = q, this.fresh = false, this.stale = true;
        for (const arm of [this.arm, this.ghost]) arm.root.position.fromArray(s.origin).multiplyScalar(-.001);
        this.arm.pose(q, s.offsets);
        this.follow(s.typing);
      }
    }
    if (this.stale) this.renderer.render(this.scene, this.camera);
    this.stale = false;
  }

  follow(typing) {
    const tip = this.arm.tip(), at = this.trail.geometry.attributes.position, { key, spots, down, right } = this.now;
    if (this.known && (!this.was.length || tip.distanceTo(this.was.at(-1)) > .0008)) this.was = [...this.was.slice(1 - TRAIL), tip];
    for (let i = 0; i < TRAIL; i++) at.setXYZ(i, ...(this.was[i + this.was.length - TRAIL] ?? tip));
    at.needsUpdate = true;
    this.reach.geometry.setFromPoints([new THREE.Vector3(), tip.clone().setZ(0), tip.clone().setZ(0), tip]);
    this.reach.visible = this.known;
    this.over = null;
    if (typing?.map) {
      if (!this.keyboard) this.scene.add((this.keyboard = new Keyboard(typing.keys, this.name)).root);
      this.keyboard.show(typing.map, spots);
      this.keyboard.light(key, down, right);
      if (this.known) this.over = this.keyboard.under(tip);
    }
    if (this.keyboard) this.keyboard.root.visible = !!typing?.map;
    const there = key && typing?.at?.[key], aimed = this.state.points?.at(-1);
    this.ghost.root.visible = !!there;
    this.beam.visible = !!there || aimed?.length > 2;
    if (aimed?.length > 2) this.beam.position.set(aimed[2] / 1000, aimed[3] / 1000, 0);
    if (there) {
      this.ghost.pose([...there, 5], this.state.offsets);
      const [x, y] = typing.keys[key];
      this.beam.position.set(...typing.map.map(r => (r[0] + r[1] * x + r[2] * y) / 1000));
    }
  }
}
