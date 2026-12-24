// The arm in 3D, as its encoders have it, and the keyboard where its map says. In metres, in kinematics.py's work frame: x ahead, y to
// the arm's left, z up. The arm itself comes from model/so101_new_calib.xml: a chain of bodies that each turn around their own z.
import * as THREE from "three";
import { OrbitControls } from "./three/OrbitControls.js";

const TIP = new THREE.Vector3(-.0102, -.0002, -.1042);  // kinematics.py's, in the gripper
const IS = 0x35d0ba, TO = 0xffb224, NO = 0xff6257, TRAIL = 150, SPOTS = 80;
const numbers = text => text.split(" ").map(Number), rad = THREE.MathUtils.degToRad;

async function stl(name) {
  const data = new DataView(await (await fetch(`/model/assets/${name}.stl`)).arrayBuffer()), n = data.getUint32(80, true);
  const at = new Float32Array(9 * n);
  for (let i = 0; i < n; i++) for (let j = 0; j < 9; j++) at[9 * i + j] = data.getFloat32(96 + 50 * i + 4 * j, true);
  return new THREE.BufferGeometry().setAttribute("position", new THREE.BufferAttribute(at, 3));
}

class Arm {
  constructor(xml, shapes, paint) {
    this.joints = {};
    this.root = new THREE.Group().add(this.body(xml.querySelector("worldbody > body"), shapes, paint));
  }

  body(el, shapes, paint) {
    const place = (thing, el) => {
      const [w, x, y, z] = numbers(el.getAttribute("quat"));
      thing.position.fromArray(numbers(el.getAttribute("pos")));
      thing.quaternion.set(x, y, z, w).normalize();
      return thing;
    };
    const turns = new THREE.Group(), name = el.getAttribute("name");
    for (const part of el.children) {
      if (part.tagName === "joint") this.joints[part.getAttribute("name")] = turns;
      if (part.tagName === "body") turns.add(this.body(part, shapes, paint));
      if (part.getAttribute("class") !== "visual") continue;
      const mesh = part.getAttribute("mesh"), thing = place(new THREE.Mesh(undefined, paint(mesh)), part);
      thing.castShadow = thing.receiveShadow = !thing.material.transparent;
      thing.visible = false;
      shapes(mesh).then(shape => { thing.geometry = shape; thing.visible = true; });
      turns.add(thing);
    }
    if (name === "gripper") this.gripper = turns;
    return place(new THREE.Group(), el).add(turns);
  }

  pose(q, offsets) {  // LeRobot's degrees, and % open for the gripper
    Object.entries(this.joints).forEach(([name, turns], i) => { turns.rotation.z = rad(i < 5 ? q[i] + offsets[i] : q[5] * 1.33 - 10); });
    this.root.updateMatrixWorld(true);
  }

  tip() { return this.gripper.localToWorld(TIP.clone()); }
}

function glyph(text) {
  const c = Object.assign(document.createElement("canvas"), { width: 128, height: 128 }), g = c.getContext("2d");
  g.font = `600 ${text.length > 1 ? 40 : 76}px "Segoe UI", sans-serif`;
  g.textAlign = "center", g.textBaseline = "middle", g.fillStyle = "#e9eff1";
  g.fillText(text, 64, 68);
  return Object.assign(new THREE.CanvasTexture(c), { colorSpace: THREE.SRGBColorSpace, anisotropy: 4 });
}

class Keyboard {  // its frame: x to the right for whoever types, y towards the numbers, z up, and 0 where the tip is when a key goes down
  constructor(keys, name) {
    this.root = new THREE.Group();
    this.caps = {};
    this.place = keys;
    this.name = name;
    this.marks = new THREE.InstancedMesh(new THREE.CircleGeometry(.0019, 20), new THREE.MeshBasicMaterial(), SPOTS);
    this.marks.count = 0;
    this.marks.frustumCulled = false;
  }

  build(pitch, row) {
    this.pitch = pitch, this.row = row;
    this.root.clear();
    const slab = new THREE.Mesh(new THREE.BoxGeometry(15.4 * pitch, 5.5 * row, .012), new THREE.MeshStandardMaterial({ color: 0x15191c, roughness: .7 }));
    slab.position.set(6.95 * pitch, -2 * row, -.0125);
    slab.receiveShadow = slab.castShadow = true;
    this.root.add(slab, this.marks);
    for (const [key, [x, y, wide]] of Object.entries(this.place)) {
      const box = new THREE.BoxGeometry(wide * pitch - .0016, row - .0016, .008), at = box.attributes.position;
      for (let i = 0; i < at.count; i++) if (at.getZ(i) > 0) at.setXY(i, at.getX(i) - Math.sign(at.getX(i)) * .002, at.getY(i) - Math.sign(at.getY(i)) * .0022);
      box.computeVertexNormals();
      const side = ["\b", "\t", "\n", "shift"].includes(key);
      const color = side ? 0x2fa39a : 0x2c363d, cap = new THREE.Mesh(box, new THREE.MeshStandardMaterial({ color, roughness: .55 }));
      cap.userData.color = color;
      cap.position.set(x * pitch, -y * row, 0);
      cap.castShadow = cap.receiveShadow = true;
      const label = new THREE.Mesh(new THREE.PlaneGeometry(.014, .014), new THREE.MeshBasicMaterial({ map: glyph(this.name(key)), transparent: true, depthWrite: false }));
      label.position.z = .0042;
      this.root.add(cap.add(label));
      this.caps[key] = cap;
    }
  }

  show(map, spots) {  // map: mm = map @ [1, across, down]
    const [at, across, down] = [0, 1, 2].map(i => new THREE.Vector3(...map.map(r => r[i] / 1000)));
    if (!this.pitch || Math.abs(this.pitch - across.length()) > 1e-5) this.build(across.length(), down.length());
    const x = across.clone().normalize(), z = down.clone().cross(across).normalize();
    this.root.matrixAutoUpdate = false;
    this.root.matrix.makeBasis(x, z.clone().cross(x), z).setPosition(at);
    this.root.updateMatrixWorld(true);
    spots.slice(-SPOTS).forEach(([a, b, right], i, all) => {
      this.marks.setMatrixAt(i, new THREE.Matrix4().makeTranslation(a * this.pitch, -b * this.row, .0024));
      this.marks.setColorAt(i, new THREE.Color(right ? IS : NO));
      this.marks.count = all.length;
    });
    if (!spots.length) this.marks.count = 0;
    this.marks.instanceMatrix.needsUpdate = true;
    if (this.marks.instanceColor) this.marks.instanceColor.needsUpdate = true;
  }

  under(tip) {  // the caps give way to the fingertip. Returns where that is: across and down in keys, and mm over them
    const p = this.root.worldToLocal(tip.clone());
    for (const [key, cap] of Object.entries(this.caps)) {
      const [x, y, wide] = this.place[key], over = Math.abs(p.x / this.pitch - x) < wide / 2 && Math.abs(-p.y / this.row - y) < .5;
      cap.position.z = -.002 + (over ? Math.min(0, Math.max(-.004, p.z)) : 0);
    }
    return [p.x / this.pitch, -p.y / this.row, p.z * 1000];
  }

  aim(key) { for (const [k, cap] of Object.entries(this.caps)) cap.material.color.set(k === key ? TO : cap.userData.color); }
}

export class Twin {
  constructor(el, name) {
    this.el = el, this.name = name;
    this.renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "low-power" });
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 1.5));
    this.renderer.shadowMap.enabled = true;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    el.prepend(this.renderer.domElement);
    const s = this.scene = new THREE.Scene(), back = 0x12181b;
    s.background = new THREE.Color(back);
    s.fog = new THREE.Fog(back, .9, 1.8);
    this.camera = new THREE.PerspectiveCamera(32, 1, .02, 5);
    this.camera.up.set(0, 0, 1);
    this.camera.position.set(-.29, .43, .38);
    this.orbit = new OrbitControls(this.camera, this.renderer.domElement);
    this.orbit.target.set(.14, .01, .08);
    this.orbit.addEventListener("change", () => { this.stale = true; });
    this.orbit.update();
    const sun = new THREE.DirectionalLight(0xffffff, 2.4);
    sun.position.set(-.1, .5, .8);
    sun.castShadow = true;
    sun.shadow.mapSize.set(1024, 1024);
    Object.assign(sun.shadow.camera, { left: -.4, right: .4, top: .4, bottom: -.4, near: .1, far: 1.6 });
    sun.shadow.intensity = .6, sun.shadow.bias = -.0005, sun.shadow.normalBias = .001;
    const desk = new THREE.Mesh(new THREE.PlaneGeometry(4, 4), new THREE.MeshStandardMaterial({ color: 0x1b2327, roughness: 1 }));
    desk.receiveShadow = true;
    const grid = new THREE.GridHelper(2, 40, 0x35424a, 0x222c31);
    grid.rotation.x = Math.PI / 2, grid.position.z = .0004;
    s.add(sun, new THREE.HemisphereLight(0xdfeef2, 0x4a5a63, 1.5), desk, grid);

    const dots = new THREE.BufferGeometry();
    dots.setAttribute("position", new THREE.BufferAttribute(new Float32Array(3 * TRAIL), 3));
    dots.setAttribute("color", new THREE.BufferAttribute(new Float32Array(4 * TRAIL).map((_, i) => i % 4 < 3 ? [.21, .82, .73][i % 4] : (i >> 2) / TRAIL), 4));
    this.trail = new THREE.Points(dots, new THREE.PointsMaterial({ size: .0032, vertexColors: true, transparent: true, depthWrite: false }));
    this.trail.frustumCulled = false;
    this.beam = new THREE.Mesh(new THREE.CylinderGeometry(.0006, .0006, .05).rotateX(Math.PI / 2).translate(0, 0, .027), new THREE.MeshBasicMaterial({ color: TO }));
    this.beam.visible = false;
    s.add(this.trail, this.beam);
    this.was = [], this.q = null, this.seen = 0;
    new ResizeObserver(() => this.resize()).observe(el);
    this.load();
  }

  async load() {
    const xml = new DOMParser().parseFromString(await (await fetch("/model/so101_new_calib.xml")).text(), "text/xml"), known = {};
    const shapes = name => known[name] ??= stl(name).then(shape => { this.stale = true; return shape; });
    const white = new THREE.MeshStandardMaterial({ color: 0xd8d5ca, roughness: .6, flatShading: true }), black = new THREE.MeshStandardMaterial({ color: 0x16191b, roughness: .5, flatShading: true });
    const amber = new THREE.MeshBasicMaterial({ color: TO, transparent: true, opacity: .3 });
    this.arm = new Arm(xml, shapes, name => name.startsWith("sts3215") ? black : white);
    this.ghost = new Arm(xml, shapes, () => amber);
    for (const part of ["shoulder_pan", "shoulder_lift", "elbow_flex"].flatMap(j => this.ghost.joints[j].children).concat(this.ghost.root.children[0].children[0].children)) if (part.isMesh) part.material = new THREE.MeshBasicMaterial({ visible: false });  // the whole of it would hide the arm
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
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.stale = true;
  }

  show(q, state, key, spots) {  // q: the six joints as measured. key: the one it goes for
    this.want = q, this.state = state, this.key = key, this.spots = spots;
  }

  draw(t) {
    requestAnimationFrame(t => this.draw(t));
    if (t - this.seen < 30) return;  // about 30 pictures a second are plenty
    const dt = t - this.seen, s = this.state, typing = s?.typing;
    this.seen = t;
    if (s && this.want) {
      const near = 1 - Math.exp(-dt / 45), q = this.q ? this.q.map((v, i) => v + (this.want[i] - v) * near) : [...this.want];
      if (!this.q || q.some((v, i) => Math.abs(v - this.q[i]) > .002) || this.told !== this.spots) {
        this.q = q, this.told = this.spots, this.stale = true;
        for (const arm of [this.arm, this.ghost]) arm.root.position.fromArray(s.origin).multiplyScalar(-.001);
        this.arm.pose(q, s.offsets);
        this.follow(typing);
      }
    }
    if (this.stale) this.renderer.render(this.scene, this.camera);
    this.stale = false;
  }

  follow(typing) {
    const tip = this.arm.tip(), at = this.trail.geometry.attributes.position;
    if (!this.was.length || tip.distanceTo(this.was.at(-1)) > .0008) this.was = [...this.was.slice(1 - TRAIL), tip];
    this.was.forEach((p, i) => at.setXYZ(i + TRAIL - this.was.length, p.x, p.y, p.z));
    for (let i = 0; i < TRAIL - this.was.length; i++) at.setXYZ(i, tip.x, tip.y, tip.z);
    at.needsUpdate = true;
    this.over = null;
    if (typing?.map) {
      if (!this.keyboard) this.scene.add((this.keyboard = new Keyboard(typing.keys, this.name)).root);
      this.keyboard.show(typing.map, this.spots);
      this.keyboard.aim(this.key);
      this.over = this.keyboard.under(tip);
    }
    if (this.keyboard) this.keyboard.root.visible = !!typing?.map;
    const there = this.key && typing?.at?.[this.key], aimed = this.state.points?.at(-1);
    this.ghost.root.visible = !!there;
    this.beam.visible = !!there || aimed?.length > 2;
    if (aimed?.length > 2) this.beam.position.set(aimed[2] / 1000, aimed[3] / 1000, 0);
    if (there) {
      this.ghost.pose([...there, 5], this.state.offsets);
      const [x, y] = typing.keys[this.key];
      this.beam.position.set(...typing.map.map(r => (r[0] + r[1] * x + r[2] * y) / 1000));
    }
  }
}
