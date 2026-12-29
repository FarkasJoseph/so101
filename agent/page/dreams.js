// What goes on in the copies of the desk, as little scenes that move while they are worked out. One renderer draws all of them, on one canvas that lies behind the cards. See dreams.py for what
// comes in. In metres, in the simulation's own frame: x ahead of the arm, y to its left, z up.
import * as THREE from "three";
import { OrbitControls } from "./three/OrbitControls.js";
import { Arm, robot, TIP } from "./twin.js?3";

const MOST = 12, STALE = 75, PACE = 3;  // scenes at once, s that one goes on playing once it is over, and how much faster than the arm: a copy is quicker still, but nobody could follow that
const WHOSE = { now: "#f0b04f", next: "#f0b04f", later: "#f0b04f", idea: "#f0ece5", helper: "#e79ac6", found: "#e79ac6" };  // as in live.css
const ENDED = { yes: "#63cf90", no: "#ff8273", unsure: "#9b958b" }, ended = ({ said }) => said.ended && (said.how || "yes");
const TINTS = { domino: 0xf4efe4, eraser: 0xee8fa4, mouse: 0x55585e, cup: 0xcfe6f7, bottle: 0xbfe0ea, pen: 0x3f63b8, box: 0xd8c6a4, thing: 0x9b958b };
const make = (tag, props = {}, ...inside) => { const el = Object.assign(document.createElement(tag), props); el.append(...inside); return el; };
const put = (el, text) => { if (el.textContent !== text) el.textContent = text; };
const secs = s => `${s < 9.95 ? s.toFixed(1) : Math.round(s)} s`;

export function whose({ which, helper, again }) {  // [kind, in words, which of them]
  const [, k] = /(\w)$/.exec(which) ?? [], step = +/^step (\d)/.exec(which)?.[1];
  return which.startsWith("program") ? ["idea", `idea ${k}`] : which.startsWith("a helper") ? ["helper", `helper ${helper || ""}, way ${k}`.replace(" ,", ",")] : which.startsWith("what a helper") ? ["found", `helper ${helper || ""} found this`]
    : step === 2 ? ["next", "the next step"] : step ? ["later", `${step - 1} steps ahead`] : ["now", "what the arm has just begun"];
}

const batch = ({ which, helper, at }) => `${which} ${helper} ${at}`;  // all copies with the same of these are in one scene

// --- what is in a scene ---

function lighter(faces, cell = .0016) {  // the arm's own parts have 400,000 triangles, for a printer. This one joins corners that are nearer than that (m), and rounds off what isn't an edge
  const from = faces.attributes.position.array, at = new Map(), sums = [], of = new Uint32Array(from.length / 3);
  for (let i = 0; i < of.length; i++) {
    const [x, y, z] = [from[3 * i], from[3 * i + 1], from[3 * i + 2]], key = (Math.round(x / cell) + 500) * 1e6 + (Math.round(y / cell) + 500) * 1e3 + Math.round(z / cell) + 500;
    let k = at.get(key);
    if (k === undefined) at.set(key, k = sums.length), sums.push([0, 0, 0, 0, []]);
    const sum = sums[k];
    sum[0] += x, sum[1] += y, sum[2] += z, sum[3]++, of[i] = k;
  }
  const places = sums.map(([x, y, z, n]) => [x / n, y / n, z / n]), kept = [], seen = new Set();
  for (let i = 0; i < of.length; i += 3) {
    const [a, b, c] = [of[i], of[i + 1], of[i + 2]], same = [a, b, c].sort((p, q) => p - q).join();
    if (a === b || b === c || a === c || seen.has(same)) continue;
    seen.add(same);
    const [p, q, r] = [places[a], places[b], places[c]], u = q.map((v, j) => v - p[j]), v = r.map((w, j) => w - p[j]);
    const n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]], size = Math.hypot(...n);
    if (!size) continue;
    const face = { corners: [a, b, c], n, to: n.map(w => w / size) };
    kept.push(face);
    for (const k of face.corners) sums[k][4].push(face);
  }
  const position = new Float32Array(9 * kept.length), normal = new Float32Array(9 * kept.length);
  kept.forEach(({ corners, to }, i) => corners.forEach((k, j) => {
    const n = [0, 0, 0];
    for (const other of sums[k][4]) if (to[0] * other.to[0] + to[1] * other.to[1] + to[2] * other.to[2] > .77) for (let w = 0; w < 3; w++) n[w] += other.n[w];
    const size = Math.hypot(...n) || 1;
    position.set(places[k], 9 * i + 3 * j), normal.set(n.map(w => w / size), 9 * i + 3 * j);
  }));
  return new THREE.BufferGeometry().setAttribute("position", new THREE.BufferAttribute(position, 3)).setAttribute("normal", new THREE.BufferAttribute(normal, 3));
}

const dots = {}, dotted = (color, size, opacity) => dots[color + size] ??= new THREE.PointsMaterial({ color, size, opacity, sizeAttenuation: false, transparent: true, depthWrite: false });
const paints = {}, paint = (color, more = {}) => paints[color + JSON.stringify(more)] ??= new THREE.MeshStandardMaterial({ color, roughness: .62, ...more });
const EDGE = new THREE.LineBasicMaterial({ color: 0x1a1511, transparent: true, opacity: .35 }), RIM = new THREE.MeshBasicMaterial({ color: 0xe9f5ff, transparent: true, opacity: .75 });
const CLEAR = [THREE.BackSide, THREE.FrontSide].map(side => new THREE.MeshStandardMaterial({ color: 0xcfe6f7, transparent: true, opacity: .2, roughness: .15, side, depthWrite: false }));
const solid = (shape, look, shadow = true) => Object.assign(new THREE.Mesh(shape, look), { castShadow: shadow, receiveShadow: shadow });

function tint(name) {  // a colour that stands in its name, or what such things mostly have
  const words = name.split(" ").slice(0, -1);
  return words.map(word => CSS.supports("color", word) ? new THREE.Color(word).getHex() : 0).find(color => color) ?? TINTS[words.at(-1)] ?? TINTS.thing;
}

function thing([name, shape, [long, wide, high], parts]) {  // each around its own middle. mm
  const all = new THREE.Group(), color = tint(name);
  if (shape === "cup") {  // table.py builds it so: open, and narrower at its foot
    const rim = long / 2000, foot = long * .27 / 1000, tall = high / 1000, ring = (r, z, thick) => solid(new THREE.TorusGeometry(r, thick, 6, 40).translate(0, 0, z), RIM, false);
    const wall = new THREE.LatheGeometry([[0, 0], [foot, 0], [rim, tall]].map(([r, z]) => new THREE.Vector2(r, z)), 40).rotateX(Math.PI / 2).translate(0, 0, -tall / 2);
    all.add(...CLEAR.map((look, i) => Object.assign(solid(wall, look, false), { castShadow: !i })), ring(rim, tall / 2, .0011), ring(foot, -tall / 2, .0007));
    return all;
  }
  let at = -(parts?.length ? parts.reduce((sum, part) => sum + part[3], 0) : long) / 2000;
  for (const [kind, a, b, c] of parts?.length ? parts : [["square", wide, high, long]]) {  // one after the other along its long side
    const body = kind === "round" ? new THREE.CylinderGeometry(a / 2000, a / 2000, c / 1000, 32).rotateZ(Math.PI / 2) : new THREE.BoxGeometry(c / 1000, a / 1000, b / 1000);
    body.translate(at + c / 2000, 0, 0), at += c / 1000;
    all.add(solid(body, paint(color, name.startsWith("thing") ? { transparent: true, opacity: .45 } : {})), new THREE.LineSegments(new THREE.EdgesGeometry(body, 40), EDGE));
  }
  return all;
}

function wood() {  // the desk: a pool of light where the arm is at work, and dark beyond that
  const c = Object.assign(document.createElement("canvas"), { width: 1024, height: 1024 }), g = c.getContext("2d");
  let seed = 7;
  const random = () => (seed = seed * 16807 % 2147483647) / 2147483647;  // the same each time
  g.fillStyle = "#8a6242", g.fillRect(0, 0, 1024, 1024);
  for (let i = 0; i < 420; i++) {
    const y = random() * 1100 - 40, bend = 30 * Math.sin(y / 130), dark = random() < .6;
    g.strokeStyle = dark ? `rgba(60,34,18,${.05 + .16 * random()})` : `rgba(214,164,116,${.04 + .1 * random()})`, g.lineWidth = .6 + 2.6 * random();
    g.beginPath(), g.moveTo(0, y), g.bezierCurveTo(340, y + bend, 680, y - bend * .7, 1024, y + 14 * random()), g.stroke();
  }
  const look = new THREE.MeshStandardMaterial({ map: Object.assign(new THREE.CanvasTexture(c), { colorSpace: THREE.SRGBColorSpace, anisotropy: 8 }), roughness: .7, transparent: true });
  look.pool = { value: new THREE.Vector3(.17, 0, .3) };  // x and y of its middle, and how wide it is
  look.onBeforeCompile = shader => {
    shader.uniforms.pool = look.pool;
    shader.vertexShader = shader.vertexShader.replace("#include <common>", "#include <common>\nvarying vec2 vPlace;").replace("#include <begin_vertex>", "#include <begin_vertex>\nvPlace = position.xy;");
    shader.fragmentShader = shader.fragmentShader.replace("#include <common>", "#include <common>\nuniform vec3 pool;\nvarying vec2 vPlace;").replace("#include <map_fragment>", "#include <map_fragment>\nfloat far = distance(vPlace, pool.xy) / pool.z;\ndiffuseColor.a *= pow(1. - smoothstep(.35, 1., far), 1.4);");
  };
  return look;
}

class Run {  // one program in one copy of the desk, as far as that has come
  constructor(said) {
    this.said = said, this.wide = 7 + 7 * said.things.length, this.rows = new Float32Array(400 * this.wide), this.n = 0;
    this.things = new THREE.Group().add(...said.things.map(thing));
    this.path = new THREE.BufferAttribute(new Float32Array(3 * 1500), 3), this.paths = 0, this.box = new THREE.Box3().expandByPoint(new THREE.Vector3(.02, 0, .1));
    this.trail = Object.assign(new THREE.Points(new THREE.BufferGeometry().setAttribute("position", this.path)), { frustumCulled: false });
  }

  gone() { this.things.traverse(one => one.geometry?.dispose()), this.trail.geometry.dispose(); }  // or the graphics card would keep all of it

  add(floats) {
    while ((this.n * this.wide) + floats.length > this.rows.length) { const more = new Float32Array(2 * this.rows.length); more.set(this.rows), this.rows = more; }
    this.rows.set(floats, this.n * this.wide), this.n += Math.floor(floats.length / this.wide);
  }

  get lasts() { return this.n ? this.rows[(this.n - 1) * this.wide] : 0; }

  row(t) {  // the last one before that moment
    let a = 0, b = this.n - 1;
    while (a < b) { const m = (a + b + 1) >> 1; if (this.rows[m * this.wide] <= t) a = m; else b = m - 1; }
    return a;
  }

  show(arm, t) {  // the arm and the things as they are at that moment
    const i = this.row(t), a = i * this.wide, b = Math.min(i + 1, this.n - 1) * this.wide, { rows } = this, gap = rows[b] - rows[a], f = gap > 0 ? Math.min(1, Math.max(0, (t - rows[a]) / gap)) : 0;
    const mix = j => rows[a + j] + (rows[b + j] - rows[a + j]) * f, many = this.things.children.length;
    arm.turn([1, 2, 3, 4, 5, 6].map(mix));
    this.things.children.forEach((one, k) => {
      const p = 7 + 3 * k, q = 7 + 3 * many + 4 * k, turned = o => [rows[o + q + 1], rows[o + q + 2], rows[o + q + 3], rows[o + q]];
      one.position.set(mix(p), mix(p + 1), mix(p + 2));
      one.quaternion.set(...turned(a)).slerp(turn.set(...turned(b)), f), one.visible = true;
    });
  }

  trace(arm) {  // where the fingertip has been, as far as it has come in
    for (; this.paths < Math.min(this.n, 1500); this.paths++) {
      arm.turn(this.rows.subarray(this.paths * this.wide + 1, this.paths * this.wide + 7));
      const tip = arm.tip();
      tip.toArray(this.path.array, 3 * this.paths), this.box.expandByPoint(tip), this.path.needsUpdate = true;
    }
    this.trail.geometry.setDrawRange(0, this.paths);
  }
}
const turn = new THREE.Quaternion();

async function kept(file) {  // one that is over: [what it was, all its poses]
  const data = new Uint8Array(await (await fetch(`/dreams/${file}`)).arrayBuffer()), cut = data.indexOf(10);
  return [JSON.parse(new TextDecoder().decode(data.subarray(0, cut))), new Float32Array(data.slice(cut + 1).buffer)];
}

// --- all of them ---

export class Dreams {
  constructor(ol, canvas, { over, pulls, opened = () => {} }) {  // over: the canvas above the desk's picture, where the arm's present move is drawn before the arm makes it. pulls: nobody sends the poses, so they
    // are fetched once a dream is over. opened(what that is, where to say more of it): somebody has made one large, or none is any more
    Object.assign(this, { ol, over, pulls, opened, runs: new Map(), cards: [], large: null, clock: 0, seen: 0, hand: null });
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, powerPreference: "low-power" });
    this.renderer.shadowMap.enabled = true, this.renderer.shadowMap.type = THREE.PCFShadowMap;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping, this.renderer.toneMappingExposure = 1.15;
    this.renderer.setScissorTest(true);
    const s = this.scene = new THREE.Scene(), sun = new THREE.DirectionalLight(0xffeeda, 3.4), back = new THREE.DirectionalLight(0x9cc2ff, 1.3);
    sun.position.set(.55, .42, .95), sun.target.position.set(.17, 0, 0), sun.castShadow = true, sun.shadow.mapSize.set(1024, 1024), sun.shadow.radius = 5, sun.shadow.normalBias = .0015, sun.shadow.bias = -.0004;
    Object.assign(sun.shadow.camera, { left: -.45, right: .45, top: .45, bottom: -.45, near: .2, far: 2 });
    back.position.set(-.7, -.5, .5);
    this.floor = solid(new THREE.PlaneGeometry(1.8, 1.8).translate(.16, 0, 0), wood());
    this.floor.castShadow = false;
    this.around = new THREE.Group(), this.trails = new THREE.Group();
    s.add(new THREE.HemisphereLight(0xfff6ea, 0x4a3a2c, 1.1), sun, sun.target, back, this.floor, this.around, this.trails);
    this.shell = new THREE.MeshStandardMaterial({ color: 0xf3efe8, roughness: .55 });
    this.camera = new THREE.PerspectiveCamera(30, 1, .05, 6), this.camera.up.set(0, 0, 1);
    this.eye = new THREE.PerspectiveCamera(40, 16 / 9, .05, 6);
    this.ghost = Object.fromEntries(Object.entries({ ...WHOSE, ...ENDED }).map(([kind, color]) => [kind, new THREE.MeshBasicMaterial({ color, transparent: true, opacity: kind in ENDED ? .09 : .13, depthWrite: false })]));
    new ResizeObserver(() => this.arrange()).observe(ol);
    this.load();
  }

  async load() {
    const light = {};
    this.arm = new Arm(await robot(), () => { this.fresh = true; }, (faces, motor, name) => solid(light[name] ??= lighter(faces), motor ? paint(0x2b2927) : this.shell));
    this.scene.add(this.arm.root);
    requestAnimationFrame(t => this.draw(t));
  }

  // --- what comes in ---

  hear(said) {  // a copy has begun with a program, or is through with one
    if (this.pulls && said.quiet) return;
    const run = this.runs.get(said.n) ?? new Run(said);
    run.said = said;
    if (this.pulls && said.ended && !run.n) kept(said.file).then(([, floats]) => { run.add(floats); for (const card of this.cards) if (card.runs[0] === run) card.first = false, this.words(card); });
    if (this.runs.get(said.n)) return this.words(this.cards.find(card => card.runs.includes(run)));
    this.runs.set(said.n, run);
    const same = this.cards.find(card => batch(card.runs[0].said) === batch(said));
    if (same && !said.again && !said.quiet) same.runs.unshift(run), Object.assign(same, { t: 0, rest: 0, first: !said.ended, marked: 0 });  // the best of a helper's many tries, once more by itself
    else if (same) same.runs.push(run);
    else if (!said.ended || this.now() - said.ended < STALE || this.cards.every(card => this.stale(card)) && !said.again) this.place(run);  // from before only as long as there is nothing newer
    this.words(this.cards.find(card => card.runs.includes(run))), this.tidy();
  }

  clear() {  // all of it is sent anew once the line is back
    this.open(null), this.run?.things.removeFromParent(), this.run = null;
    this.cards.forEach(card => card.li.remove()), this.runs.forEach(run => run.gone()), this.cards = [], this.runs.clear(), this.arrange();
  }

  tidy() {  // the newest stay, and all that there is a scene of
    const shown = new Set(this.cards.flatMap(card => card.runs));
    for (const [n, run] of [...this.runs].slice(0, -60)) if (!shown.has(run)) this.runs.delete(n), run.gone();
  }

  poses(n, floats) { this.runs.get(n)?.add(floats); }

  place(run) {  // in a free place, or in that of the one that has been over for longest. So the others stay where they are
    const card = this.card(run), old = this.cards.filter(card => card !== this.large && this.done(card)).sort((a, b) => a.runs[0].said.ended - b.runs[0].said.ended);
    const gone = this.cards.filter(other => other !== this.large && (this.stale(other) && !this.stale(card) || other.runs[0].said.which === run.said.which && other.runs[0].said.helper === run.said.helper && this.done(other)));
    if (this.cards.length - gone.length >= MOST && old.length) gone.push(old[0]);
    const rank = ({ kind, runs: [{ said }] }) => `${Object.keys(WHOSE).indexOf(kind)} ${batch(said)}`, after = this.cards.findIndex(other => rank(other) > rank(card));  // the arm's own first, and A before B
    const at = gone.length ? this.cards.indexOf(gone[0]) : after < 0 ? this.cards.length : after;
    this.cards.splice(at, gone.length ? 1 : 0, card);
    this.cards = this.cards.filter(other => !gone.includes(other)), gone.forEach(other => other.li.remove());
    this.ol.insertBefore(card.li, this.cards[this.cards.indexOf(card) + 1]?.li ?? null);
    this.words(card), this.arrange();
    return card;
  }

  done(card) { return card.runs.every(run => run.said.ended); }
  stale(card) { return this.done(card) && this.now() - Math.max(...card.runs.map(run => run.said.ended)) > STALE; }
  now() { return performance.now() / 1000 + this.clock; }  // clock: the server's less this page's, from live.js

  card(run) {
    const el = tag => make(tag), [kind, words] = whose(run.said);
    const card = { runs: [run], t: 0, first: !run.said.ended, rest: 0, at: { width: 4, height: 3 }, focus: new THREE.Vector3(.17, 0, .05), size: .3, kind, view: el("div"), who: el("b"), note: el("p"), does: el("h3"), moment: el("span"), bar: el("div"), had: el("i"), played: el("i"), others: el("em"), more: el("div") };
    card.li = make("li", { className: `whose-${kind}` }, card.view, make("header", {}, card.who, card.others, card.moment), card.bar, card.does, card.note, card.more);
    card.view.className = "view", card.moment.className = "moment", card.bar.className = "bar", card.more.className = "more", card.bar.append(card.had, card.played);
    put(card.who, words);
    card.li.onclick = e => { if (!e.target.closest(".more, .bar") && !card.dragged) this.open(card === this.large ? null : card); };
    card.li.onmouseenter = () => { if (card.rest === Infinity) card.t = card.rest = 0; };  // an old one goes through it once more
    card.bar.onclick = e => { if (card !== this.large) return this.open(card); const { left, width } = card.bar.getBoundingClientRect(); card.t = (e.clientX - left) / width * card.runs[0].lasts, card.first = false, card.rest = 0; };
    return card;
  }

  open(card) {
    if (this.large) this.large.orbit?.dispose(), this.large.orbit = null, this.large.li.classList.remove("large");
    this.large = card;
    if (card) {
      card.li.classList.add("large");
      if (card.rest === Infinity) card.t = card.rest = 0;
      card.free = this.camera.clone(), this.look(card, card.free, 0);  // from then on the mouse can turn it
      card.orbit = Object.assign(new OrbitControls(card.free, card.view), { enablePan: false, minDistance: .25, maxDistance: 2.5 });
      card.orbit.target.copy(card.focus), card.orbit.update();
      card.orbit.addEventListener("start", () => { card.was = card.free.position.clone(); });
      card.orbit.addEventListener("end", () => { card.dragged = card.was.distanceTo(card.free.position) > .004, setTimeout(() => { card.dragged = false; }, 50); });
    }
    this.opened(card?.runs[0].said, card?.more), this.arrange();
  }

  async replay(file) {  // one from before, that somebody has found among the thoughts
    let card = this.cards.find(card => card.runs[0].said.file === file);
    if (!card) {
      const [said, floats] = await kept(file), run = new Run({ ...said, n: file });
      this.runs.set(file, run), run.add(floats), card = this.place(run);
    }
    if (card !== this.large) this.open(card);
  }

  words(card) {
    if (!card) return;
    const [{ said }, ...others] = card.runs, shown = !card.first;  // how it ended is told once one has seen it
    card.li.className = `whose-${card.kind}${card === this.large ? " large" : ""}${said.ended && shown ? ` over ${ended(card.runs[0])}` : ""}${this.stale(card) ? " stale" : ""}`;
    put(card.does, said.does);
    put(card.note, said.ended && shown ? said.note.replace(/^./, c => c.toUpperCase()) : "begins");
    card.does.title = said.does, card.note.title = said.note ?? "";
    if (card.runs.some(run => run.said.quiet)) {
      const [did, many] = card.runs.map(run => run.said.tries ?? [0, 0]).reduce((a, b) => b[1] > a[1] ? b : a), more = card.runs.filter(run => !run.said.ended).length;
      put(card.others, many ? `${did} of ${many} went well` : more > 1 ? `${more} at once` : ""), card.others.className = did ? "yes" : many && !more ? "no" : "";
      card.others.title = "The same way in many copies, each time with other heights, angles or distances";
    } else {
      const same = others.filter(run => run.said.ended && run.said.note === said.note && (run.said.how || "") === (said.how || "")).length, over = others.filter(run => run.said.ended).length;
      put(card.others, !others.length ? "" : over < others.length ? `${others.length} more, all a little off` : same === over ? `the same in ${over} more` : `otherwise in ${over - same} of ${over} more`);
      card.others.title = "The same program in more copies, with everything a few mm off, smoother or rougher, lighter or heavier";
      card.others.className = over && over === others.length ? same === over ? ended(card.runs[0]) : "no" : "";
    }
    if (said.ended && shown && card.marked !== said.v) {
      card.marked = said.v, card.bar.querySelectorAll("u").forEach(u => u.remove());
      for (const [s, what] of said.moments ?? []) card.bar.append(Object.assign(make("u", { title: what }), { style: `left: ${100 * s / Math.max(.1, card.runs[0].lasts)}%`, className: /slips|ran into/.test(what) ? "no" : "" }));
    }
  }

  // --- where they are ---

  arrange() {  // as large as so many can be in what room there is
    const { ol, cards } = this, W = ol.clientWidth, H = ol.clientHeight, n = cards.length - !!this.large, words = 46, gap = 10;
    ol.classList.toggle("empty", !cards.length), ol.classList.toggle("small", !!this.large);
    for (const card of cards) card.li.style.gridArea = "";
    if (getComputedStyle(ol).gridAutoFlow === "column") return this.fresh = true, ol.style.gridTemplate = "";  // a narrow window has them in rows to swipe
    if (!W || !cards.length) return this.fresh = true;
    const top = this.large ? Math.round(n ? H * .7 : H) : 0, left = H - (top && n ? top + gap : 0);
    let best = [0, 1, 1];
    for (let cols = 1; cols <= Math.max(1, n); cols++) {
      const rows = Math.ceil(n / cols), wide = (W - (cols - 1) * gap) / cols, high = (left - (rows - 1) * gap) / rows - (this.large ? 24 : words), size = Math.min(wide, high * 1.45);
      if (size > best[0]) best = [size, cols, rows];
    }
    const [, cols, rows] = best;
    ol.style.gridTemplate = `${top ? `${top}px ` : ""}${n ? `repeat(${rows}, minmax(0, 1fr))` : ""} / repeat(${cols}, minmax(0, 1fr))`;
    if (top) this.large.li.style.gridArea = "1 / 1 / 2 / -1";
    this.fresh = true;
  }

  fit() {  // the canvas is as large as the list, and below it there is some more that nobody sees, for the desk's picture
    const { renderer, ol } = this, box = ol.getBoundingClientRect(), dots = Math.min(devicePixelRatio, 1.5), W = Math.max(Math.ceil(box.width), 640 / dots), H = Math.ceil(box.height) + 360 / dots, sum = `${W} ${H} ${dots}`;
    if (sum !== this.sum) this.sum = sum, this.high = H, renderer.setPixelRatio(dots), renderer.setSize(W, H);
    return box;
  }

  look(card, camera, sway) {
    const { width, height } = card.at, way = .5 + sway, up = .62, half = Math.atan(Math.tan(THREE.MathUtils.degToRad(15)) * Math.min(1, width / height)), far = card.size / Math.sin(half);
    camera.fov = 30, camera.aspect = width / height, camera.near = far / 20, camera.far = far * 4;
    camera.position.set(Math.cos(way) * Math.cos(up), Math.sin(way) * Math.cos(up), Math.sin(up)).multiplyScalar(far).add(card.focus);
    camera.lookAt(card.focus), camera.updateProjectionMatrix();
  }

  // --- each moment ---

  play(card, dt) {  // how far that one is. While it is worked out it stays behind what is there, then the end catches up, and after a rest it begins anew
    const [run] = card.runs, all = run.lasts, over = run.said.ended;
    if (card.rest > 0 && (card.rest -= dt) <= 0) card.t = 0;
    else if (card.rest <= 0) card.t += dt * (!card.first ? Math.min(4, Math.max(1.5, all / 7)) : over ? Math.max(PACE, (all - card.t) / 2) : PACE);
    if (card.t < all) return;
    card.t = all;
    if (over && card.rest <= 0) {
      card.rest = this.stale(card) && card !== this.large ? Infinity : 1.8;
      if (card.first) card.first = false, card.told?.();
      this.words(card);
    }
  }

  draw(t) {
    requestAnimationFrame(t => this.draw(t));
    const dt = Math.min(.2, (t - this.seen) / 1000);
    if (dt < .031) return;
    this.seen = t;
    const alive = this.cards.some(card => card.rest !== Infinity || card === this.large), hand = this.handed();
    if (!this.arm || !alive && !this.fresh && !hand) return;
    this.fresh = false;
    const { renderer, scene, arm, camera } = this, box = this.fit();
    renderer.setScissor(0, this.high - box.height, box.width, box.height), renderer.clear();
    const places = this.cards.map(card => card.view.getBoundingClientRect());  // all of them first, or the browser would lay out the page again for each
    if (box.width && box.height) for (const [i, card] of this.cards.entries()) {
      const [run, ...others] = card.runs, many = others.filter(other => other.said.quiet), { left, top, width, height } = places[i];
      if (!run.n || width < 20 || left > box.right || left + width < box.left) continue;
      card.at = { width, height }, this.play(card, dt);
      const x = left - box.left, y = this.high - (top - box.top) - height;  // from below
      renderer.setViewport(x, y, width, height), renderer.setScissor(x, y, width, height);
      run.trace(arm);
      const middle = run.box.getCenter(new THREE.Vector3()), size = Math.max(.17, Math.min(.36, run.box.getSize(new THREE.Vector3()).length() / 2)), near = card.settled ? 1 - Math.exp(-dt * 1.5) : card.settled = 1;
      card.focus.lerp(middle.setZ(Math.min(.1, middle.z + .01)), near), card.size += (size * 1.14 - card.size) * near;
      if (card.orbit) card.free.aspect = width / height, card.free.updateProjectionMatrix();
      else this.look(card, camera, .1 * Math.sin(t / 5200));
      for (const other of many) other.trace(arm), other.trail.material = dotted(ENDED[ended(other)] ?? WHOSE[card.kind], 1.8, .6), this.trails.add(other.trail);  // where the hand went in all of a helper's tries
      this.set(run, card.t, card.kind), this.floor.material.pool.value.set(card.focus.x, card.focus.y, 1.75 * card.size);
      renderer.render(scene, card.orbit ? card.free : camera);
      if (others.length) this.others(card, others.slice(-8));
      this.trails.clear();
      this.tell(card, run);
    }
    if (hand) this.before(hand);
  }

  set(run, t, kind) {  // the scene is that one's now
    const { scene, arm, floor, around } = this, { said } = run;
    if (this.run !== run) {
      this.run?.things.removeFromParent(), scene.add(run.things), this.run = run, floor.position.z = said.floor;
      if (this.stands !== JSON.stringify(said.around)) this.stands = JSON.stringify(said.around), around.clear(), around.add(...said.around.map(furniture));
    }
    this.trails.add(run.trail), run.trail.material = dotted(WHOSE[kind], 2.6, .85), run.trail.geometry.setDrawRange(0, Math.min(run.paths, run.row(t) + 1));
    run.show(arm, t);
  }

  others(card, runs) {  // see-through, in the same scene: how much hangs on where exactly all of it lies
    const { renderer, scene, arm, floor, trails, around, ghost } = this;
    renderer.autoClear = renderer.shadowMap.autoUpdate = floor.visible = trails.visible = around.visible = false, this.run.things.removeFromParent();
    for (const run of runs) if (run.n) {
      scene.overrideMaterial = run.said.quiet && ghost[ended(run)] || ghost[card.kind];
      scene.add(run.things), run.show(arm, Math.min(card.t, run.lasts));
      run.things.children.forEach((one, k) => { const first = this.run.things.children[k]; one.visible = !first || one.position.distanceTo(first.position) > .003 || one.quaternion.angleTo(first.quaternion) > .06; });  // else it would only colour that
      renderer.render(scene, card.orbit ? card.free : this.camera), run.things.removeFromParent();
    }
    renderer.autoClear = renderer.shadowMap.autoUpdate = floor.visible = trails.visible = around.visible = true, scene.overrideMaterial = null, scene.add(this.run.things);
  }

  tell(card, run) {
    const { said, lasts } = run, now = said.ended && !card.first ? said.moments?.findLast(([s]) => s <= card.t + .1 && card.t < s + 3) : null;
    card.played.style.width = `${100 * card.t / Math.max(.1, said.ended ? lasts : Math.max(lasts, 12))}%`, card.had.style.width = `${100 * lasts / Math.max(.1, said.ended ? lasts : Math.max(lasts, 12))}%`;
    put(card.moment, now?.[1] ?? ""), card.moment.className = `moment${/slips/.test(now?.[1]) ? " no" : ""}`;
    if (!said.ended || card.first) put(card.note, `${secs(card.t)} into it`);
  }

  // --- the arm's present move over the picture of the desk, a moment before the arm makes it ---

  handed() {  // hand: { program, at: how far the arm is with it (s) }, or null
    const { hand } = this, run = hand && [...this.runs.values()].findLast(({ said }) => !said.again && whose(said)[0] === "now" && said.program.trim() === hand.program.trim() && said.began > hand.since - 5);
    const on = !!run?.n && hand.at() < run.lasts;
    if (on !== !!this.on) this.on = on, this.over.classList.toggle("on", on), this.over.dispatchEvent(new Event("ghost"));
    return on && run;
  }

  before(run) {
    const { renderer, scene, eye, over, floor, around, trails, shell } = this, dots = renderer.getPixelRatio(), [x, y, z, a, b, c, d, e, f, g, h, i, fov] = run.said.eye;
    eye.matrixAutoUpdate = false, eye.matrix.set(a, b, c, x, d, e, f, y, g, h, i, z, 0, 0, 0, 1), eye.matrixWorldNeedsUpdate = true, eye.fov = fov, eye.updateProjectionMatrix();
    this.set(run, this.hand.at(), "now");
    floor.visible = around.visible = trails.visible = false, shell.color.set(0xffc23d);  // or one couldn't tell it from the real arm
    renderer.setViewport(0, 0, 640 / dots, 360 / dots), renderer.setScissor(0, 0, 640 / dots, 360 / dots), renderer.clear(), renderer.render(scene, eye);
    floor.visible = around.visible = trails.visible = true, trails.clear(), shell.color.set(0xf3efe8);
    const g2 = over.getContext("2d");
    g2.clearRect(0, 0, 640, 360), g2.drawImage(renderer.domElement, 0, renderer.domElement.height - 360, 640, 360, 0, 0, 640, 360);  // right away: afterwards the browser throws it away
  }
}

function furniture([kind, a, b, c, x, y, z, ...turned]) {  // what stands around the desk, half as large as that in each direction
  const shape = kind === 5 ? new THREE.CylinderGeometry(a, a, 2 * b, 32).rotateX(Math.PI / 2) : new THREE.BoxGeometry(2 * a, 2 * b, 2 * c), [w, i, j, k] = turned;
  const all = new THREE.Group().add(solid(shape, paint(0xb3ada3, { transparent: true, opacity: .07, depthWrite: false }), false), new THREE.LineSegments(new THREE.EdgesGeometry(shape, 40), new THREE.LineBasicMaterial({ color: 0xb3ada3, transparent: true, opacity: .13 })));
  all.position.set(x, y, z), all.quaternion.set(i, j, k, w);
  return all;
}
