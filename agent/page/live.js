// Puts what live.py sends on the page. It sends back nothing.
import { Twin } from "./twin.js";

const $ = (what, where = document) => where.querySelector(what), JOINTS = { shoulder_pan: "Base", shoulder_lift: "Shoulder", elbow_flex: "Elbow", wrist_flex: "Wrist tilt", wrist_roll: "Wrist turn", gripper: "Jaws" };
const NAMES = { " ": "space", "\b": "⌫", "\n": "↵", "\t": "⇥", shift: "⇧" }, name = key => NAMES[key] ?? key.toUpperCase();
const put = (el, text) => { if (el.textContent !== text) el.textContent = text; };
const make = (tag, props = {}, ...inside) => { const el = Object.assign(document.createElement(tag), props); el.append(...inside); return el; };
const svg = (tag, props, ...inside) => { const el = document.createElementNS("http://www.w3.org/2000/svg", tag); for (const [k, v] of Object.entries(props)) el.setAttribute(k, v); el.append(...inside); return el; };
const twin = new Twin($("#twin"), name);
let last = null;

// --- the pictures ---

const canvases = [$("#high canvas"), $("#low canvas"), $("#sees canvas")], busy = [];
async function picture(data) {
  const i = new Uint8Array(data, 0, 1)[0], canvas = canvases[i];
  if (busy[i] || document.hidden) return;
  busy[i] = true;
  try {
    const im = await createImageBitmap(new Blob([new Uint8Array(data, 1)], { type: "image/jpeg" }));
    canvas.getContext("2d", { willReadFrequently: true }).drawImage(im, 0, 0, canvas.width, canvas.height);  // drawn by the CPU: 300 MB less than by the GPU
    im.close();
    if (i === 2) aims(canvas.getContext("2d"));
  } catch { /* half a picture: the next one is on its way */ }
  busy[i] = false;
}

function aims(g) {  // the points the next move is about, in the robot's own picture
  const points = last?.state?.points ?? [];
  const close = points.length === 2 && Math.hypot(points[0][0] - points[1][0], points[0][1] - points[1][1]) < 200;  // two sides of one thing
  g.strokeStyle = g.fillStyle = "#ffb224", g.lineWidth = 2, g.font = '600 17px "Segoe UI"';
  g.beginPath();
  points.forEach(([x, y]) => g.lineTo(x / 2, y / 2));
  g.stroke();
  for (const [x, y] of points) g.beginPath(), g.arc(x / 2, y / 2, 5, 0, 7), g.stroke();
  g.strokeStyle = "#12181b", g.lineWidth = 5, g.lineJoin = "round";
  for (const [x, y, ahead, left] of close ? [points[0].map((v, i) => (v + points[1][i]) / 2)] : points) {
    if (ahead === undefined) continue;
    const text = [`${ahead.toFixed(0)} mm ahead, ${Math.abs(left).toFixed(0)} ${left > 0 ? "left" : "right"}`, Math.min(x / 2 + 18, 440), Math.max(y / 2 - 14, 20)];
    g.strokeText(...text), g.fillText(...text);
  }
}

let outline = null;
function webcams(all) {
  [["#high", "from above"], ["#low", "from the side"]].forEach(([id, which], i) => put($(`${id} i`), all[i].wrong && `The webcam ${which} ${all[i].wrong}`));
  outline = all[0].keys;
}

function overlay({ state: s, key, down, right }) {  // overlay.py found the keyboard in the picture: this draws the keys there
  const g = $("#high .over").getContext("2d"), H = outline;
  g.clearRect(0, 0, 1280, 720);
  if (!H || !s?.typing) return;
  const at = (x, y) => { const w = H[2][0] * x + H[2][1] * y + H[2][2]; return [0, 1].map(i => (H[i][0] * x + H[i][1] * y + H[i][2]) / w); };
  for (const [k, [x, y, wide]] of Object.entries(s.typing.keys)) {
    const a = x - wide / 2 + .07, b = x + wide / 2 - .07;
    g.beginPath();
    for (const p of [[a, y - .43], [b, y - .43], [b, y + .43], [a, y + .43]]) g.lineTo(...at(...p));
    g.closePath();
    const [fill, line] = down.includes(k) ? right ? ["#35d0bab0", "#35d0ba"] : ["#ff6257b0", "#ff6257"] : k === key ? ["#ffb22470", "#ffb224"] : [null, "#ffffff70"];
    g.strokeStyle = line, g.lineWidth = fill ? 4 : 1.5;
    if (fill) g.fillStyle = fill, g.fill();
    g.stroke();
  }
}

// --- the state ---

function header({ status: [which, label, detail], state: s }) {
  $("#top").className = which;
  document.body.classList.toggle("sim", !!s && !s.real);
  put($("#which"), s ? s.real ? "The real arm" : "Simulated" : "");
  put($("#status strong"), label);
  put($("#status span"), detail);
  document.title = `${label} · the arm, live`;
  $("#stop").style.display = s ? "" : "none";
  if (!s) return;
  $("#stopkeys").hidden = !s.real;  // a simulated one doesn't listen to them
  $("#esc").hidden = which !== "typing";
  put($("#stop a"), s.url.replace("http://", ""));
  $("#stop a").href = s.url;
  const why = !s.real ? "Your real desk. The simulated arm isn't on it" : s.blind ? "For you: the arm types by feel, and by what the computer hears" : "For you: the arm uses only the picture under “What Claude sees”";
  for (const id of ["#high", "#low"]) put($(`${id} p`), why + (id === "#high" && outline && s.typing ? ". The outlines were found in this picture" : ""));
}

const rows = Object.entries(JOINTS).map(([joint, label]) => {
  const cells = [make("span", { textContent: label }), make("b"), make("canvas"), make("b"), make("span")];
  $("#joints div").append(...cells);
  return { joint, cells, lag: [] };
});
function joints(heard) {
  const now = performance.now();
  for (const { joint, cells: [, angle, canvas, behind, warm], lag } of rows) {
    const is = heard.Present_Position?.[joint], goal = heard.Goal_Position?.[joint], hot = heard.Present_Temperature?.[joint];
    if (is === undefined) continue;
    put(angle, joint === "gripper" ? `${is.toFixed(0)} %` : `${is.toFixed(1)}°`);
    put(warm, hot === undefined ? "" : `${hot} °C`);
    if (goal === undefined) continue;
    put(behind, `${(goal - is).toFixed(1)}°`);
    lag.push([now, goal - is]);
    while (lag[0][0] < now - 20000) lag.shift();
    const g = canvas.getContext("2d"), w = canvas.width = canvas.clientWidth, h = canvas.height = canvas.clientHeight, y = v => h / 2 - Math.max(-1, Math.min(1, v / 6)) * (h / 2 - 2);
    g.strokeStyle = "#2f3a40", g.beginPath(), g.moveTo(0, h / 2), g.lineTo(w, h / 2), g.stroke();
    g.strokeStyle = "#35d0ba", g.lineWidth = 1.5, g.beginPath();
    for (const [t, v] of lag) g.lineTo(w - (now - t) / 20000 * w, y(v));
    g.stroke();
  }
}

// --- typing ---

function text(m) {
  const t = m.state?.typing, asked = t?.text ?? "", there = t?.there ?? "", signs = c => c.replaceAll("\n", "↵\n").replaceAll("\t", "⇥");
  let good = 0;
  while (good < there.length && there[good] === asked[good]) good++;
  const rest = asked.slice(good), wrong = there.slice(good), on = m.key;
  const line = $("#line"), sum = JSON.stringify([asked, there, !!on]);
  if (line.dataset.sum !== sum) {
    line.dataset.sum = sum;
    line.replaceChildren(make("b", { textContent: signs(asked.slice(0, good)) }), make("s", { textContent: signs(wrong) }),
      make(on ? "u" : "span", { textContent: signs(rest.slice(0, 1)) }), signs(rest.slice(1)));
    if (!asked) line.textContent = "Nothing to type yet";
    const at = line.children[2];
    if (at) line.scrollTop = at.offsetTop - line.offsetTop - line.clientHeight / 2;
  }
  put($("#text small"), asked ? `${good} of ${asked.length} characters are there` + (m.keys ? `, ${m.keys} keys pressed, ${m.wrong || "none"} wrong` + (m.seconds > 3 ? `, ${(m.seconds / m.keys).toFixed(1)} s each` : "") : "") : "");
  put($("#next kbd"), on ? name(on) : "");
  put($("#next span"), on ? { "\b": "taking one back", shift: "for the next key" }[on] ?? "is next" : "");
}

let caps = null, keys = null;
const spots = svg("g", {}), tip = svg("circle", { id: "tip", r: .2 });
function map(m) {
  const s = m.state, t = s?.typing;
  $("#text").hidden = s && !t;
  $("#map").hidden = !t || !t.text && !t.map && !s.blind;
  $("#sees").hidden = s?.blind || !s?.real && !s?.points?.length && !$("#map").hidden;
  if (!t) return;
  if (!caps) {
    caps = {};
    for (const [key, [x, y, wide]] of Object.entries(t.keys)) {
      caps[key] = svg("rect", { x: x - wide / 2 + .05, y: y - .45, width: wide - .1, height: .9, rx: .12 });
      caps[key].classList.toggle("side", ["\b", "\t", "\n", "shift"].includes(key));
    }
    $("#map svg").setAttribute("viewBox", "-.65 -.6 15.3 5.2");
    $("#map svg").append(...Object.values(caps), spots, ...Object.entries(t.keys).map(([key, [x, y]]) => svg("text", { x, y }, name(key))), tip);
  }
  const got = new Set(m.state.said.flatMap(s => s.match(/^write: got (the space bar|.)/)?.[1].replace("the space bar", " ").toLowerCase() ?? [])), learning = !t.map;
  for (const [key, cap] of Object.entries(caps)) {
    cap.classList.toggle("to", key === m.key || learning && got.has(key));
    cap.classList.toggle("hit", m.down.includes(key) && m.right);
    cap.classList.toggle("miss", m.down.includes(key) && !m.right);
    cap.classList.toggle("show", learning && "1-z/ ".includes(key));
  }
  put($("#map small"), learning ? `somebody has to show it the five outlined keys: ${got.size} so far` : m.off ? `moved since it was shown them: ${m.off}` : "worked out from the five it was shown");
  if (keys !== JSON.stringify(m.spots)) {
    keys = JSON.stringify(m.spots);
    spots.replaceChildren(...m.spots.map(([cx, cy, right], i, all) => svg("circle", { cx, cy, r: .1, class: right ? "" : "no", opacity: .35 + .65 * i / all.length })));
  }
  const over = !learning && twin.over;
  tip.style.display = over ? "" : "none";
  if (over) tip.setAttribute("cx", over[0]), tip.setAttribute("cy", over[1]), tip.setAttribute("r", .16 + Math.max(0, Math.min(1, over[2] / 80)));
}

// --- the program, and what happened ---

const WORDS = /("""[^]*?"""|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*')|(#.*)|\b(write|pick|place|push|grab|drop|watch|again|wait|look|mm|pixel|policy|print)(?=\()/g;
let shown = "";
function program({ program: code, line }) {
  const list = $("#program ol");
  if (code !== shown) {
    shown = code;
    let from = 0;
    const parts = [];
    for (const m of code.matchAll(WORDS)) {
      parts.push([null, code.slice(from, m.index)], [m[1] ? "q" : m[2] ? "i" : "em", m[0]]);
      from = m.index + m[0].length;
    }
    const lines = [[]];
    for (const [tag, text] of [...parts, [null, code.slice(from)]]) text.split("\n").forEach((piece, i) => {
      if (i) lines.push([]);
      if (piece) lines.at(-1).push(tag ? make(tag, { textContent: piece }) : piece);
    });
    list.replaceChildren(...lines.map(inside => make("li", {}, make("div", {}, ...inside))));
  }
  const now = line && list.children[line - 1];
  if (now === list.now) return;
  list.now?.classList.remove("now");
  now?.classList.add("now");
  now?.scrollIntoView({ block: "nearest" });
  list.now = now;
  put($("#program small"), now ? `at line ${line}` : code ? "done" : "none yet");
}

const story = new Map();
function events(news) {
  const list = $("#story ol"), low = list.scrollHeight - list.scrollTop - list.clientHeight < 60;
  for (const e of news) {
    if (!story.has(e.id)) {
      story.set(e.id, make("li", { className: e.kind }, make("span", {}, make("b"), make("span"))));
      story.get(e.id).dataset.at = e.at;
      list.append(story.get(e.id));
    }
    const [head, rest] = story.get(e.id).firstChild.children, cut = e.kind === "wrong" ? e.text.indexOf(". ") + 1 : 0;
    put(head, e.text.slice(0, cut)), put(rest, e.text.slice(cut).replace(/^write: |\n?```/g, ""));
  }
  if (low) list.scrollTop = list.scrollHeight;
}

// --- the line to live.py ---

function connect() {
  const line = new WebSocket(`ws://${location.host}/feed`);
  line.binaryType = "arraybuffer";
  line.onopen = () => { story.clear(); $("#story ol").replaceChildren(); };
  line.onmessage = ({ data }) => {
    if (typeof data !== "string") return picture(data);
    const m = JSON.parse(data);
    if (m.webcams) return webcams(m.webcams);
    if (m.events) return events(m.events);
    last = m;
    header(m);
    text(m);
    map(m);
    overlay(m);
    if (!m.state) return;
    joints(m.state.heard);
    program(m.state);
    const q = Object.keys(JOINTS).map(j => m.state.heard.Present_Position?.[j] ?? 5);
    twin.show(q, m.state, m.key, m.spots);
  };
  line.onclose = () => {
    header({ status: ["off", "This page has lost live.py", "It carries on by itself once that runs again"], state: last?.state });
    webcams([{ wrong: "has no live.py to come through" }, { wrong: "has no live.py to come through" }]);
    setTimeout(connect, 1000);
  };
}
connect();
