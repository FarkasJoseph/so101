// Puts what live.py sends on the page, and sends back which button was pressed.
import { Twin } from "./twin.js";

const $ = (what, where = document) => where.querySelector(what), CALM = matchMedia("(prefers-reduced-motion: reduce)");
const JOINTS = { shoulder_pan: ["base", 110], shoulder_lift: ["shoulder", 100], elbow_flex: ["elbow", 97], wrist_flex: ["tilt", 95], wrist_roll: ["turn", 160], gripper: ["jaws", 110] };  // and how far each goes to either side, deg
const NAMES = { " ": "space", "\b": "⌫", "\n": "↵", "\t": "⇥", shift: "⇧" }, name = key => NAMES[key] ?? key.toUpperCase();
const put = (el, text) => { if (el.textContent !== text) el.textContent = text; };
const make = (tag, props = {}, ...inside) => { const el = Object.assign(document.createElement(tag), props); el.append(...inside); return el; };
const svg = (tag, props, ...inside) => { const el = document.createElementNS("http://www.w3.org/2000/svg", tag); for (const [k, v] of Object.entries(props)) el.setAttribute(k, v); el.append(...inside); return el; };
let turned = 0;
const twin = new Twin($("#twin"), name, deg => {  // the rings turn as much as the arm moves
  if (CALM.matches) return;
  turned += deg;
  $("#ticks").style.transform = `rotate(${turned / 3}deg)`, $("#coil").style.transform = `rotate(${-turned / 2}deg)`;
});
let last = null, line = null;

// --- the pictures ---

const canvases = [$("#high canvas"), $("#low canvas"), $("#sees canvas")], busy = [];
let own = 2, wristAt = -1e4;  // where the robot's own picture goes: in place of a webcam that it uses itself. The wrist's goes to the right
async function picture(data) {
  const i = new Uint8Array(data, 0, 1)[0], canvas = canvases[i === 3 ? 1 : i === 2 ? own : i], wrist = performance.now() - wristAt < 2000;
  if (i === 3) wristAt = performance.now(), put($("#low i"), "");
  if (busy[i] || document.hidden || i === 1 && wrist) return;
  busy[i] = true;
  try {
    const im = await createImageBitmap(new Blob([new Uint8Array(data, 1)], { type: "image/jpeg" }));
    canvas.getContext("2d", { willReadFrequently: true }).drawImage(im, 0, 0, canvas.width, canvas.height);  // drawn by the CPU: 300 MB less than by the GPU
    im.close();
    if (i === 2) aims(canvas.getContext("2d"));
  } catch { /* half a picture: the next one is on its way */ }
  busy[i] = false;
}

function aims(g) {  // what it sees and the points the next move is about, in the robot's own picture
  const k = g.canvas.width / 1280, moving = last?.state?.points?.length;
  g.font = `${30 * k}px Bahnschrift`, g.lineJoin = "round";
  for (const [label, edge] of last?.state?.shapes ?? []) {
    const [x, y] = [0, 1].map(i => k * Math.min(...edge.map(p => p[i]))), text = [label, x, Math.max(y - 9 * k, 26 * k)];
    g.beginPath();
    for (const p of edge) g.lineTo(k * p[0], k * p[1]);
    g.closePath();
    g.strokeStyle = moving ? "#ffb547" : "#54dcff", g.fillStyle = moving ? "#ffb54738" : "#54dcff30", g.lineWidth = 3 * k;
    g.fill(), g.stroke();
    g.fillStyle = g.strokeStyle, g.strokeStyle = "#03090f", g.lineWidth = 7 * k;
    g.strokeText(...text), g.fillText(...text);
  }
  const points = (last?.state?.points ?? []).map(([x, y, ...where]) => [k * x, k * y, ...where]);
  const close = points.length === 2 && Math.hypot(points[0][0] - points[1][0], points[0][1] - points[1][1]) < 200 * k;  // two sides of one thing
  g.strokeStyle = g.fillStyle = "#ffb547", g.lineWidth = 4 * k, g.font = `${44 * k}px Bahnschrift`;
  g.beginPath();
  points.forEach(([x, y]) => g.lineTo(x, y));
  g.stroke();
  for (const [x, y] of points) g.beginPath(), g.arc(x, y, 10 * k, 0, 7), g.stroke();
  g.strokeStyle = "#03090f", g.lineWidth = 10 * k, g.lineJoin = "round";
  if (last?.state?.shapes?.length) return;  // those have their names
  for (const [x, y, ahead, left] of close ? [points[0].map((v, i) => (v + points[1][i]) / 2)] : points) {
    if (ahead === undefined) continue;
    const text = [`${ahead.toFixed(0)} mm, ${Math.abs(left).toFixed(0)} ${left > 0 ? "left" : "right"}`, Math.min(x + 36 * k, 960 * k), Math.max(y - 28 * k, 40 * k)];
    g.strokeText(...text), g.fillText(...text);
  }
}

let outline = null, drawn = "";
function webcams(all) {
  const now = all.findIndex(w => w.lent), was = own;
  own = now < 0 ? 2 : now;
  if (own !== was && own < 2) canvases[own].getContext("2d").clearRect(0, 0, 1280, 720);
  ["#high", "#low"].forEach((id, i) => put($(`${id} i`), i === own || i && performance.now() - wristAt < 2000 ? "" : all[i].wrong));
  outline = own ? all[0].keys : null;
}

function overlay({ state: s, key, down, right }) {  // overlay.py found the keyboard in the picture: this draws the keys there
  const g = $("#high .over").getContext("2d"), H = outline, sum = JSON.stringify([H, !!s?.typing, key, down, right]);
  if (sum === drawn) return;
  drawn = sum;
  g.clearRect(0, 0, 1280, 720);
  if (!H || !s?.typing) return;
  const at = (x, y) => { const w = H[2][0] * x + H[2][1] * y + H[2][2]; return [0, 1].map(i => (H[i][0] * x + H[i][1] * y + H[i][2]) / w); };
  for (const [k, [x, y, wide]] of Object.entries(s.typing.keys)) {
    const a = x - wide / 2 + .07, b = x + wide / 2 - .07;
    g.beginPath();
    for (const p of [[a, y - .43], [b, y - .43], [b, y + .43], [a, y + .43]]) g.lineTo(...at(...p));
    g.closePath();
    const [fill, line] = down.includes(k) ? right ? ["#54dcffb0", "#54dcff"] : ["#ff4b45b0", "#ff4b45"] : k === key ? ["#ffb54770", "#ffb547"] : [null, "#54dcff90"];
    g.strokeStyle = line, g.lineWidth = fill ? 4 : 1.5;
    if (fill) g.fillStyle = fill, g.fill();
    g.stroke();
  }
}

// --- the state ---

function header({ status: [which, word, todo], state: s }) {
  if (which === "stopped") pressed = 0;
  const waited = performance.now() - pressed, deaf = pressed && waited > 1200 && waited < 8000;  // nobody has said that it stopped
  document.body.className = which + (s && !s.real ? " sim" : "") + (deaf ? " deaf" : "");
  put($("#ring strong"), word.toUpperCase());
  document.title = `${word} · the arm, live`;
  put($("#todo p"), todo);
  const offer = JSON.stringify(which === "you" && s.button || null);
  if (offer !== offered) {
    offered = offer, since = performance.now();
    $("#go").hidden = offer === "null", $("#go").disabled = false;
    put($("#go"), JSON.parse(offer)?.[1] ?? "");
  }
  $("#desk").hidden = !s?.url;
  if (s?.url) $("#desk").href = s.url, put($("#desk"), `the simulated desk, with your mouse as a hand: ${s.url.replace("http://", "")}`);
}

// Only for the mouse, and never in focus: the arm itself presses Enter and the space bar
let pressed = 0, offered = "null", since = 0;
$("#stop").onpointerdown = () => { line.send(JSON.stringify("stop")); pressed = performance.now(); };
$("#go").onclick = () => {
  if (performance.now() - since < 400) return;  // that was meant for the one before
  line.send(JSON.stringify({ go: JSON.parse(offered) }));
  $("#go").disabled = true;
  setTimeout(() => { $("#go").disabled = false; }, 1000);
};
for (const id of ["#stop", "#go"]) $(id).onmousedown = e => e.preventDefault();

const dials = Object.entries(JOINTS).map(([joint, [label, far]]) => {  // each points where its joint does. The amber tick is the goal
  const ring = (r, from, deg, props) => svg("circle", { r, pathLength: 360, "stroke-dasharray": `${deg} 360`, transform: `rotate(${from - 90})`, ...props });
  const is = ring(41, 0, 0, { "stroke-width": 6 }), goal = svg("path", { d: "M0-50V-35", class: "goal", "stroke-width": 2.5, visibility: "hidden" });
  const ticks = [...Array(Math.floor(far / 10) * 2 + 1).keys()].map(i => svg("path", { d: "M0-49V-46", transform: `rotate(${10 * (i - Math.floor(far / 10))})` }));
  const box = make("div", {}, svg("svg", { viewBox: "-50 -50 100 100" }, svg("g", { class: "rail" }, ring(41, -far, 2 * far, { "stroke-width": 6, opacity: .4 }), ring(35, -far, 2 * far, {}), ...ticks), is, goal), make("p", {}, make("b", { textContent: "–" }), make("span", { textContent: label })));
  $("#joints").append(box);
  return { joint, box, is, goal };
});
function joints(heard) {
  for (const { joint, box, is, goal } of dials) {
    const jaws = joint === "gripper", [at, to] = [heard.Present_Position, heard.Goal_Position].map(all => all?.[joint] === undefined ? null : Math.round(10 * all[joint]) / 10), hot = heard.Present_Temperature?.[joint] ?? 0;
    const sum = `${at} ${to} ${hot}`, deg = v => jaws ? 2.2 * v - 110 : v, from = jaws ? -110 : Math.min(at, 0);
    if (at === null || box.sum === sum) continue;
    box.sum = sum;
    is.setAttribute("stroke-dasharray", `${jaws ? 2.2 * at : Math.abs(at)} 360`), is.setAttribute("transform", `rotate(${from - 90})`);
    if (to !== null) goal.setAttribute("transform", `rotate(${deg(to)})`), goal.setAttribute("visibility", "visible");
    box.classList.toggle("hot", hot >= 50);
    put($("b", box), hot >= 50 ? `${hot}°C` : jaws ? `${at.toFixed(0)}%` : `${at.toFixed(0)}°`);
  }
}

// --- typing ---

function text(m) {
  const t = m.state?.typing, asked = t?.text ?? "", there = t?.there ?? "", signs = c => c.replaceAll("\n", "↵\n").replaceAll("\t", "⇥");
  let good = 0;
  while (good < there.length && there[good] === asked[good]) good++;
  const rest = asked.slice(good), wrong = there.slice(good), on = m.key;
  const line = $("#line"), sum = JSON.stringify([asked, there, !!on]);
  put($("#count"), on ? `${good} / ${asked.length}` : "");
  $("#done").setAttribute("stroke-dasharray", `${on ? 100 * good / asked.length : 0} 100`);
  if (line.dataset.sum === sum) return;
  line.dataset.sum = sum;
  line.replaceChildren(make("b", { textContent: signs(asked.slice(0, good)) }), make("s", { textContent: signs(wrong) }),
    make(on ? "u" : "span", { textContent: signs(rest.slice(0, 1)) }), signs(rest.slice(1)));
  line.scrollTop = line.children[2].offsetTop - line.offsetTop - line.clientHeight / 2;
}

// a text of one's own for the arm. The box is only there while the arm does nothing, so what the arm presses can't get into it or send it
const box = $("#box"), draft = $("#box textarea"), PLAINER = [[/[\u2018\u2019\u201a\u2032]/g, "'"], [/[\u201c\u201d\u201e\u2033]/g, '"'], [/[\u2010-\u2015\u2212]/g, "-"], [/\u2026/g, "..."], [/\u00a0/g, " "], [/\r\n?/g, "\n"]];
const plainer = text => PLAINER.reduce((text, [odd, plain]) => text.replace(odd, plain), text);
let sendable = false, sentAt = -1e4;
function compose() {
  const { signs, sticky } = last.state.typing, text = draft.value, can = new Set([...Object.keys(signs), ...Object.values(signs), " ", "\n"]);
  const odd = [...new Set(text)].filter(c => !can.has(c)), shifts = [...text].filter(c => c in signs).length, seconds = Math.round(1.3 * (text.length + shifts));
  sendable = !!text.trim() && !odd.length && text.length <= 1000;
  $("#box button").disabled = !sendable;
  $("#box p").className = odd.length || text.length > 1000 ? "no" : "";
  put($("#box p"), odd.length ? `it can't type ${odd.map(c => c === "\t" ? "Tab" : c).join("  ")}` : text.length > 1000 ? `${text.length} characters: 1000 is the most`
    : text && `about ${seconds < 60 ? "" : `${Math.floor(seconds / 60)} min `}${seconds % 60} s` + (shifts && !sticky ? ". Needs Sticky Keys: press Shift five times" : ""));
}
function boxed(m) {
  const t = m.state?.typing, on = !!t && ["ready", "stopped", "bumped"].includes(m.status[0]) && !m.sending && performance.now() - sentAt > 1000;
  if (on === box.hidden) {
    if (on && t.there === draft.value) draft.value = "";  // that one is done
    box.hidden = !on, $("#line").hidden = on;
  }
  if (on) compose();
  return on;
}
function send() {
  compose();
  if (box.hidden || !sendable) return;
  line.send(JSON.stringify({ write: draft.value, moved: $("#box input").checked }));
  sentAt = performance.now(), $("#box input").checked = false, draft.blur(), box.hidden = true, $("#line").hidden = false;  // the arrow key that starts the arm must not be meant for the box
}
draft.oninput = () => {
  const at = draft.selectionStart, text = draft.value;
  if (plainer(text) !== text) draft.value = plainer(text), draft.selectionStart = draft.selectionEnd = plainer(text.slice(0, at)).length;
  compose();
};
draft.onkeydown = e => { if (e.key === "Enter" && !e.shiftKey && !e.isComposing) e.preventDefault(), e.repeat || send(); };
$("#box button").onclick = send;

let caps = null, keys = null, hit = "[]";
const spots = svg("g", {}), tip = svg("circle", { id: "tip", r: .2 });
function pulse(key, right) {
  const [x, y, wide] = last.state.typing.keys[key], el = make("b", { className: right ? "" : "miss" }), pc = (v, all) => `${100 * v / all}%`;
  Object.assign(el.style, { left: pc(x - wide / 2 + .7, 15.4), top: pc(y + .15, 5.2), width: pc(wide, 15.4), height: pc(.9, 5.2) });
  $("#map div").append(el);
  el.animate(right ? [{ opacity: 1 }, { opacity: 0, transform: "scale(2.2)" }] : [1, .2, 1, .2, 1, 0].map(opacity => ({ opacity, transform: "scale(1.25)" })), right ? 500 : 900).onfinish = () => el.remove();
}

function map(m) {
  const s = m.state, t = s?.typing;
  $("#text").hidden = !boxed(m) && (!t || !t.text && !s.blind);
  $("#map").hidden = !t || !t.text && !s.blind;
  $("#sees").hidden = !s || s.blind || own !== 2 || !s.real && !s.points?.length && !$("#map").hidden;
  if (!t) return;
  if (!caps) {
    caps = {};
    for (const [key, [x, y, wide]] of Object.entries(t.keys)) {
      caps[key] = svg("rect", { x: x - wide / 2 + .05, y: y - .45, width: wide - .1, height: .9, rx: .12 });
      caps[key].classList.toggle("side", ["\b", "\t", "\n", "shift"].includes(key));
    }
    $("#map svg").append(...Object.values(caps), spots, ...Object.entries(t.keys).map(([key, [x, y]]) => svg("text", { x, y }, name(key))), tip);
  }
  const got = new Set(m.state.said.flatMap(s => s.match(/^write: got (the space bar|.)/)?.[1].replace("the space bar", " ").toLowerCase() ?? [])), learning = !t.map;
  if (hit !== JSON.stringify(m.down)) {
    hit = JSON.stringify(m.down);
    if (!CALM.matches) m.down.forEach(key => pulse(key, m.right));
  }
  for (const [key, cap] of Object.entries(caps)) {
    cap.classList.toggle("to", key === m.key || learning && got.has(key));
    cap.classList.toggle("hit", m.down.includes(key) && m.right);
    cap.classList.toggle("miss", m.down.includes(key) && !m.right);
    cap.classList.toggle("show", learning && "1-z/ ".includes(key));
  }
  if (keys !== JSON.stringify(m.spots)) {
    keys = JSON.stringify(m.spots);
    spots.replaceChildren(...m.spots.map(([cx, cy, right], i, all) => svg("circle", { cx, cy, r: .1, class: right ? "" : "no", opacity: .35 + .65 * i / all.length })));
  }
  const over = !learning && twin.over;
  tip.style.display = over ? "" : "none";
  if (over) tip.setAttribute("cx", over[0]), tip.setAttribute("cy", over[1]), tip.setAttribute("r", .16 + Math.max(0, Math.min(1, over[2] / 80)));
}

// --- an order for quick.py's three layers ---

const order = $("#ask input"), layers = Object.fromEntries([...document.querySelectorAll("#ask li")].map(li => [$("b", li).textContent, li]));
let doing_it = false;
order.onfocus = () => line.send(JSON.stringify({ order: "" }));  // gets them ready
order.onkeydown = e => {
  if (e.key !== "Enter" || e.isComposing || e.repeat) return;
  if (doing_it) line.send(JSON.stringify("stop"));  // whatever they say, they want something else
  if (doing_it || !order.value.trim()) return;
  line.send(JSON.stringify({ order: order.value }));
  order.value = "", order.placeholder = "";
  if (last.state.typing) order.blur();  // what the arm types must not get in here
};
function ask({ state: s, quick: q }) {
  $("#ask").hidden = !s?.names;
  if (!s?.names) return;
  doing_it = !!q?.busy;
  const say = !q ? "tell it what to do" : q.ask ? `“${q.ask}”` : q.ready ? "tell it what to do" : "waking up ...";
  if (order.placeholder !== say) order.placeholder = say;
  for (const [layer, li] of Object.entries(layers)) {
    const [text, seconds] = q?.layers[layer] ?? ["", null];
    li.className = q?.at === +layer ? "now" : text ? "done" : "";
    put($("p", li), text), put($("i", li), seconds === null ? "" : `${seconds.toFixed(1)} s`);
  }
}

// --- the program, and what happened ---

const WORDS = /("""[^]*?"""|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*')|(#.*)|\b(write|pick|place|push|grab|drop|watch|again|wait|look|mm|pixel|policy|print|move|take|put|find|lies|keep)(?=\()/g;
let shown = "";
function program({ program: code, line }) {
  code = code.trimEnd();
  $("#program").hidden = !code;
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
}

// what was really sent to the servos: tell.py overhears it. A line for each tenth of a second or so in which that changed
const FIVE = Object.entries(JOINTS).slice(0, 5), moves = $("#moves div"), WORD = { " ": "space", "\b": "Backspace", "\n": "Enter", "\t": "Tab", shift: "Shift" };
let sent = [], lineAt = 0, was = null, doing = "";
function commands({ status: [which], state: s, key }) {
  const goals = FIVE.map(([joint]) => s.heard.Goal_Position?.[joint] ?? NaN), now = performance.now(), last = s.said.at(-1) ?? "";
  if (now - lineAt < 120 || !goals.some((v, i) => !(Math.abs(v - sent[i]) < .1)) || goals.some(isNaN)) return;
  const at = which === "typing" && twin.tipAt(goals), [aside, up] = at && was ? [Math.hypot(at[0] - was[0], at[1] - was[1]), at[2] - was[2]] : [1, 0];
  was = at;
  const under = at && Object.entries(s.typing.keys).find(([, [x, y, wide]]) => Math.abs(at[0] - x) < wide / 2 && Math.abs(at[1] - y) < .5)?.[0], call = k => WORD[k] ?? k.toUpperCase();
  const what = at && key ? aside > .2 ? `to ${call(key)}` : up > 1 ? "up" : up < -1 && under ? `down on ${call(under)}` : doing
    : which === "you" ? "giving way to your hand" : /show it where/.test(last) ? "forward, to where you can take it" : !last || /characters are there|et go of it now/.test(last) ? "to its parking pose" : "on its way";
  if (what !== doing) moves.append(make("p", { className: "now", textContent: doing = what }));
  const d = new Date(), time = `${d.toTimeString().slice(0, 8)}.${Math.floor(d.getMilliseconds() / 100)}`;
  moves.append(make("p", {}, time, ...FIVE.flatMap(([, [label]], i) => [` ${label}`, make("b", { textContent: goals[i].toFixed(1).padStart(6) })])));
  while (moves.children.length > 60) moves.firstChild.remove();
  sent = goals, lineAt = now;
}

const story = new Map();
let run = null;
function events(news, now) {
  if (now !== run) {  // another program
    run = now, doing = "";
    story.clear(), $("#story ol").replaceChildren(), moves.replaceChildren();
  }
  for (const e of news) {
    if (!story.has(e.id)) {
      story.set(e.id, make("li", { className: e.kind, title: e.at }, make("b"), make("span")));
      $("#story ol").prepend(story.get(e.id));
    }
    const [head, rest] = story.get(e.id).children, cut = e.kind === "wrong" ? (e.text + " · ").indexOf(" · ") : 0;
    put(head, e.text.slice(0, cut)), put(rest, e.text.slice(cut));
  }
}

// --- the line to live.py ---

let heard = 0;
function lost() { header({ status: ["off", "offline", ""], state: last?.state }); }
setInterval(() => { if (performance.now() - heard > 1500) lost(); }, 500);  // live.py says something twice a second at least

function connect() {
  line = new WebSocket(`ws://${location.host}/feed`);
  line.binaryType = "arraybuffer";
  line.onopen = () => { run = null; };
  line.onmessage = ({ data }) => {
    if (typeof data !== "string") return picture(data);
    const m = JSON.parse(data);
    if (m.webcams) return webcams(m.webcams);
    if (m.events) return events(m.events, m.run);
    last = m, heard = performance.now();
    header(m);
    ask(m);
    text(m);
    map(m);
    overlay(m);
    if (!m.state) return;
    joints(m.state.heard);
    program(m.state);
    commands(m);
    const at = m.state.heard.Present_Position;
    twin.show(at && Object.keys(JOINTS).map(j => at[j] ?? 5), m.state, m.key, m.spots, m.down, m.right);
  };
  line.onclose = () => {
    lost();
    webcams([{ wrong: "live.py isn't running" }, { wrong: "live.py isn't running" }]);
    setTimeout(connect, 1000);
  };
}
connect();
