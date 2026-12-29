// Puts what live.py sends on the page, and sends back what somebody types and presses.
import { Twin } from "./twin.js?2";

const $ = (what, where = document) => where.querySelector(what), PHONE = matchMedia("(max-width: 900px), (max-height: 500px), (max-aspect-ratio: 1)");  // as in live.css
const JOINTS = { shoulder_pan: "base", shoulder_lift: "shoulder", elbow_flex: "elbow", wrist_flex: "tilt", wrist_roll: "turn", gripper: "jaws" };
const NAMES = { " ": "space", "\b": "⌫", "\n": "↵", "\t": "⇥", shift: "⇧" }, name = key => NAMES[key] ?? key.toUpperCase();
const put = (el, text) => { if (el.textContent !== text) el.textContent = text; };
const make = (tag, props = {}, ...inside) => { const el = Object.assign(document.createElement(tag), props); el.append(...inside); return el; };
const svg = (tag, props, ...inside) => { const el = document.createElementNS("http://www.w3.org/2000/svg", tag); for (const [k, v] of Object.entries(props)) el.setAttribute(k, v); el.append(...inside); return el; };
const NOW = "#f0b04f", NO = "#ff8273";  // as in live.css
// What the brain says and writes, without what only a programmer would understand
const plain = text => text.replace(/(?:\b(?:at|near|about) )*\(-?\d+, -?\d+\)/g, "here").replace(/(?:\bthe )?\b(outline|cup) \d+\b/gi, (_, what) => `the ${what.toLowerCase()}`).replace(/ ?\bdeg\b/g, "°").replace(/(?<=[a-z])_(?=[a-z])/g, " ").replace(/\b(?:the )?list\b/gi, "its desk map").replace(/\bcopies\b/g, "imagined desks").replace(/\b([a-z]+(?: [a-z]+)?)\((?:[^()]|\([^()]*\))*\)/g, "$1").replace(/^./, c => c.toUpperCase());
const merged = (all, same) => all.reduce((out, one) => (out.length && same(out.at(-1)[0]) === same(one) ? out.at(-1)[1]++ : out.push([one, 1]), out), []);  // the same several times in a row is one
const secs = s => s < 59.5 ? `${s.toFixed(s < 9.95 ? 1 : 0)} s` : `${Math.floor((s + .5) / 60)}:${`${Math.floor((s + .5) % 60)}`.padStart(2, 0)} min`;
let last = null, line = null;
const tell = what => line.send(JSON.stringify(what));

// --- the pictures ---

const twin = new Twin($("#twin div"), name), places = [$("#high"), $("#low"), $("#side")], busy = [];
const own = [-Infinity, -Infinity, -Infinity];  // when the robot's own pictures came last, from the desk, its wrist and the side: these go before the webcams'
let webcams = [{}, {}], seenDesk = false;
const robots = place => performance.now() - own[place] < (webcams[place]?.wrong === "isn't used" ? 1e9 : 2000);
async function picture(data) {
  const i = new Uint8Array(data, 0, 1)[0], place = i > 1 ? i - 2 : i === 0 && webcams[1].lent ? 1 : i;
  if (i > 1) own[place] = performance.now();
  if (busy[i] || document.hidden || i < 2 && robots(place)) return;
  busy[i] = true;
  try {
    const im = await createImageBitmap(new Blob([new Uint8Array(data, 1)], { type: "image/jpeg" })), g = $("canvas", places[place]).getContext("2d", { willReadFrequently: true });
    g.drawImage(im, 0, 0, 1280, 720);  // drawn by the CPU: 300 MB less than by the GPU
    seenDesk ||= !place;
    im.close();
    if (i === 2) (brain ? marks : aims)(g);
  } catch { /* half a picture: the next one is on its way */ }
  busy[i] = false;
}

function aims(g) {  // the points that the next move is about, and the thing that lies there or will
  const { shapes = [], points = [] } = last?.state ?? {}, k = 1280 / (g.canvas.clientWidth || 1280);
  if (!points.length) return;
  const stroke = wide => { g.strokeStyle = "#0009", g.lineWidth = (wide + 2.5) * k, g.stroke(), g.strokeStyle = NOW, g.lineWidth = wide * k, g.stroke(); };  // dark around it, or it would get lost on wood
  g.font = `600 ${13 * k}px "Segoe UI", system-ui, sans-serif`, g.lineJoin = "round";
  for (const [label, edge] of shapes) {
    const [x, y] = [0, 1].map(i => Math.min(...edge.map(p => p[i]))), text = [label, x, Math.max(y - 7 * k, 14 * k)];
    g.beginPath();
    for (const p of edge) g.lineTo(...p);
    g.closePath();
    stroke(1.5);
    g.fillStyle = `${NOW}30`, g.fill();
    g.strokeStyle = "#000b", g.lineWidth = 4 * k, g.strokeText(...text), g.fillStyle = NOW, g.fillText(...text);
  }
  g.beginPath();
  for (const [x, y] of points) g.lineTo(x, y);
  for (const [x, y] of points) g.moveTo(x + 6 * k, y), g.arc(x, y, 6 * k, 0, 7);
  stroke(2);
}

function marks(g) {  // what brain.py's list has on the desk, by its numbers. What the move is about is filled, and what the next one is about dashed
  const k = 1280 / (g.canvas.clientWidth || 1280), move = brain.moves.at(-1);
  const about = program => program?.match(/^(?:hold|into|stand|nudge|pull|topple|pour|name|closely)\((\d+|\[[\d, ]+)/)?.[1].match(/\d+/g) ?? [];
  const now = about(!move?.ended && move?.program), next = about(brain.next[0]?.[1]);
  g.font = `600 ${14 * k}px "Segoe UI", system-ui, sans-serif`, g.lineJoin = "round";
  for (const [n, , edge] of last?.state?.desk ?? []) {
    const [is, comes] = [now, next].map(all => all.includes(`${n}`)), [color, wide] = is ? [NOW, 3] : comes ? [NOW, 2] : ["#f0ece5", 1.3];
    g.beginPath();
    for (const p of edge) g.lineTo(...p);
    g.closePath();
    if (is) g.fillStyle = `${NOW}40`, g.fill();
    g.strokeStyle = "#0008", g.lineWidth = (wide + 2) * k, g.stroke();
    g.setLineDash(comes && !is ? [7 * k, 5 * k] : []), g.strokeStyle = color, g.lineWidth = wide * k, g.stroke(), g.setLineDash([]);
    const [x, y] = edge.reduce((a, b) => b[0] - b[1] > a[0] - a[1] ? b : a), text = [comes && !is ? `${n} next` : n, x + 6 * k, y + 4 * k];  // at its upper right
    g.strokeStyle = "#000b", g.lineWidth = 4 * k, g.strokeText(...text), g.fillStyle = color, g.fillText(...text);
  }
}

let drawn = "";
function outlines({ state: s, key, down, right }) {  // overlay.py found the keyboard in the webcam's picture: this draws the keys there
  const g = $("#high .over").getContext("2d"), H = robots(0) ? null : webcams[0].keys, sum = JSON.stringify([H, !!s?.typing, key, down, right]);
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
    const [fill, line] = down.includes(k) ? right ? ["#ffffffb0", "#fff"] : [`${NO}b0`, NO] : k === key ? [`${NOW}70`, NOW] : [null, "#ffffff80"];
    g.strokeStyle = line, g.lineWidth = fill ? 4 : 1.5;
    if (fill) g.fillStyle = fill, g.fill();
    g.stroke();
  }
}

if (PHONE.matches) $("#twin").open = false;
$("#twin button").onclick = e => put(e.target, $("#twin").classList.toggle("large") ? "smaller" : "larger");

// --- the state, and what it needs from somebody ---

let pressed = 0, needed = "";
function header({ status: [which, word, todo, order], state: s }) {
  if (which === "stopped") pressed = 0;
  const waited = performance.now() - pressed, deaf = pressed && waited > 1200 && waited < 8000;  // nobody has said that it stopped
  document.body.className = which + (s && !s.real ? " sim" : "") + (deaf ? " deaf" : "") + (brain ? " brain" : "");
  document.title = `${word} · the arm, live`;
  put($("#state strong"), which !== "late" ? word : s?.real ? "no link: F1 stops it" : "no link just now");
  $("#state a").hidden = !s?.url;
  if (s?.url) $("#state a").href = s.url;
  if (which === "late") return;  // what stood there still holds
  const offer = which === "you" && s.button, sum = JSON.stringify([offer, todo, order]), go = $("#go");
  if (sum === needed) return;
  needed = sum;
  $("#need").hidden = !offer && !todo;
  put($("#need p"), todo.replace(/\n+/g, "\n"));
  go.hidden = !offer && !order, go.className = offer ? "moves" : "";
  go.what = offer ? { go: offer } : { order };
  put(go, offer ? offer[1] : order.replace(/^./, c => c.toUpperCase()));
  if (!go.hidden) go.disabled = true, setTimeout(() => { go.disabled = false; }, 400);  // whoever presses it by then meant the one before
}

// Only for the mouse, and never in focus: the arm itself presses Enter and the space bar
$("#stop").onpointerdown = () => { tell("stop"); pressed = performance.now(); };
$("#go").onclick = ({ target }) => {
  tell(target.what);
  target.disabled = true;
  setTimeout(() => { target.disabled = false; }, 1000);
};
document.onmousedown = e => { if (e.target.closest("button, summary")) e.preventDefault(); };

// --- the box: an order for brain.py or quick.py's three layers, or a text to type ---

const box = $("#box textarea"), PLAINER = [[/[\u2018\u2019\u201a\u2032]/g, "'"], [/[\u201c\u201d\u201e\u2033]/g, '"'], [/[\u2010-\u2015\u2212]/g, "-"], [/\u2026/g, "..."], [/\u00a0/g, " "], [/\r\n?/g, "\n"]];
const types = () => !!last?.state?.typing && (!last.state.names || $("#type").checked);
let sendable = true;
function turn() {  // what is at work, or was last
  const all = [...shown.values()].filter(e => e.how);
  return (all.findLast(e => !e.t.ended) ?? all.at(-1))?.t;
}
function boxed({ state: s, status: [which], busy, awake, asks }) {
  const off = which === "off" || !s, mute = !off && !s.names && !s.typing, hot = Object.entries(s?.heard.Present_Temperature ?? {}).filter(([, C]) => C >= 50);
  const at_it = !off && s.busy && s.steps.some(([, what]) => what === "type");  // then the box is away: what the arm types must not get in there
  if ($("#line").hidden === at_it) {
    if (!at_it && s?.typing?.there === box.value) box.value = "";  // that one is done
    $("#line").hidden = !at_it, $("#box").hidden = at_it;
  }
  box.disabled = mute;  // otherwise one can always write in it. Only sending may have to wait
  $("#keys").hidden = off || !s.typing || at_it;
  $("#type").parentNode.hidden = $("#layers").hidden = !off && !s.names, $("#moved").parentNode.hidden = !types();
  const say = off ? "the arm's server isn't running" : mute ? "start the server with --names to tell it here what to do" : types() ? "what the arm should type"
    : brain && !brain.over ? brain.works ? "say what should be different, or what comes next" : "hold F8 and say what it should do, or write it here"
    : awake === false ? "it is waking up: some seconds. You can write already" : asks ? "your answer"
    : busy ? turn()?.parts.at(-1)?.layer === 1 ? "say what should be different, or what comes next" : "what next? That waits until this is done"
    : `tell it what to do${PHONE.matches ? "" : ", like: put the eraser on the note"}`;
  if (box.placeholder !== say) box.placeholder = say;
  sendable = !off && !(types() && (s.busy || busy)), $("#state span").className = "";  // a text to type can't wait its turn
  put($("#state span"), off && box.value ? "it can't be sent now, and stays in the box" : !off && types() ? compose(s.typing)
    : hot.map(([joint, C]) => `${JOINTS[joint]} ${C} °C`).join(", "));
}
function compose({ signs, sticky }) {
  const text = box.value, can = new Set([...Object.keys(signs), ...Object.values(signs), " ", "\n"]);
  const odd = [...new Set(text)].filter(c => !can.has(c)), shifts = [...text].filter(c => c in signs).length;
  sendable &&= !!text.trim() && !odd.length;
  $("#state span").className = odd.length ? "no" : "";
  return odd.length ? `it can't type ${odd.map(c => c === "\t" ? "Tab" : c).join(", ")}` : text && `about ${secs(Math.round(1.3 * (text.length + shifts)))}` + (shifts && !sticky ? ". Needs Sticky Keys: press Shift five times" : "");
}
function send() {
  if (last) boxed(last);
  if (box.disabled || !sendable || !box.value.trim()) return;
  if (types()) tell({ write: box.value, moved: $("#moved").checked }), $("#moved").checked = false;
  else tell({ order: box.value }), box.value = "";
  BOTH.forEach(settle);  // what comes of it is worth seeing, wherever somebody has scrolled to
  if (last.state.typing || PHONE.matches) box.blur();  // the arrow key that starts the arm must not be meant for the box, and a phone's keyboard hides the rest
}
box.onfocus = () => { if (last?.state?.names) tell({ order: "" }); };  // gets the layers ready
box.oninput = () => {
  const plain = text => PLAINER.reduce((text, [odd, plain]) => text.replace(odd, plain), text), at = box.selectionStart, text = box.value;
  if (types() && plain(text) !== text) box.value = plain(text), box.selectionStart = box.selectionEnd = plain(text.slice(0, at)).length;
};
box.onkeydown = e => { if (e.key === "Enter" && !e.shiftKey && !e.isComposing) e.preventDefault(), e.repeat || send(); };
$("#send").onclick = send;

// --- the conversation, and how it goes about each order: who gives what to whom, and what the code does with it ---

const shown = new Map();  // id → { t: what live.py said last, li: the conversation's line, what that is made of, how: its log }
const BOTH = [$("#talk"), $("#how")];  // these follow what is new: see settle()
const attach = ({ at, how }) => PHONE.matches ? at.after(how) : $("#how").append(how);
PHONE.onchange = () => shown.forEach(e => e.how && attach(e));
const doing = what => what.replace(/^(\w+?)e?\b/, (_, verb) => `${verb}${/^(put|grab)$/.test(verb) ? verb.at(-1) : ""}ing`).replace(/ look$/, " looking");  // "take the pen" would sound like an order to whoever reads it
function lasting(from, to, el = make("time")) {  // tick() goes on with those that aren't over
  if (from && !to) el.dataset.from = from;
  else delete el.dataset.from, put(el, from && to - from > .05 ? secs(to - from) : "");
  return el;
}
const WHO = ["The code", "Haiku", "Opus"];
const more = (gist, ...all) => make("details", {}, make("summary", {}, gist), ...all);  // the rest at a click
const full = (gist, text, pictures = []) =>
  more(gist, make("p", { textContent: text }), ...pictures.map(n => make("img", { src: `seen/${n}.jpg`, loading: "lazy" })));
function back(when, last, text, pictures) {  // what came back from a program: a picture or more, and the end of what it said
  const n = text.split("\n").length, lines = n > 1 && last.startsWith("“") ? `${n} lines, the last ${last}` : last;
  return full(when + [["", "a picture"][pictures.length] ?? `${pictures.length} pictures`, lines].filter(Boolean).join(" and "), text, pictures);
}
const thinking = (t, p) => t.parts.some(q => q.layer === p.layer && q.came) ? "thinks about what came back"
  : p.layer === 1 ? "turns that into moves" : "works out how to do that";
const step = (what, note) => [what, make("small", { textContent: note })];
const facts = all => all.map(([fact, so]) => make("span", { className: so ? "so" : "" }, `${so ? "✓" : so === null ? "◐" : "○"} ${fact}`, so === null ? make("small", { textContent: "done, not checked yet" }) : ""));
function program(says, text, bad) {  // in words, and then the line that it is at, or ended at: see tick()
  const long = text.includes("\n"), rest = !long ? says.includes(text) ? "" : text : bad ? `ended at: ${text.split("\n")[bad - 1].trim()}` : "";
  return [long ? more(says, code(text, bad)) : says, make("div", { className: long && bad ? "line no" : "line", textContent: rest, code: text, rest })];
}
function rows(t) {  // the lines of the log: [class, who to whom, from, to, the function that draws it, what that gets]
  const all = [];
  t.parts.forEach((p, i) => {
    const who = WHO[p.layer] ?? "you", last = p.text.replace(/\n+/g, "\n");
    if (p.got) all.push(["", `you to ${who}`, 0, 0, full, ...p.got]);
    if (p.code) {
      const nth = t.parts.slice(0, i + 1).filter(q => q.code && q.says === p.says).length, again = nth > 1 ? `the ${nth}${["nd", "rd"][nth - 2] ?? "th"} time: ` : "";
      const bad = p.steps.map(([, , note]) => +/^Line (\d+): /m.exec(note)?.[1]).find(n => n);
      all.push(["program", t.kind === "order" ? `${who} to the code` : "from elsewhere", p.layer && p.began, p.ended, program, again + p.says, p.code.trimEnd(), bad]);
    } else if (!p.ended) all.push(["", who, p.began, 0, String, thinking(t, p)]);
    else if (p.gives) all.push(["", `${who} to Opus`, p.began, p.ended, String, last], ["", "", 0, 0, full, `Opus gets ${p.gives[0]}`, ...p.gives.slice(1)]);
    else if (p.thinks) all.push(["short thought", who, p.began, p.ended, full, `thought: ${last}`, last]);
    else all.push([p.text === t.answer ? "" : "words", `${who} to you`, p.began, p.ended, String, p.text === t.answer ? `the answer${PHONE.matches ? "" : ", on the left"}` : last]);
    const kept = [];
    for (let i = 0, n; i < p.steps.length; i += n) {
      const [from, what] = p.steps[i];
      for (n = 1; p.steps[i + n]?.[1] === what;) n++;  // the same again and again is one line
      const same = p.steps.slice(i, i + n), said = [...new Set(same.flatMap(([, , note]) => note.replace(/^Line \d+: |(?<!\.)\.$/gm, "").split("\n")))].filter(note => note);
      kept.push(...said.filter(note => note.startsWith("for next time")));
      const none = said.filter(note => note.startsWith("no ")), notes = said.filter(note => !kept.includes(note) && !(none.length > 3 && none.includes(note)));
      if (none.length > 3) notes.push(`${none.length} other names not found`);
      all.push([`step${same.some(([, , , wrong]) => wrong) ? " no" : ""}`, "", from, p.steps[i + n]?.[0] ?? p.over, step, what + (n > 1 ? `, ${n} times` : ""),
        notes.join(notes.some(note => note.length > 40) ? "\n" : ", ")]);
    }
    if (p.then && !p.over) all.push(["step then", "", 0, 0, String, `next: ${p.then}`]);
    if (p.facts.length) all.push(["step facts", "", 0, 0, facts, p.facts]);
    for (const { kind, text } of p.rows) all.push([`step ${kind}`, "", 0, 0, String, text]);
    for (const [, to, what] of kept.map(note => /^for next time, to (\w+): ([^]*)/.exec(note)))
      all.push(["words", `${who} to ${to === who ? "itself" : to}`, 0, 0, String, `for next time: ${what.replace("a new move", "a new move, kept for good")}`]);
    const when = p.layer === 1 && t.ended && !t.parts[i + 1] ? "with your next order: " : "";  // Haiku isn't asked again before that
    if (p.came) all.push([p.came[3] ? "short no" : "short", `the code to ${who}`, 0, 0, back, when, ...p.came.slice(0, 3)]);
  });
  return all;
}
function draw(ol, rows) {  // only the lines that are new: in the others somebody may have scrolled or marked something
  const sums = rows.map(row => JSON.stringify(row));
  for (const li of [...ol.children]) if (!sums.includes(li.sum)) li.remove();
  rows.forEach(([kind, who, from, to, inside, ...what], i) => {
    if (ol.children[i]?.sum === sums[i]) return;
    const li = make("li", { className: kind + (from && !to ? " now" : ""), sum: sums[i] });
    li.append(make("b", { textContent: who }), make("div", {}, ...[inside(...what)].flat()), lasting(from, to));
    ol.insertBefore(li, ol.children[i] ?? null);
    middle($(".bad", li));
  });
  while (ol.children.length > rows.length) ol.lastChild.remove();
}
function blank() {
  const [asked, at, said, took] = ["p", "time", "p", "time"].map(tag => make(tag));
  return { asked, at, said, took, li: make("li", {}, asked, at, said, took) };
}
function entry(t) {
  for (const p of t.parts) p.says ??= p.code.trimEnd().split("\n").at(-1);  // an old recording has no words for it
  const e = shown.get(t.id) ?? blank(), { li, asked, at, said, took } = e, p = t.parts.at(-1), text = t.text || p?.says, waits = t.kind === "order" && !t.began;
  shown.set(t.id, Object.assign(e, { t }));
  if (t.kind === "dropped") return li.remove();
  if (p && t.began && !e.how) {
    const aside = t.ended && turn()?.ended === null;  // somebody said that while the arm is at something else
    if (!aside) for (const { how } of shown.values()) if (how) how.open = false;  // the earlier ones fold up
    e.how = make("details", { className: "how", open: !aside, ontoggle: () => e.how.querySelectorAll(".bad").forEach(middle) });
    e.how.append(make("summary", {}, make("span"), make("time")), make("ol"));
    attach(e);
  }
  if (e.how) put($("summary span", e.how), text), lasting(t.began, t.ended, $("summary time", e.how)), draw($("ol", e.how), rows(t));
  if (PHONE.matches && t.ended && !li.matches(".done") && e.how) e.how.open = false;  // there the answer comes below it
  li.className = `${t.kind}${t.ended ? " done" : waits ? " waits" : ""}`;
  put(asked, text);
  if (!waits) put(at, t.at);
  else if (!at.firstChild) at.append(make("span"), make("button", { textContent: "×", title: "never mind", tabIndex: -1, onclick: () => tell({ drop: t.id }) }));  // tick() says what it waits for
  if (t.kind === "order" && !waits) {
    const [, answer, asks] = /^([^]*?)(\bPlease\b[^]*)?$/.exec(t.answer), words = t.parts.findLast(p => p.layer === 2 && p.text && !p.thinks)?.text;
    const now = !p ? "" : !p.ended ? `${WHO[p.layer]} ${thinking(t, p)}` : p.steps.length ? doing(p.steps.at(-1)[1] || "start") : "starting";
    const next = p?.then && !p.over ? `. Next: ${p.then}` : "", by = who => make("b", { textContent: WHO[who] ? `${WHO[who]}: ` : "" });
    if (t.ended) said.replaceChildren(by(t.by), answer.replace(/\n+/g, "\n"), make("span", { textContent: asks ?? "" }));
    else said.replaceChildren(...words ? [by(2), `${words}\n`] : [], make("i", { textContent: now }), make("small", { textContent: next }));
    lasting(t.began, t.ended, took);
  }
  if (!li.parentNode) $("#talk").append(li);
}

const layers = [...document.querySelectorAll("#layers li")], at = {};  // at: the line that a program is at
function tick({ now, state: s, awake }) {  // the clocks, what waits, who is at what, and the line that a program is at
  for (const el of document.querySelectorAll("time[data-from]")) put(el, secs(Math.max(0, now - el.dataset.from)));
  for (const { t, at } of shown.values()) if (t.kind === "order" && !t.began) {
    at.lastChild.hidden = !!t.parts.length;
    put(at.firstChild, !awake ? "it is waking up" : t.parts.length ? "Haiku reads it" : "waits until that is done");
  }
  const t = turn(), parts = t?.parts ?? [], spent = [0, 0, 0];
  for (const p of parts) if (p.layer) spent[p.layer] += (p.ended ?? now) - p.began;
  let waited = 0;
  for (const p of parts) p.steps.forEach(([from, what], i) => { if (what === "wait for you") waited += (p.steps[i + 1]?.[0] ?? p.over ?? now) - from; });
  if (t) spent[0] = Math.max(0, (t.ended ?? now) - t.began - spent[1] - spent[2] - waited);  // the code has all the rest
  layers.forEach((li, i) => {
    const p = parts.findLast(p => i ? p.layer === i : p.code), busy = p && !(i ? p.ended : p.over);
    li.className = busy ? "now" : "", put($("time", li), spent[i] > .05 ? `${secs(spent[i])} in all` : "");
    put($("p", li), !p ? t && i ? "not needed so far" : ""
      : !i ? busy ? doing(p.steps.at(-1)?.[1] || "start") : p.came?.[0] ? `said ${p.came[0]}` : ""
      : busy ? thinking(t, p).replace("how to do that", `“${t.text}”`) : p.code ? `asked the code: ${p.says}` : p.gives ? p.text.replace("hands it over", "handed it to Opus") : p.text);
  });
  const line = s?.line && [...document.querySelectorAll(".line")].findLast(el => el.code === s.program.trimEnd());
  if (line === at.line && s?.line === at.n) return;
  at.li?.classList.remove("at");
  if (at.line) put(at.line, at.line.rest);
  Object.assign(at, { line, n: s?.line, li: line && $(`.code li:nth-child(${s.line})`, line.parentNode) });
  if (line?.code.includes("\n")) put(line, `now at: ${line.code.split("\n")[s.line - 1].trim()}`);
  if (at.li) at.li.classList.add("at"), still(at.li.parentNode) && middle(at.li);
}

// --- while brain.py is at the arm: what it sees and has chosen, what the arm does, and who did what when ---

const NOBODY = { works: false, done: false, over: false, sees: "", ok: true, why: "", latest: 0, heard: [], thoughts: [], moves: [], eyes: [], reflex: [], next: [], instead: [] };
let brain = null, zero = 0, chosen = {};  // what live.py made of its notes last, when the strip begins, and what stands under "next"
const ROWS = document.querySelectorAll("#strip ol:not(#then)"), SECOND = 64 / 60, lines = (...all) => all.filter(Boolean).join("\n");
const all = ({ does, why, note }) => plain(lines(does, why, note));  // for the mouse
const times = (words, n) => n > 1 ? `${words}, ${n}x` : words;
const small = words => words.replace(/^./, c => c.toLowerCase());
function bar(from, to, props, ...inside) {  // on the strip, where the last minute has 64 % of the width. What isn't over yet goes on and on, and the now line cuts it off
  const li = make("li", props, ...inside);
  li.style.left = `${(from - zero) * SECOND}cqw`;
  if (to !== undefined) li.style.width = `calc(${((to ?? from + 3600) - from) * SECOND}cqw - 2px)`;
  return li;
}
function fill(ol, what, item) {  // only what is new or has changed: the mouse may be over the others
  const sums = what.map(one => JSON.stringify(one));
  for (const li of [...ol.children]) if (!sums.includes(li.sum)) li.remove();
  what.forEach((one, i) => { if (ol.children[i]?.sum !== sums[i]) ol.insertBefore(Object.assign(item(one), { sum: sums[i] }), ol.children[i] ?? null); });
  while (ol.children.length > what.length) ol.lastChild.remove();  // the same move can be in a plan twice
}
function thought(b) {
  brain = b;
  if (!b) return;
  zero ||= b.latest;
  const moves = b.moves.filter(move => move.does);  // without words it only sees to its own notes
  $("#strip").className = b.works || b.heard.length ? "" : "new";
  fill($("#said"), b.heard, ([at, words]) => bar(at, undefined, { textContent: `“${words}”` }));
  fill($("#thoughts"), b.thoughts, ({ began, ended, sees, why, ok, wrote }) => bar(began, ended, { className: !ended ? "now" : ok ? "" : "no", textContent: wrote && "✎", title: plain(lines(ended && `thought for ${secs(ended - began)}`, sees, why, wrote && `into the notebook: ${wrote}`)) }));
  fill($("#did"), moves, move => bar(move.began, move.ended, { className: move.how || "now", title: all(move) }, make("span", { textContent: move.does })));
  const { checks = [] } = b;  // a live.py from before that has none
  fill($("#looks"), [...b.eyes, ...checks.map(check => [check.began, check.ended, all(check), check.how])], ([began, ended, title, className = ""]) => bar(began, ended, { title, className }));
  fill($("#reflex"), b.reflex, ([began, ended, title]) => bar(began, ended, { title }));
  fill($("#then"), merged(b.next.filter(([does]) => does), one => one[0]), ([[does], n]) => make("li", { textContent: times(does, n) }));
  put($("#practice"), b.practice ?? ""), $("#practice").title = b.practice ?? "";
  const past = [...checks.slice(-4), ...moves.filter(move => move.ended && (move.note || !move.program.startsWith("see(")))].reverse().sort((one, other) => other.ended - one.ended);
  fill($("#past"), merged(past, move => `${move.how} ${move.does} ${move.note}`), ([move, n]) => make("li", { className: move.how, title: all(move) },
    times(move.does, n), ...move.kind ? [make("em", { textContent: move.kind })] : [], ...move.note ? [make("small", { textContent: move.note })] : []));
}
function mind({ now, status: [which, , todo], state }) {
  if (!brain) return;
  const { works, done, over, thoughts, latest, sees, ok, began, ended } = brain, moves = brain.moves.filter(move => move.does), present = brain.moves.at(-1), before = moves.at(-2);
  const runs = present && !present.ended && (!over || state?.busy), thinking = runs && !present.does, move = runs && !thinking ? present : moves.at(-1), why = plain(brain.why);
  const next = brain.next.filter(([does]) => does), instead = brain.instead.filter(does => does);
  shownDreams(now);
  const dreams = brain.dreams?.some(dream => !dream.ended);
  const thought = thoughts.at(-1), thinks = thought && !thought.ended, t = which !== "off" && (runs || thinks || dreams) ? now : Math.min(now, latest + 5);  // the strip stands still while nobody does anything
  for (const ol of ROWS) ol.style.transform = `translateX(${(zero - t) * SECOND}cqw)`;
  const [does, because, kind] = /off|lost|bumped/.test(which) ? [which === "bumped" ? "Stopped" : "Offline", todo || "The arm's server isn't running", "no"]
    : which === "stopped" ? ["Stopped", "Nothing moves until you say something", "no"]
    : move?.how === "broken" && (runs || works) ? [`✕ ${move.does}`, "The brain has broken that off", "no"]
    : thinking ? ["Thinking", plain(present.why), "now"]
    : runs ? [move.does, plain(move.why), "now"]
    : done ? ["Done", `${moves.filter(move => move.began >= began).length} moves in ${secs(ended - began)}`, "yes"]
    : over ? ["Ended", "The brain isn't running any more", ""]
    : !works ? ["Waits for you", "Hold F8 and say what it should do, or write it below", ""]
    : move?.how === "failed" ? [`✕ ${move.does}`, `That didn't work: ${move.note}`, "no"] : ["Waits", dreams ? "First the brain imagines how that would go" : "The brain is choosing the next move", ""];
  put($("#does"), does), $("#does").className = kind, put($("#why"), because);
  put($("#else"), kind === "now" && instead.length ? `if that fails: ${small(instead.join(", then "))}` : "");
  put($("#kind"), kind === "now" && !thinking || move?.how === "failed" || move?.how === "broken" ? move?.kind ?? "" : "");
  const hand = kind === "now" && brain.reflex.at(-1)?.[1] === null;
  put($("#last"), hand ? "the reflex has the hand" : kind === "now" && before?.note ? `another way, after ✕ ${small(before.does)}` : ""), $("#last").className = hand ? "reflex" : "", put($("#takes"), kind === "now" ? secs(now - present.began) : "");
  put($("#sees"), plain(sees)), $("#sees").className = ok ? "" : "no";
  put($("#thinks"), thinks ? `thinking ${secs(now - thought.began)}` : thought && works ? `thought for ${secs(thought.ended - thought.began)}` : ""), $("#thinks").className = thinks ? "now" : "";
  const plan = works ? merged(next, one => one[0]).slice(0, 3).map(([[does], n]) => times(does, n)) : [], [first] = plan, at = present?.began, other = first && chosen.first && chosen.first !== first && at === chosen.at;  // it has changed its mind
  if (works && !first && kind) plan.push(kind === "no" ? "Another way" : thinks ? "It thinks about that" : "First see how this one ends");
  if (chosen.plan !== `${plan}`) $("#next").replaceChildren(...plan.map((textContent, i) => make("li", { textContent }, ...other && !i ? [make("s", { textContent: chosen.first })] : [])));
  chosen = { plan: `${plan}`, first, at };
  put($("#because"), why !== because ? why : "");
  const notes = state?.notes ?? [], newest = plain(notes.at(-1)?.replace(/^\d+\. /, "") ?? ""), was = $("#notes span");
  if (was.textContent !== newest) was.replaceWith(make("span", { textContent: newest, title: notes.join("\n"), className: was.textContent && "new" }));
  put($("#notes small"), notes.length ? `${notes.length} line${notes.length > 1 ? "s" : ""}` : "still empty");
}

// --- what the brain imagines: a card for each program, and the arm's own move as a ghost on the desk picture, 1.5 s ahead ---

const films = new Map();  // name → the picture of 8 x 4 frames, and whether it has come
function film(name) {
  if (films.has(name)) return films.get(name);
  const one = { img: new Image(), ok: false, tries: 0 };
  one.img.onload = () => { one.ok = true; };
  one.img.onerror = () => { if (++one.tries < 20) setTimeout(() => { one.img.src = `/dreams/${name}?${one.tries}`; }, 500); };  // it may be there a second or two later
  one.img.src = `/dreams/${name}`;
  films.set(name, one);
  for (const old of [...films.keys()].slice(0, -12)) films.delete(old);  // each is 10 MB
  return one;
}

const cards = new Map();  // key → its li
function card() {
  const still = make("canvas", { width: 480, height: 270 }), frame = make("i"), letter = make("b"), does = make("span"), note = make("p");
  return Object.assign(make("li", {}, make("div", {}, still, frame), make("div", {}, letter, does), note), { still, frame, letter, does, note, from: performance.now() / 1000 });
}
function shownDreams(now) {
  const fresh = (brain.dreams ?? []).filter(d => d.ended ? now - d.ended < 60 : now - d.began < 90);
  let shown = fresh.filter(d => d.which.length === 1);
  if (!shown.length) shown = fresh;  // else what it has just begun, or a later step
  shown = shown.slice(-4);
  const keys = shown.map(d => `${d.which} ${d.began ?? d.ended}`), ol = $("#dreams");
  for (const [key, li] of cards) if (!keys.includes(key)) li.remove(), cards.delete(key);
  shown.forEach((d, i) => {
    let li = cards.get(keys[i]);
    if (!li) cards.set(keys[i], li = card());
    if (ol.children[i] !== li) ol.insertBefore(li, ol.children[i] ?? null);
    li.dream = d, li.className = `${d.how}${d.ended ? "" : " open"}${d.note === "it couldn't imagine that" ? " unsure" : ""}`, li.title = plain([d.does, d.note].filter(Boolean).join(": "));
    put(li.letter, d.which.length === 1 ? d.which : "");
    put(li.does, plain(d.does || (d.which === "now" ? "the move it has just begun" : d.which === "then" ? "a later step of the plan" : "another way")));
    put(li.note, d.ended ? plain(d.note) : "imagining it");
  });
  const open = shown.filter(d => !d.ended);
  put($("#dreamt span"), open.length ? `the brain is imagining ${shown.length > 1 ? `${shown.length} ways` : "how it goes"}` : "the brain imagined");
  lasting(open[0]?.began ?? Math.max(0, ...shown.map(d => d.ended)), 0, $("#dreamt time")).className = open.length ? "now" : "ago";
}

const sheet = i => [i % 8, Math.floor(i / 8)];
let clock = 0, ghost = localStorage.ghost !== "off", drawnGhost = "";  // clock: the server's time less this page's
function ghostButton() { put($("#ahead button"), ghost ? "hide imagined arm" : "show imagined arm"); }
$("#ahead button").onclick = () => { ghost = !ghost, localStorage.ghost = ghost ? "on" : "off", ghostButton(); };
ghostButton();
setInterval(() => {
  const t = performance.now() / 1000;
  for (const li of cards.values()) {
    if (li.still && seenDesk) li.still.getContext("2d").drawImage($("#high canvas"), 0, 0, 480, 270), li.still = null;  // the desk as it is when the idea arrives
    const { film: name, lasts } = li.dream;
    if (!name) continue;
    const { ok, img } = film(name), loop = Math.max(2.5, Math.min(7, lasts / 3)), [x, y] = sheet(Math.min(31, Math.floor((t - li.from) % (loop + .8) / loop * 32)));
    if (!ok) continue;
    if (li.frame.name !== name) li.frame.name = name, li.frame.style.backgroundImage = `url("${img.src}")`;
    li.frame.style.backgroundPosition = `${x / 7 * 100}% ${y / 3 * 100}%`;
  }
  const move = brain?.moves.at(-1), runs = move && !move.ended && move.does && move.film && (!brain.over || last?.state?.busy) && last?.status[0] !== "stopped";
  const at = runs ? t + clock - move.began + 1.5 : 0, one = runs && film(move.film), on = !!(ghost && one?.ok && at < move.lasts);
  const g = $("#high .ghost");
  g.classList.toggle("on", on), $("#ahead span").classList.toggle("on", on);
  if (!on) return;
  const [x, y] = sheet(Math.max(0, Math.min(31, Math.floor(at / move.lasts * 32)))), sum = `${move.film} ${x} ${y}`;
  if (sum === drawnGhost) return;
  drawnGhost = sum;
  const c = g.getContext("2d");
  c.clearRect(0, 0, 1280, 720), c.drawImage(one.img, 384 * x, 216 * y, 384, 216, 0, 0, 1280, 720);
}, 66);

const TINT = /("""[^]*?"""|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*')|(#.*)|\b\w+(?=\()/g;
function code(text, bad) {  // bad: the line that it ended at
  const lines = [[]], parts = [];
  let from = 0;
  for (const m of text.matchAll(TINT)) parts.push([null, text.slice(from, m.index)], [m[1] ? "q" : m[2] ? "i" : "em", m[0]]), from = m.index + m[0].length;
  for (const [tag, piece] of [...parts, [null, text.slice(from)]]) piece.split("\n").forEach((piece, i) => {
    if (i) lines.push([]);
    if (piece) lines.at(-1).push(tag ? make(tag, { textContent: piece }) : piece);
  });
  return make("ol", { className: "code" }, ...lines.map((inside, i) => make("li", { className: i + 1 === bad ? "bad" : "" }, make("div", {}, ...inside))));
}

const still = el => Math.abs(el.scrollTop - (el.at ?? 0)) < 40 || el.scrollHeight - el.clientHeight - el.scrollTop < 40;  // nobody has scrolled there, or only back to its end
const scroll = (el, top) => { el.scrollTop = top, el.at = el.scrollTop; };
const middle = li => li && scroll(li.parentNode, li.offsetTop - li.parentNode.clientHeight / 2);
function settle(el) {  // at its end, or at the beginning of an answer that is too long for it
  const li = $("li.order.done:last-child", el);
  scroll(el, li ? li.offsetTop - 8 : el.scrollHeight);
}
for (const el of BOTH) new ResizeObserver(() => still(el) && settle(el)).observe(el);
function conversation(news) {
  const follow = BOTH.filter(still);
  news.forEach(entry);
  for (const [id, { li, how }] of [...shown].slice(0, -60)) li.remove(), how?.remove(), shown.delete(id);  // live.py keeps as many
  if (last) tick(last);
  follow.forEach(settle);
}

// --- typing ---

function text({ state: s, key }) {
  const { text: asked = "", there = "" } = s?.typing ?? {}, signs = c => c.replaceAll("\n", "↵\n").replaceAll("\t", "⇥");
  let good = 0;
  while (good < there.length && there[good] === asked[good]) good++;
  const rest = asked.slice(good), line = $("#line"), sum = JSON.stringify([asked, there, !!key]);
  if (line.dataset.sum === sum) return;
  line.dataset.sum = sum;
  line.replaceChildren(make("b", { textContent: signs(asked.slice(0, good)) }), make("s", { textContent: signs(there.slice(good)) }), make(key ? "u" : "span", { textContent: signs(rest.slice(0, 1)) }), signs(rest.slice(1)));
  line.scrollTop = line.children[2].offsetTop - line.offsetTop - line.clientHeight / 2;
}

let caps = null, sum = "";
const spots = svg("g", {}), tip = svg("circle", { id: "tip", r: .2 });
function map(m) {
  const s = m.state, t = s?.typing;
  $("#map").hidden = !t || !t.text && !s.blind;
  if (!t) return;
  if (!caps) {
    caps = Object.fromEntries(Object.entries(t.keys).map(([key, [x, y, wide]]) => [key, svg("rect", { x: x - wide / 2 + .05, y: y - .45, width: wide - .1, height: .9, rx: .12 })]));
    $("#map svg").append(...Object.values(caps), spots, ...Object.entries(t.keys).map(([key, [x, y]]) => svg("text", { x, y }, name(key))), tip);
  }
  const got = new Set(s.said.flatMap(s => s.match(/^write: got (the space bar|.)/)?.[1].replace("the space bar", " ").toLowerCase() ?? [])), learning = !t.map;
  for (const [key, cap] of Object.entries(caps)) {
    cap.classList.toggle("to", key === m.key || learning && got.has(key));
    cap.classList.toggle("hit", m.down.includes(key) && m.right);
    cap.classList.toggle("miss", m.down.includes(key) && !m.right);
    cap.classList.toggle("show", learning && "1-z/ ".includes(key));
  }
  if (sum !== JSON.stringify(m.spots)) {
    sum = JSON.stringify(m.spots);
    spots.replaceChildren(...m.spots.map(([cx, cy, right], i, all) => svg("circle", { cx, cy, r: .1, class: right ? "" : "no", opacity: .35 + .65 * i / all.length })));
  }
  const over = !learning && twin.over;
  tip.style.display = over ? "" : "none";
  if (over) tip.setAttribute("cx", over[0]), tip.setAttribute("cy", over[1]), tip.setAttribute("r", .16 + Math.max(0, Math.min(1, over[2] / 80)));
}

// --- details: the joints, and what was really sent to the servos: tell.py overhears it ---

const dials = Object.entries(JOINTS).map(([joint, label]) => { const el = make("div", {}, label, make("b"), make("small")); $("#joints").append(el); return [joint, el]; });
const FIVE = Object.entries(JOINTS).slice(0, 5), moves = $("#moves"), WORD = { " ": "space", "\b": "Backspace", "\n": "Enter", "\t": "Tab", shift: "Shift" };
let sent = [], lineAt = 0, was = null, about = "";
$("#more").ontoggle = () => moves.replaceChildren(about = "");  // what it held was from before
function details({ status: [which], state: s, key }) {
  const { Present_Position: is, Goal_Position: to, Present_Temperature: warm } = s.heard, unit = joint => joint === "gripper" ? "%" : "°";
  for (const [joint, el] of dials) put($("b", el), `${is?.[joint]?.toFixed(0) ?? "–"}${unit(joint)}`), put($("small", el), [to?.[joint] !== undefined && `to ${to[joint].toFixed(0)}${unit(joint)}`, warm && `${warm[joint]} °C`].filter(Boolean).join(", "));
  const goals = FIVE.map(([joint]) => to?.[joint] ?? NaN), now = performance.now();
  if (now - lineAt < 120 || !goals.some((v, i) => !(Math.abs(v - sent[i]) < .1)) || goals.some(isNaN)) return;  // a line for each tenth of a second or so in which that changed
  const at = which === "typing" && twin.tipAt(goals), [aside, up] = at && was ? [Math.hypot(at[0] - was[0], at[1] - was[1]), at[2] - was[2]] : [1, 0];
  was = at;
  const under = at && Object.entries(s.typing.keys).find(([, [x, y, wide]]) => Math.abs(at[0] - x) < wide / 2 && Math.abs(at[1] - y) < .5)?.[0], call = k => WORD[k] ?? k.toUpperCase();
  const what = at && key ? aside > .2 ? `to ${call(key)}` : up > 1 ? "up" : up < -1 && under ? `down on ${call(under)}` : about : s.steps.at(-1)[1];
  if (what !== about) moves.append(make("p", { className: "now", textContent: about = what }));
  const d = new Date(), time = `${d.toTimeString().slice(0, 8)}.${Math.floor(d.getMilliseconds() / 100)}`;
  moves.append(make("p", {}, time, ...FIVE.flatMap(([, label], i) => [` ${label}`, make("b", { textContent: goals[i].toFixed(1).padStart(6) })])));
  while (moves.children.length > 30) moves.firstChild.remove();
  sent = goals, lineAt = now;
}

// --- the line to live.py ---

let heard = 0;
function lost(which = "off") { const m = { ...last, status: [which, "offline", "", ""], state: last?.state }; header(m), boxed(m); }
setInterval(() => {  // live.py says something twice a second at least
  if (performance.now() - heard > 1500) lost(performance.now() - heard < 5000 ? "late" : "off");
}, 500);

function missing() {  // what is said in a picture's place
  places[1].classList.toggle("wrist", robots(1)), places[2].hidden = !robots(2);
  webcams.forEach(({ wrong = "" }, i) => {
    put($("i", places[i]), !wrong || robots(i) || i && webcams[1].lent && !webcams[0].wrong ? "" : `this camera ${wrong}`);
    if (i) places[i].hidden = wrong === "isn't used" && !robots(i);
  });
}

function connect() {
  line = new WebSocket(`ws://${location.host}/feed`);
  line.binaryType = "arraybuffer";
  line.onopen = () => { shown.clear(), BOTH.forEach(el => { el.replaceChildren(), el.at = 0; }); };
  line.onmessage = ({ data }) => {
    if (typeof data !== "string") return picture(data);
    const m = JSON.parse(data);
    if (m.webcams) return webcams = m.webcams, missing();
    if (m.talk) return conversation(m.talk);
    if ("brain" in m) return thought(m.brain);
    last = m, heard = performance.now(), clock = m.now - heard / 1000;
    if (!brain && m.status[0] === "off" || brain === NOBODY && m.status[0] !== "off") thought(brain ? null : NOBODY);  // until the arm is on, the page says who does what
    header(m), boxed(m), tick(m), mind(m), missing(), text(m), map(m), outlines(m);
    if (!m.state) return;
    if ($("#more").open) details(m);
    const at = m.state.heard.Present_Position;
    twin.show(at && Object.keys(JOINTS).map(j => at[j] ?? 5), m.state, m.key, m.spots, m.down, m.right);
  };
  line.onclose = () => {
    lost();
    webcams = [{ wrong: "has gone: live.py isn't running" }, { wrong: "isn't used" }], missing();
    setTimeout(connect, 1000);
  };
}
connect();
