// What Opus thinks, the newest on top: each thought with what it saw, what it thought, what it decided and why, and later what came of it. Its helpers and the quick checker stand in between.
const make = (tag, props = {}, ...inside) => { const el = Object.assign(document.createElement(tag), props); el.append(...inside.filter(one => one || one === 0)); return el; };
const secs = s => s < 59.5 ? `${s.toFixed(s < 9.95 ? 1 : 0)} s` : `${Math.floor((s + .5) / 60)}:${`${Math.floor((s + .5) % 60)}`.padStart(2, 0)} min`;
const clock = at => new Date(1000 * at).toTimeString().slice(0, 8), small = words => words.replace(/^./, c => c.toLowerCase()), big = words => words.replace(/^./, c => c.toUpperCase());
const and = all => all.length > 1 ? `${all.slice(0, -1).join(", then ")}, then ${all.at(-1)}` : all[0] ?? "";
const MARK = { yes: "✓", worked: "✓", no: "✕", failed: "✕", broken: "✕", stopped: "✕", hidden: "?", unsure: "?" };

export class Thoughts {
  constructor(ol, { plain, code, replay }) {  // plain, code: live.js's, for words and for programs. replay(file): shows what a copy of the desk made of something
    Object.assign(this, { ol, plain, code, replay, all: new Map(), up: new Set() });  // up: the ids of what somebody has unfolded
    ol.addEventListener("scroll", () => { if (ol.scrollTop < 40) this.missed(0); });
    this.pill = make("button", { className: "pill", hidden: true, tabIndex: -1, onclick: () => ol.scrollTo({ top: 0, behavior: "smooth" }) });
    ol.before(this.pill), this.unread = 0;
  }

  clear() { this.all.clear(), this.ol.replaceChildren(), this.missed(0); }

  missed(n) {
    this.unread = n, this.pill.hidden = !n, this.pill.textContent = `↑ ${n} new`;
  }

  hear(news, first) {  // entries that are new or have changed. first: the oldest one that there still is
    const away = this.ol.scrollTop > 40, last = Math.max(0, ...this.all.keys());
    for (const e of news) this.all.set(e.id, { ...this.all.get(e.id), e });
    for (const [id, one] of this.all) if (id < first || one.e.kind === "gone") one.li?.remove(), this.all.delete(id);
    const ids = [...this.all.keys()].sort((a, b) => a - b), fresh = new Set(news.map(e => e.id));
    let plan = "", run = null;  // run: thoughts in a row that change nothing. Of these only the newest stands there
    for (const id of ids) {
      const one = this.all.get(id), { e } = one, does = `${e.does ?? ""}`;
      const quiet = e.kind === "thought" && e.took !== null && !(e.stops || e.done || e.says || e.learnt || e.list || e.helps.length || e.ways.length || e.came.length || e.thought) && (!does || plan.endsWith(does));
      if (e.kind === "thought" && e.took !== null) plan = does || plan;
      if (one.quiet !== quiet) one.quiet = quiet, fresh.add(id);
      if (e.kind !== "check") run = quiet ? [...run ?? [], id] : null;
      if (run) for (const other of run) this.all.get(other).run = run;
      else delete one.run;
    }
    for (const id of ids) {
      const one = this.all.get(id), n = one.run?.length ?? 0, newest = !n || one.run.at(-1) === id, more = newest && n > 1 ? n - 1 : 0;
      if (one.hides !== (!newest && !this.up.has(one.run[0])) || one.others !== more) one.hides = !newest && !this.up.has(one.run[0]), one.others = more, fresh.add(id);
    }
    for (const id of ids) if (fresh.has(id)) this.draw(id, id > last && !!last);
    const shown = news.filter(e => e.id > last && e.kind !== "check").length;
    if (away && shown) this.missed(this.unread + shown);
  }

  draw(id, arrives) {
    const one = this.all.get(id), { e } = one, li = make("li", { hidden: one.hides, className: `${e.kind}${one.quiet ? " quiet" : ""}${e.took === null ? " now" : ""}${arrives ? " new" : ""}${e.stops ? " stops" : ""}`, e });
    li.append(...{ thought: () => one.quiet ? this.brief(one) : this.thought(e), help: () => this.thought(e), check: () => this.check(e), heard: () => [make("p", { textContent: `“${e.words}”` }), this.when(e)], news: () => [make("p", { textContent: e.words, className: e.bad ? "no" : "" }), this.when(e)] }[e.kind]());
    for (const fold of li.querySelectorAll("[data-fold]")) this.folds(fold, `${id} ${fold.dataset.fold}`);
    one.li?.remove(), one.li = li;
    li.end = e.took === null ? 1e12 - 1e6 * e.who : e.at + (e.took ?? 0);  // what somebody is still at stands on top, Opus itself first. The others by when they were through
    this.ol.insertBefore(li, [...this.ol.children].find(other => other.end < li.end || other.end === li.end && other.e.id < id) ?? null);
  }

  folds(el, key) {  // stays as somebody has left it when the entry is drawn anew
    const fill = () => { if (el.open && el.code) el.append(...el.code()), el.code = null; };
    el.open = this.up.has(key), fill();
    el.ontoggle = () => { el.open ? this.up.add(key) : this.up.delete(key), fill(); };
  }

  when = e => make("time", { textContent: clock(e.at) });
  row = (label, ...inside) => make("div", { className: "row" }, make("i", { textContent: label }), make("div", {}, ...inside));

  brief({ e, others }) {  // it has only had another look
    const more = others ? make("button", { tabIndex: -1, textContent: `${others} more look${others > 1 ? "s" : ""}`, onclick: () => { const { run } = this.all.get(e.id); this.up.has(run[0]) ? this.up.delete(run[0]) : this.up.add(run[0]); this.hear([], 0); } }) : "";
    return [make("p", { textContent: this.plain(e.sees) }), make("small", { textContent: e.why ? this.plain(e.why) : "" }), make("span", {}, more, this.when(e))];
  }

  check(e) {
    const said = { yes: "yes", no: `no, ${e.says}`, hidden: "it can't see that" }[e.how];
    return [make("p", {}, make("b", { textContent: "Quick checker " }), this.plain(e.claim).replace(/\.$/, ""), "? ", make("em", { className: e.how, textContent: said })), make("time", { textContent: secs(e.took) })];
  }

  thought(e) {
    const helper = e.kind === "help", open = e.took === null, words = this.plain(e.thought ?? ""), long = words.length > 420;
    const who = helper ? `Helper ${e.who}${e.round > 1 ? `, round ${e.round}` : ""}` : "Opus";
    const took = make("time");
    if (open) took.dataset.from = e.at;
    else took.textContent = e.took < 3 && !words ? "at once" : `thought for ${secs(e.took)}`;
    const all = [make("header", {}, make("b", { textContent: who }), make("span", { textContent: clock(e.at) }), took)];
    if (helper && e.job && (e.round ?? 1) < 2) all.push(make("p", { className: "job", textContent: /^Find the step of that order/.test(e.job) ? "works out the hardest step of this order" : `works out: ${this.plain(e.job)}` }));
    if (e.sees) all.push(make("p", { className: "sees", textContent: this.plain(e.sees) }));
    else if (open) all.push(make("p", { className: "sees", textContent: helper ? "Thinks about ways to do it" : "Looks at the newest pictures and thinks" }));
    if (words) all.push(long && !open ? make("details", { className: "thinks" }, make("summary", { textContent: words.slice(0, 400).replace(/\s+\S*$/, " …") }), make("p", { textContent: words })) : make("p", { className: "thinks", textContent: open ? words.slice(-600) : words }));
    if (all.at(-1).matches("details")) all.at(-1).dataset.fold = "thinks";
    if (open) return all;
    const does = e.does.map((one, i) => i ? small(one) : one), why = this.plain(e.why).replace(/\.$/, "");
    if (helper) all.push(this.row(e.good ? "found" : e.tries ? "tries" : "says", make("p", { textContent: e.good ? `${and(does) || "a way"}. ${big(why)}` : big(why) })));
    else all.push(this.row(e.stops ? "breaks off" : e.done ? "is done" : does.length ? "decides" : e.code ? "puts right" : "waits", make("p", {}, does.length ? make("strong", { textContent: this.plain(and(does)) }) : "", does.length && why ? make("small", { textContent: ` ${small(why)}` }) : big(why))));
    if (e.other && does.length && e.other !== "Look" && small(e.other) !== small(does[0])) all.push(this.row("or else", make("p", { textContent: small(e.other) })));
    if (e.list) all.push(this.row("corrects", make("p", { textContent: "where it believes the things are" })));
    for (const job of e.helps ?? []) all.push(this.row("asks a helper", make("p", { textContent: this.plain(job) })));
    if (e.ways.length) all.push(this.row(helper ? "in the copies" : "tries out", ...[...e.ways].sort((a, b) => a.which < b.which ? -1 : 1).map(way => this.way(way))));
    if (e.says) all.push(this.row("says", make("p", { textContent: `“${e.says}”` })));
    if (e.learnt) all.push(this.row("writes down", make("p", { textContent: this.plain(e.learnt) })));
    const came = e.came.filter(move => move.does || move.note);
    if (came.length) all.push(this.row("came of it", ...came.map(move => {
      const time = make("time");
      if (move.ended) time.textContent = secs(move.ended - move.began);
      else time.dataset.from = move.began;
      return make("p", { className: move.ended ? move.how : "now" }, make("span", { textContent: MARK[move.how] ?? "" }), `${move.does || "Its own notes"}${move.note ? `: ${small(this.plain(move.note))}` : move.ended ? "" : ", the arm is at it"}`, move.file ? make("button", { className: "watch", tabIndex: -1, textContent: "see it imagined", onclick: () => this.replay(move.file) }) : "", time);
    })));
    const code = [e.code, e.good, ...e.came.map(move => move.code)].filter(text => text && text.includes("(")).filter((text, i, them) => !them.slice(0, i).some(other => other.includes(text)));
    if (code.length) {
      all.push(make("details", { className: "code-of" }, make("summary", { textContent: "the program" })));
      all.at(-1).dataset.fold = "code", all.at(-1).code = () => code.map(text => this.code(text));  // drawn once somebody wants to see it
    }
    return all;
  }

  way(way) {  // one of the tries in a copy of the desk, with how it ended. A click plays it again
    return make("button", { className: `way ${way.how}`, tabIndex: -1, disabled: !way.file, onclick: () => this.replay(way.file) },
      make("b", { textContent: way.which }), make("span", { textContent: way.does || "another way" }), way.file ? make("i", { textContent: "watch" }) : "", make("em", { textContent: way.how ? `${way.how === "yes" ? "" : `${MARK[way.how]} `}${small(this.plain(way.note))}${way.sure ? `, the same in ${way.sure} others` : way.tries ? `. With other numbers ${way.tries[0]} of ${way.tries[1]} went well` : ""}` : "being tried" }));
  }
}
