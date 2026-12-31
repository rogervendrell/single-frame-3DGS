// ---------- small helpers ----------
const $ = (id) => document.getElementById(id);
function h(tag, props = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (v === undefined || v === null || v === false) continue;
    if (k.startsWith("on")) e[k] = v;
    else if (k === "class") e.className = v;
    else if (k in e && k !== "list" && typeof v !== "string") e[k] = v;
    else if (k === "value") e.value = v;
    else e.setAttribute(k, v === true ? "" : v);
  }
  e.append(...kids.flat(3).filter((x) => x !== null && x !== undefined && x !== false));
  return e;
}
const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;
const deg = (n) => `${n > 0 ? "+" : n < 0 ? "−" : ""}${Math.abs(n)}°`;
const bytes = (n) => n >= 1e9 ? `${(n / 1e9).toFixed(1)} GB` : n >= 1e6 ? `${Math.round(n / 1e6)} MB` : `${Math.max(1, Math.round(n / 1e3))} KB`;
const mins = (s) => s < 90 ? `${Math.round(s)} s` : s < 5400 ? `${Math.round(s / 60)} min` : `${(s / 3600).toFixed(1)} h`;
const when = (t) => new Date(t * 1000).toLocaleString([], { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });

let toastTimer;
function toast(text, bad) {
  $("toast").textContent = text;
  $("toast").className = "show" + (bad ? " err" : "");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { $("toast").className = ""; }, bad ? 8000 : 3500);
}
async function api(path, body, method) {
  const opt = body === undefined && !method ? {} : { method: method || "POST" };
  if (body instanceof FormData || body instanceof Blob) opt.body = body;
  else if (body !== undefined) { opt.body = JSON.stringify(body); opt.headers = { "Content-Type": "application/json" }; }
  let r;
  try { r = await fetch("/api/" + path, opt); } catch { throw new Error("The interface is not running. Start it again with ./start.sh"); }
  const text = await r.text();
  let data = {};
  try { data = JSON.parse(text); } catch { if (r.ok) throw new Error("Unexpected answer from the server"); }
  if (!r.ok) throw new Error(data.error || text || `Error ${r.status}`);
  return data;
}
/** Run an action from a button: disables it meanwhile, shows any error, then refreshes. */
const act = (fn) => async (ev) => {
  const b = ev?.currentTarget;
  if (b) b.disabled = true;
  try { await fn(ev); } catch (e) { toast(e.message, true); }
  await refreshing;  // one that began before the action would bring back old information
  await refresh();
  if (b?.isConnected) b.disabled = false;
};

function openDialog(content, wide, onclose) {
  const d = $("dialog");
  if (d.open) d.close();
  d.className = wide ? "wide" : "";
  d.replaceChildren(content);
  d.onclose = () => { d.replaceChildren(); onclose?.(); };
  d.showModal();
}
const closeDialog = () => $("dialog").close();
function confirmBox(title, text, yes) {
  return new Promise((done) => {
    let ok = false;
    openDialog(h("div", { class: "stack" }, h("h2", {}, title), h("p", {}, text),
      h("div", { class: "row" }, h("button", { onclick: () => { ok = true; closeDialog(); } }, yes), h("button", { class: "plain", autofocus: true, onclick: closeDialog }, "Cancel"))), false, () => done(ok));
  });
}
/** Keep one element per item and rebuild it only when its signature changes, so videos keep playing. */
function keyed(box, items, sig, build) {
  const old = new Map([...box.children].map((e) => [e.dataset.key, e]));
  const next = items.map((x) => {
    const s = JSON.stringify(sig(x)), have = old.get(x.id);
    if (have && have.dataset.sig === s) return have;
    const e = build(x);
    e.dataset.key = x.id;
    e.dataset.sig = s;
    return e;
  });
  if (next.length !== box.children.length || next.some((e, i) => e !== box.children[i])) box.replaceChildren(...next);
}

// ---------- state ----------
let S = null, P = null, tab = "photo", view = null, viewKey = "", skew = 0;
const TABS = { photo: "Photo", main: "Main orbit", extra: "Extra orbits", splat: "Splat", files: "Files" };
const current = () => location.hash.slice(1).split("/")[0];
const go = (pid, t) => { location.hash = pid ? `${pid}/${t || "photo"}` : ""; };
const file = (path, v) => `/files/${P.id}/${path}${v ? `?v=${v}` : ""}`;
const orbitUrl = (o, f) => file(`orbits/${o.id}/${f}`, Math.round(o.made || 0));
const frameUrl = (o, n) => orbitUrl(o, `frame_${String(n).padStart(5, "0")}_.png`);
const orbitName = (o) => o.kind === "main" ? `Main orbit ${P.orbits.filter((x) => x.kind === "main").findIndex((x) => x.id === o.id) + 1}` : `${o.state === "preview" ? "Preview" : "Orbit"} ${deg(o.elevation)}`;
const jobFor = (id) => S.jobs.find((j) => (j.state === "running" || j.state === "waiting") && (j.spec.orbit === id || j.spec.splat === id));

let refreshing = null;
function refresh() {
  return refreshing ??= (async () => {
    try {
      S = await api("state");
      skew = S.now - Date.now() / 1000;
      const [pid, t] = location.hash.slice(1).split("/");
      if (pid && S.projects.some((p) => p.id === pid)) {
        const got = await api(`projects/${pid}`);
        if (current() === pid) { P = got; tab = TABS[t] ? t : "photo"; }
      } else P = null;
      $("system").classList.remove("bad");
      render();
    } catch (e) {
      $("system").textContent = e.message;
      $("system").className = "small bad";
    } finally { refreshing = null; }
  })();
}
addEventListener("hashchange", async () => { await refreshing; refresh(); });
setInterval(() => { if (!document.hidden) refresh(); }, 2000);
addEventListener("visibilitychange", () => { if (!document.hidden) refresh(); });

function render() {
  renderSide();
  const key = P ? `${P.id}/${tab}` : "home";
  if (key !== viewKey) {
    view?.close?.();
    viewKey = key;
    view = P ? projectView() : homeView();
    $("main").replaceChildren(view.el);
  }
  view.update?.();
}

// ---------- side column ----------
function renameProject(p) {
  const i = h("input", { value: p.name, maxLength: 80, required: true, autofocus: true, "aria-label": "Project name" });
  openDialog(h("form", { class: "stack", onsubmit: act(async (e) => { e.preventDefault(); await api(`projects/${p.id}/rename`, { name: i.value }); closeDialog(); }) },
    h("h2", {}, "Rename project"), i, h("div", { class: "row" }, h("button", { class: "primary" }, "Save"), h("button", { type: "button", class: "plain", onclick: closeDialog }, "Cancel"))));
  i.select();
}
async function deleteProject(p) {
  if (S.jobs.some((j) => j.spec.project === p.id && ["waiting", "running"].includes(j.state))) return toast(`${p.name} still has work in the queue. Cancel it first.`, true);
  if (!await confirmBox(`Delete ${p.name}?`, "The photo and all its orbits and splats are removed from disk. This can't be undone.", "Delete project")) return;
  await api(`projects/${p.id}`, undefined, "DELETE");
  if (current() === p.id) go("");
  toast(`${p.name} deleted.`);
}
function icon(d) {
  const NS = "http://www.w3.org/2000/svg", svg = document.createElementNS(NS, "svg"), path = document.createElementNS(NS, "path");
  svg.setAttribute("viewBox", "0 0 16 16"); svg.setAttribute("aria-hidden", "true"); path.setAttribute("d", d);
  svg.append(path);
  return svg;
}
const PENCIL = "M3 13l.7-3L10.5 3.2l2.3 2.3L6 12.3z", BIN = "M3 4.5h10M6.5 4.5V3h3v1.5M4.5 4.5l.6 8.5h5.8l.6-8.5M6.8 7v3.8M9.2 7v3.8";
function renderSide() {
  keyed($("projects"), S.projects, (p) => [p, current() === p.id], (p) => h("div", { class: "projrow", "aria-current": String(current() === p.id) }, h("button", { class: "proj", onclick: () => go(p.id) },
    h("img", { src: `/files/${p.id}/photo_cropped.png?v=${p.rev}`, alt: "" }),
    h("span", {}, h("b", {}, p.name), h("span", { class: "dim small" }, p.splats ? plural(p.splats, "splat") : p.orbits ? plural(p.orbits, "orbit") : "Photo only"))),
    h("button", { class: "plain icon", title: "Rename", "aria-label": `Rename ${p.name}`, onclick: () => renameProject(p) }, icon(PENCIL)),
    h("button", { class: "plain icon", title: "Delete", "aria-label": `Delete ${p.name}`, onclick: act(() => deleteProject(p)) }, icon(BIN))));
  const live = S.jobs.filter((j) => j.state === "running" || j.state === "waiting"), failed = S.jobs.filter((j) => j.state === "failed").slice(-1);
  const now = Date.now() / 1000 + skew;
  const left = live.reduce((a, j) => a + Math.max(j.state === "running" ? j.expected - (now - j.started) : j.expected, 0), 0);
  const kids = [h("div", { class: "row", style: "justify-content:space-between" }, h("h3", {}, "Queue"),
    live.length || S.paused ? h("button", { class: "plain small", title: S.paused ? "Start the waiting work" : "Finish the current job, then stop", onclick: act(() => api("queue", { paused: !S.paused })) }, S.paused ? "Resume" : "Pause") : "")];
  if (S.paused) kids.push(h("p", { class: "small" }, live.some((j) => j.state === "running") ? "Pausing after the current job." : "Paused. Waiting work starts when you press Resume."));
  if (!live.length) kids.push(h("p", { class: "dim small" }, "Nothing running."));
  for (const j of live) {
    const run = j.state === "running", spent = now - j.started;
    kids.push(h("div", { class: "job" },
      h("div", { class: "row" }, h("span", { class: "small" }, j.title), h("button", { class: "plain small", "aria-label": `Cancel ${j.title}`, disabled: j.cancelling, onclick: act(async () => {
        if (!run || await confirmBox("Stop this job?", `${j.title} has been running for ${mins(spent)}. What it has made so far is lost.`, "Stop it")) await api("queue", { cancel: j.id });
      }) }, j.cancelling ? "Stopping" : "Cancel")),
      run ? h("div", { class: "bar" }, h("i", { style: `width:${Math.min(97, 100 * spent / j.expected)}%` })) : "",
      h("span", { class: "dim small num" }, run ? `${j.phase}${j.step ? ` ${j.step}` : j.progress ? ` ${Math.round(j.progress * 100)}%` : ""} · ${mins(spent)} of about ${mins(j.expected)}` : `Waiting, about ${mins(j.expected)}`)));
  }
  if (live.length > 1) kids.push(h("p", { class: "small num" }, `Everything done in about ${mins(left)}`));
  const group = live.find((j) => j.spec.rounds)?.spec.rounds;
  if (group) kids.push(h("button", { class: "plain small", onclick: act(async () => { if (await confirmBox("Stop all rounds?", "The step that is running is lost and the ones after it are cancelled. Finished orbits and splats stay.", "Stop all rounds")) await api("queue", { cancel_rounds: group }); }) }, "Stop all rounds"));
  for (const j of failed) if (!live.length) kids.push(h("p", { class: "small bad" }, `${j.title}: ${j.error}`), h("button", { class: "plain small", onclick: act(() => api("queue", { clear: true })) }, "Dismiss"));
  // rebuilding would steal focus from a button being used, so only do it when something visible changed
  const sig = kids.map((k) => k.outerHTML).join("");
  if ($("queue").dataset.sig !== sig) { $("queue").dataset.sig = sig; $("queue").replaceChildren(...kids); }
  $("system").className = "small num " + (S.disk_free < 5e9 ? "bad" : "dim");
  $("system").textContent = `${bytes(S.disk_free)} free on disk${S.disk_free < 5e9 ? ". Free some space before generating." : ""}`;
}
$("new").onclick = () => go("");

// ---------- new project ----------
function homeView() {
  const input = h("input", { type: "file", accept: "image/*", hidden: true, onchange: () => input.files[0] && upload(input.files[0]) });
  const upload = async (f) => {
    const form = new FormData();
    form.append("photo", f);
    try { go((await api("projects", form)).id); } catch (e) { toast(e.message, true); }
    input.value = "";
  };
  const drop = h("div", { class: "drop",
    ondragover: (e) => { e.preventDefault(); drop.classList.add("over"); }, ondragleave: () => drop.classList.remove("over"),
    ondrop: (e) => { e.preventDefault(); drop.classList.remove("over"); if (e.dataTransfer.files[0]) upload(e.dataTransfer.files[0]); } },
    h("h1", {}, "Turn one photo into a 3D person"), h("p", { class: "dim" }, "Full body or bust, one person, sharp and evenly lit. Nothing leaves this computer."),
    h("button", { class: "primary", onclick: () => input.click() }, "Choose a photo"), h("span", { class: "dim small" }, "or drop it here"), input);
  return { el: drop };
}

// ---------- project ----------
function projectView() {
  const title = h("h1", {}), body = VIEWS[tab]();
  const bar = h("div", { class: "tabs", role: "tablist" }, Object.entries(TABS).map(([t, label]) =>
    h("button", { role: "tab", "aria-selected": String(t === tab), onclick: () => go(P.id, t) }, label)));
  return {
    el: h("div", {}, h("div", { class: "row" }, title, h("button", { class: "plain small", onclick: () => renameProject(P) }, "Rename")), bar, body.el),
    update() { title.textContent = P.name; body.update?.(); }, close: () => body.close?.(),
  };
}

function slider(label, min, max, format, onset) {
  const out = h("span", { class: "dim num" }), input = h("input", { type: "range", min, max, "aria-label": label });
  let busy = false;
  input.oninput = () => { busy = true; out.textContent = format(+input.value); };
  input.onchange = async () => { await onset(+input.value); busy = false; };
  return { el: h("label", { class: "field" }, h("span", { class: "row", style: "justify-content:space-between" }, label, out), input),
    set(v) { if (!busy) { input.value = v; out.textContent = format(v); } } };
}

function photoView() {
  const send = (body) => act(() => api(`projects/${P.id}/photo`, body))();
  const img = h("img", { alt: "Your photo", draggable: false }), crop = h("div", { class: "crop", hidden: true });
  const shot = h("div", { class: "shot" }, img, crop);
  let cropping = false, start = null, box = null;
  const paintCrop = (c) => {
    crop.hidden = !c;
    if (c) { const [w, ht] = P.photo.size; Object.assign(crop.style, { left: `${100 * c[0] / w}%`, top: `${100 * c[1] / ht}%`, width: `${100 * (c[2] - c[0]) / w}%`, height: `${100 * (c[3] - c[1]) / ht}%` }); }
  };
  const at = (e) => { const r = img.getBoundingClientRect(), [w, ht] = P.photo.size; return [Math.min(w, Math.max(0, (e.clientX - r.left) / r.width * w)), Math.min(ht, Math.max(0, (e.clientY - r.top) / r.height * ht))]; };
  shot.onpointerdown = (e) => { if (cropping) { e.preventDefault(); shot.setPointerCapture(e.pointerId); start = at(e); } };
  shot.onpointermove = (e) => { if (!start) return; const b = at(e); box = [Math.min(start[0], b[0]), Math.min(start[1], b[1]), Math.max(start[0], b[0]), Math.max(start[1], b[1])].map(Math.round); paintCrop(box); };
  shot.onpointerup = () => { start = null; };
  const setCropping = (on) => { cropping = on; shot.classList.toggle("cropping", on); box = null; cropBtn.hidden = on; cropTools.hidden = !on; paintCrop(P.photo.crop); };
  const cropBtn = h("button", { onclick: () => setCropping(true) }, "Crop");
  const cropTools = h("div", { class: "row", hidden: true }, h("span", { class: "small" }, "Drag a box around the person."),
    h("button", { class: "primary", onclick: async () => { if (!box) return toast("Drag a box on the photo first.", true); const b = box; setCropping(false); await send({ crop: b }); } }, "Use this crop"),
    h("button", { onclick: async () => { setCropping(false); if (P.photo.crop) await send({ crop: null }); } }, "Use the whole photo"), h("button", { class: "plain", onclick: () => setCropping(false) }, "Cancel"));

  const out = h("img", { alt: "Prepared picture", hidden: true }), wait = h("p", { class: "small", style: "padding:24px;line-height:1.5" });
  const bg = h("input", { type: "checkbox", onchange: () => send({ remove_bg: bg.checked }) });
  const edge = slider("Trim the outline", -5, 8, (v) => v ? `${Math.abs(v)} px ${v > 0 ? "inwards" : "outwards"}` : "as detected", (v) => send({ edge: v }));
  const side = slider("Extra space at the sides", 0, 60, (v) => `${v}%`, (v) => send({ side_space: v }));
  const top = slider("Extra space above", 0, 30, (v) => `${v}%`, (v) => send({ top_space: v }));
  const fix = h("button", { onclick: brushDialog }, "Correct by hand");
  const undo = h("button", { onclick: act(() => api(`projects/${P.id}/mask`, new Blob([]))) }, "Undo hand corrections");
  const again = h("button", { onclick: act(() => api(`projects/${P.id}/cutout`, {})) }, "Try again");
  const ok = h("button", { class: "primary", onclick: act(async () => { await api(`projects/${P.id}/photo`, { approved: true }); go(P.id, "main"); }) }, "Looks right, continue");
  const err = h("p", { class: "note err", hidden: true }), done = h("p", { class: "good" }, "Approved.");
  const maskTools = h("div", { class: "stack" }, edge.el, h("div", { class: "row" }, fix, undo), side.el, top.el, h("p", { class: "dim small" }, "Add space at the sides if an elbow or long hair could swing past the edge when the person turns."));
  const locked = h("p", { class: "dim small" }, "Changes here only affect orbits you generate from now on.");
  return {
    el: h("div", { class: "two" },
      h("div", { class: "shots" }, h("figure", {}, h("h3", {}, "Your photo"), shot, h("div", { class: "row" }, cropBtn, cropTools)), h("figure", {}, h("h3", {}, "What the orbit starts from"), h("div", { class: "shot" }, out, wait))),
      h("div", { class: "panel stack" }, h("h2", {}, "Check the cut-out"), h("p", { class: "dim" }, "Look for missing fingers and hair, and for leftovers of the background. Mistakes here end up in the 3D person."),
        h("label", { class: "check" }, bg, h("span", {}, "Remove the background", h("br"), h("span", { class: "dim small" }, "Recommended. Without it the scene is filmed too, which works less reliably, and only the person ends up in the splat."))),
        maskTools, err, again, h("div", { class: "row" }, ok, done), locked)),
    update() {
      const ph = P.photo, busy = S.jobs.find((j) => j.spec.kind === "cutout" && j.spec.project === P.id && ["waiting", "running"].includes(j.state));
      const src = file("photo.png", P.created);
      if (img.getAttribute("src") !== src) img.src = src;
      if (!cropping) paintCrop(ph.crop);
      bg.checked = ph.remove_bg;
      edge.set(ph.edge); side.set(ph.side_space); top.set(ph.top_space);
      maskTools.hidden = !ph.remove_bg;
      const have = !busy && (P.has_mask || !ph.remove_bg), url = `/api/projects/${P.id}/prepared.png?v=${ph.rev}`;
      if (have && out.getAttribute("src") !== url) out.src = url;
      out.hidden = !have;
      wait.hidden = have;
      wait.textContent = busy ? (busy.state === "waiting" ? (S.paused ? "The queue is paused. Press Resume to separate the person." : "Waiting for the current job to finish.") : "Separating the person from the background. This takes under a minute.") : "No cut-out yet.";
      fix.disabled = !have; undo.hidden = !P.edited_mask;
      err.hidden = !ph.cutout_error; err.textContent = ph.cutout_error || "";
      again.hidden = !!busy || P.has_mask;
      ok.disabled = !have; ok.hidden = ph.approved; done.hidden = !ph.approved;
      locked.hidden = !P.orbits.length;
    },
  };
}

/** Paint over the cut-out: erase leftovers or bring back missing parts. */
async function brushDialog() {
  const load = (src) => new Promise((ok, no) => { const i = new Image(); i.onload = () => ok(i); i.onerror = () => no(new Error("The cut-out could not be loaded.")); i.src = src; });
  let photo, mask0;
  try { [photo, mask0] = await Promise.all([load(file("photo_cropped.png", P.photo.rev)), load(file(P.edited_mask ? "edited_mask.png" : "auto_mask.png", P.photo.rev))]); } catch (e) { return toast(e.message, true); }
  const w = photo.naturalWidth, ht = photo.naturalHeight, make = () => { const c = h("canvas"); c.width = w; c.height = ht; return c; };
  // the mask is kept as opacity so the canvas can composite with it directly
  const mask = make(), mx = mask.getContext("2d"), person = make(), px = person.getContext("2d"), shown = make(), sx = shown.getContext("2d");
  mx.drawImage(mask0, 0, 0, w, ht);
  const d = mx.getImageData(0, 0, w, ht);
  for (let i = 0; i < d.data.length; i += 4) { d.data[i + 3] = d.data[i]; d.data[i] = d.data[i + 1] = d.data[i + 2] = 255; }
  mx.putImageData(d, 0, 0);
  let mode = "erase", last = null, history = [];
  const ghost = h("input", { type: "checkbox", checked: true, onchange: () => draw() });
  const draw = () => {
    px.globalCompositeOperation = "copy"; px.drawImage(mask, 0, 0);
    px.globalCompositeOperation = "source-in"; px.drawImage(photo, 0, 0);
    sx.fillStyle = "#808080"; sx.fillRect(0, 0, w, ht);
    if (ghost.checked) { sx.globalAlpha = 0.3; sx.drawImage(photo, 0, 0); sx.globalAlpha = 1; }
    sx.drawImage(person, 0, 0);
  };
  const size = h("input", { type: "range", min: 1, max: 100, value: 25 });
  const pos = (e) => { const r = shown.getBoundingClientRect(); return [(e.clientX - r.left) * w / r.width, (e.clientY - r.top) * ht / r.height]; };
  const stroke = (a, b) => {
    mx.globalCompositeOperation = mode === "erase" ? "destination-out" : "source-over";
    mx.strokeStyle = "#fff"; mx.lineCap = "round"; mx.lineWidth = Math.max(1, (size.value / 100) ** 1.5 * w * 0.3);
    mx.beginPath(); mx.moveTo(...a); mx.lineTo(b[0] + 0.01, b[1]); mx.stroke(); draw();
  };
  shown.onpointerdown = (e) => { shown.setPointerCapture(e.pointerId); history.push(mx.getImageData(0, 0, w, ht)); if (history.length > 12) history.shift(); last = pos(e); stroke(last, last); };
  shown.onpointermove = (e) => { if (last) { const b = pos(e); stroke(last, b); last = b; } };
  shown.onpointerup = shown.onpointercancel = () => { last = null; };
  const pick = (m) => { mode = m; er.classList.toggle("on", m === "erase"); re.classList.toggle("on", m === "restore"); };
  const er = h("button", { onclick: () => pick("erase") }, "Erase"), re = h("button", { onclick: () => pick("restore") }, "Bring back");
  const save = act(async () => {
    const c = make(), x = c.getContext("2d");
    x.fillStyle = "#000"; x.fillRect(0, 0, w, ht); x.drawImage(mask, 0, 0);
    await api(`projects/${P.id}/mask`, await new Promise((r) => c.toBlob(r, "image/png")));
    closeDialog();
  });
  pick("erase"); draw();
  openDialog(h("div", { class: "inspect brush" }, h("div", { class: "row", style: "justify-content:center" }, shown), h("div", { class: "stack" }, h("h2", {}, "Correct the cut-out"), h("div", { class: "row" }, er, re),
    h("label", { class: "field" }, h("span", {}, "Brush size"), size), h("label", { class: "check" }, ghost, "Show the removed background faintly"),
    h("button", { onclick: () => { const x = history.pop(); if (x) { mx.putImageData(x, 0, 0); draw(); } } }, "Undo last stroke"),
    h("div", { class: "row" }, h("button", { class: "primary", onclick: save }, "Save"), h("button", { class: "plain", onclick: closeDialog }, "Cancel")))), true);
}

// ---------- orbits ----------
function seedField() {
  const i = h("input", { type: "number", min: 0, placeholder: "random" });
  return { el: h("label", { class: "field" }, h("span", {}, "Seed"), i, h("span", { class: "dim small" }, "The same seed and settings give the same video. Leave it empty for a new variation.")), value: () => i.value === "" ? undefined : +i.value };
}
const splatName = (s) => `Splat ${P.splats.findIndex((x) => x.id === s.id) + 1}`;
const madeFrom = (o) => { const s = P.splats.find((x) => x.id === o.guide); return o.guide ? `, guided by ${s ? splatName(s) : "a deleted splat"}` : ""; };
const guess = (key, m) => mins(P.timings[key] ?? m * 60);

function orbitCard(o) {
  const job = jobFor(o.id), media = h("div", { class: "media" }), parts = [], base = `projects/${P.id}/orbits/${o.id}`;
  const showVideo = (f) => {
    const v = h("video", { src: orbitUrl(o, f), loop: true, muted: true, autoplay: !matchMedia("(prefers-reduced-motion: reduce)").matches, playsInline: true });
    v.muted = true;
    const b = h("button", { class: "small", onclick: () => v.paused ? v.play() : v.pause() }, "Pause");
    v.onplay = () => { b.textContent = "Pause"; }; v.onpause = () => { b.textContent = "Play"; };
    media.append(v, b);
  };
  const del = h("button", { class: "plain", onclick: act(async () => {
    const kids = P.orbits.filter((x) => x.base === o.id).length;
    if (await confirmBox(`Delete ${orbitName(o)}?`, kids ? `This also deletes the ${plural(kids, "extra orbit")} made from it. Finished splats stay.` : "Its video and frames are removed from disk. Finished splats stay.", "Delete")) await api(base, undefined, "DELETE");
  }) }, "Delete");
  const redo = P.orbits.some((x) => x.base === o.id) ? "" : h("button", { onclick: act(async () => {
    if (o.state !== "ready" || await confirmBox(`Replace ${orbitName(o)}?`, "The new variation takes its place. To keep both, start another orbit with the form instead.", "Replace it")) await api(base, { action: "retry", new_seed: true });
  }) }, "New variation");
  if (job || o.state === "waiting" || o.state === "running") {
    media.append(h("p", {}, job?.state === "running" ? "Generating. Progress is in the queue on the left." : "Waiting in the queue."));
  } else if (o.state === "failed") {
    media.append(h("p", {}, "Not finished"));
    parts.push(h("p", { class: "small bad" }, o.error), h("div", { class: "row" }, h("button", { onclick: act(() => api(base, { action: "generate" })) }, "Try again"), del));
  } else if (o.state === "preview") {
    showVideo(o.guide ? "guide.mp4" : "warp_00001_.mp4");
    parts.push(h("p", { class: "small dim" }, o.guide ? "The splat as it is now, seen from the new height. Holes and smears are normal: the video model redraws them. Check that the person is whole and inside the picture." : "A sketch to judge the angle, not a result. Shaking, rough edges and the magenta background are normal and are gone from the generated orbit. Look for large magenta holes in the body: those parts will be invented."),
      h("div", { class: "row" }, h("button", { class: "primary", onclick: act(() => api(base, { action: "generate" })) }, "Generate it"), del));
  } else {
    showVideo("orbit_00001_.mp4");
    const verdict = (v, label) => h("button", { class: o.verdict === v ? `on is${v}` : "", "aria-pressed": String(o.verdict === v), onclick: act(() => api(base, { action: "verdict", value: o.verdict === v ? null : v })) }, label);
    parts.push(h("div", { class: "row" }, verdict("good", "Good"), verdict("bad", "Reject"), o.frames_deleted ? "" : h("button", { onclick: () => inspect(o.id) }, "Inspect frames"), o.guide ? swap(o, media) : ""));
    if (o.frames_deleted) parts.push(h("p", { class: "small dim" }, "Its frames were deleted, so it can't be used in new splats."));
    if (o.excluded?.length) parts.push(h("p", { class: "small" }, `${plural(o.excluded.length, "frame")} left out`));
    if (o.kind === "main") {
      const c = o.camera, warn = c && (c.placed < 0.95 * (o.frames || 124) || Math.abs(c.sweep) < 340 || Math.abs(c.sweep) > 380);
      if (c) parts.push(h("p", { class: `small num ${warn ? "bad" : "dim"}` }, `Camera check: ${c.placed} of ${o.frames || 124} frames placed, ${Math.abs(c.sweep)}° turn.${warn ? " It is not a clean full circle, so the splat may suffer. Consider a new variation." : ""}`));
      else if (!o.frames_deleted) parts.push(h("p", { class: "small bad" }, `The camera could not be measured${o.camera_error ? `: ${o.camera_error}` : ""}. Extra orbits need it.`), h("button", { onclick: act(() => api(base, { action: "measure" })) }, "Measure the camera"));
    }
    parts.push(h("div", { class: "row" }, redo, del));
  }
  const again = P.orbits.filter((x) => x.kind === o.kind && x.elevation === o.elevation).length > 1 && o.kind === "extra" ? `, ${when(o.created)}` : "";
  return h("article", { class: `card ${o.verdict === "bad" ? "rejected" : ""}` }, media, h("div", { class: "body" }, h("div", {}, h("h3", {}, orbitName(o) + again),
    h("p", { class: "small dim num" }, `${o.width}×${o.height}${o.length ? `, ${o.length} frames` : ""}, ${o.steps} steps${madeFrom(o)}, seed ${o.seed}${o.made_in ? `, took ${mins(o.made_in)}` : ""}`)), parts));
}
/** Switch a guided orbit's video between the result and the splat film it was made from. */
function swap(o, media) {
  const b = h("button", { "aria-pressed": "false", onclick: () => {
    const v = media.querySelector("video"), t = v.currentTime, on = b.classList.toggle("on");
    b.setAttribute("aria-pressed", on);
    v.src = orbitUrl(o, on ? "guide.mp4" : "orbit_00001_.mp4");
    v.onloadedmetadata = () => { v.currentTime = t; };
  } }, "Show its guide");
  return b;
}
const orbitSig = (o) => [o, orbitName(o), madeFrom(o), jobFor(o.id)?.state, P.orbits.filter((x) => x.base === o.id).length, P.orbits.filter((x) => x.elevation === o.elevation).length];

/** Go through an orbit frame by frame and leave out the broken ones. */
function inspect(oid) {
  const get = () => P.orbits.find((x) => x.id === oid);
  let n = 1, out = new Set(get().excluded || []), from = null, dirty = false;
  const total = get().length || 124, img = h("img", { alt: "" }), shot = h("div", { class: "shot" }, img), label = h("h3", { class: "num" }), range = h("input", { type: "range", min: 1, max: total, "aria-label": "Frame" }), ticks = h("div", { class: "ticks" });
  const toggle = h("button", {}), count = h("p", { class: "small dim" });
  const show = (k) => {
    n = (k - 1 + total) % total + 1;
    img.src = frameUrl(get(), n);
    new Image().src = frameUrl(get(), n % total + 1);
    range.value = n; label.textContent = `Frame ${n} of ${total}`;
    shot.classList.toggle("out", out.has(n));
    toggle.textContent = out.has(n) ? "Bring this frame back" : "Leave this frame out";
    ticks.replaceChildren(...[...out].map((f) => h("i", { style: `left:${100 * (f - 1) / total}%` })));
    count.textContent = out.size ? `${plural(out.size, "frame")} left out of new splats.` : "All frames are used.";
  };
  toggle.onclick = () => { out.has(n) ? out.delete(n) : out.add(n); dirty = true; show(n); };
  const a = h("input", { type: "number", min: 1, max: total, style: "width:80px", "aria-label": "First frame" }), b = h("input", { type: "number", min: 1, max: total, style: "width:80px", "aria-label": "Last frame" });
  const many = (drop) => { const x = +a.value, y = +b.value; if (!(x >= 1 && y >= x && y <= total)) return toast(`Give a first and last frame between 1 and ${total}.`, true); for (let i = x; i <= y; i++) drop ? out.add(i) : out.delete(i); dirty = true; show(n); };
  range.oninput = () => show(+range.value);
  let x0 = null, n0 = 1;
  shot.onpointerdown = (e) => { shot.setPointerCapture(e.pointerId); x0 = e.clientX; n0 = n; };
  shot.onpointermove = (e) => { if (x0 !== null) { const k = n0 + Math.round((e.clientX - x0) / 6); if (((k - 1) % total + total) % total + 1 !== n) show(((k - 1) % total + total) % total + 1); } };
  shot.onpointerup = shot.onpointercancel = () => { x0 = null; };
  const keys = (e) => {
    if (e.target.type === "number" || e.target.type === "range") return;
    if (e.key === "ArrowRight") show(n + 1); else if (e.key === "ArrowLeft") show(n - 1); else if (e.key === "x") toggle.click(); else return;
    e.preventDefault();
  };
  addEventListener("keydown", keys);
  openDialog(h("div", { class: "inspect" }, h("div", { class: "stack" }, shot, h("div", {}, ticks, range)), h("div", { class: "stack" }, h("h2", {}, orbitName(get())), label, toggle, count,
    h("div", { class: "field" }, h("span", {}, "A whole stretch"), h("div", { class: "row" }, a, "to", b), h("div", { class: "row" }, h("button", { onclick: () => many(true) }, "Leave out"), h("button", { onclick: () => many(false) }, "Bring back"))),
    h("p", { class: "dim small" }, "Drag the picture to turn the person. Arrow keys step through frames, X leaves one out. Look for a changed face, extra fingers or clothes that shift."),
    h("button", { class: "primary", onclick: closeDialog }, "Done"))), true, () => {
    removeEventListener("keydown", keys);
    if (dirty) act(() => api(`projects/${P.id}/orbits/${oid}`, { action: "exclude", frames: [...out] }))();
  });
  show(1);
}

function mainView() {
  const quality = h("select", {}, h("option", { value: "standard" }), h("option", { value: "sharp" }), h("option", { value: "draft" })), seed = seedField();
  const steps = h("input", { type: "number", min: 4, max: 20, value: 8 }), prompt = h("textarea"), time = h("p", { class: "dim small num" });
  
  const paint = () => { const [w, x, f] = P.sizes[quality.value]; time.textContent = `About ${guess(`main-${w * x}-${+steps.value}${f === 124 ? "" : `-${f}`}`, 11.3 * (w * x * f / 124 / 778240) ** 1.17 * steps.value / 8 + 2.5)}, including the camera check.`; };
  quality.onchange = steps.oninput = paint;
  const start = h("button", { class: "primary", onclick: act(() => api(`projects/${P.id}/orbits`, { kind: "main", quality: quality.value, steps: +steps.value, seed: seed.value(), prompt: prompt.value })) }, "Generate main orbit");
  const block = h("p", { class: "note" }, "Approve the photo first. ", h("button", { class: "plain", onclick: () => go(P.id, "photo") }, "Go to the photo")), cards = h("div", { class: "cards" }), next = h("div", { class: "row", hidden: true }, h("button", { class: "primary", onclick: () => go(P.id, "extra") }, "Add extra orbits"), h("button", { onclick: () => go(P.id, "splat") }, "Go straight to the splat"));
  prompt.value = P.prompts[P.photo.remove_bg ? "grey" : "scene"];
  return {
    el: h("div", { class: "stack" }, h("p", { class: "dim" }, "One full turn around the person. Everything else is built from this video, so generate variations until the face, hands and back look right all the way round."),
      block, h("div", { class: "panel stack", style: "max-width:720px" }, h("label", { class: "field" }, h("span", {}, "Quality"), quality),
        h("details", {}, h("summary", {}, "More options"), h("div", { class: "stack" }, seed.el, h("label", { class: "field" }, h("span", {}, "Steps"), steps, h("span", { class: "dim small" }, "8 is what the speed-up model was made for.")),
          h("label", { class: "field" }, h("span", {}, "Instructions for the video model"), prompt))), h("div", { class: "row" }, start, time)), cards, next),
    update() {
      for (const o of quality.options) o.textContent = `${{ draft: "Draft, to check the pose quickly", standard: "Standard, 5 seconds", sharp: "Sharp, 3 seconds: larger but fewer frames" }[o.value]} (${P.sizes[o.value].slice(0, 2).join("×")}, ${P.sizes[o.value][2]} frames)`;
      paint();
      block.hidden = P.photo.approved; start.disabled = !P.photo.approved;
      const list = P.orbits.filter((o) => o.kind === "main");
      keyed(cards, list, orbitSig, orbitCard);
      next.hidden = !list.some((o) => o.verdict === "good" && o.camera);
    },
  };
}

/** Side view of the person with the camera heights around them; click the arc to add one. */
function angleDial(onpick) {
  const NS = "http://www.w3.org/2000/svg", s = (t, a, ...k) => { const e = document.createElementNS(NS, t); for (const x in a) e.setAttribute(x, a[x]); e.append(...k); return e; };
  const cx = 70, cy = 165, R = 250, pt = (a, r = R) => [cx + r * Math.cos(a * Math.PI / 180), cy - r * Math.sin(a * Math.PI / 180)];
  let low = -40, high = 55;
  const arc = (a, b, r) => `M${pt(a, r)} A${r} ${r} 0 0 ${b > a ? 0 : 1} ${pt(b, r)}`;
  const svg = s("svg", { viewBox: "0 -120 400 570", class: "angles", role: "img", "aria-label": "Camera heights around the person" }), marks = s("g", {});
  const whole = s("path", { stroke: "var(--line)", "stroke-width": 3, fill: "none" }), safe = s("path", { stroke: "var(--dim)", "stroke-width": 7, fill: "none", "stroke-linecap": "round" });
  svg.append(whole, safe,
    s("circle", { cx, cy: cy - 62, r: 17, fill: "var(--dim)" }), s("path", { d: `M${cx - 27} ${cy + 80} v-90 q0 -28 27 -28 q27 0 27 28 v90 z`, fill: "var(--dim)" }), marks);
  svg.onclick = (e) => {
    const p = new DOMPoint(e.clientX, e.clientY).matrixTransform(svg.getScreenCTM().inverse()), a = Math.round(Math.atan2(cy - p.y, p.x - cx) * 180 / Math.PI);
    if (a >= low && a <= high && a !== 0) onpick(a);
  };
  return { el: svg, range(lo, hi, good) {
    low = lo; high = hi;
    whole.setAttribute("d", arc(lo, hi, R)); safe.setAttribute("d", arc(...good, R));
  }, draw(have, wanted) {
    marks.replaceChildren(...[[0, "main"], ...have.map((a) => [a, "have"]), ...wanted.map((a) => [a, "want"])].map(([a, k]) => {
      const [x, y] = pt(a), [tx, ty] = pt(a, R + 20);
      return s("g", {}, s("line", { x1: cx + 34, y1: cy, x2: x, y2: y, stroke: k === "want" ? "var(--amber)" : "var(--line)", "stroke-dasharray": k === "want" ? "5 5" : "none" }),
        s("circle", { cx: x, cy: y, r: 8, fill: k === "want" ? "var(--amber)" : k === "have" ? "var(--good)" : "var(--text)" }), s("text", { x: tx, y: ty + 4 }, a ? deg(a) : "main"));
    }));
  } };
}

/** Queue everything at once: splat, new heights guided by it, a better splat, and so on. */
function roundsPanel(baseOf) {
  const SUGGESTED = ["30, -30", "60, -60"], rows = h("div", { class: "stack" }), time = h("p", { class: "dim small num" }), quality = guidedSizes();
  const train = h("select", {}, h("option", { value: 3000 }, "Quick look, 3,000 steps"), h("option", { value: 12000 }, "Standard, 12,000 steps"), h("option", { value: 30000 }, "Long, 30,000 steps"));
  train.value = 12000;
  const read = () => [...rows.querySelectorAll("input")].map((i) => i.value.replaceAll("−", "-").split(/[\s,;]+/).filter(Boolean).map(Number));
  const number = () => [...rows.children].forEach((e, i) => { e.querySelector("span").textContent = `Round ${i + 1}`; });
  const add = (v) => {
    const row = h("label", { class: "field" }, h("span", {}), h("div", { class: "row" }, h("input", { value: v, placeholder: "e.g. 30, -30", oninput: () => paint() }), h("button", { type: "button", class: "plain small", onclick: (e) => { e.preventDefault(); row.remove(); number(); paint(); } }, "Remove")));
    rows.append(row); number(); paint();
  };
  const more = h("button", { class: "plain small", onclick: () => add("") }, "Add a round");
  const start = h("button", { class: "primary", onclick: act(async () => {
    const rounds = read();
    if (rounds.some((x) => !x.length || x.some((a) => !(Math.abs(a) <= 80) || a === 0))) return toast("Give each round one or more angles between −80 and 80, other than 0.", true);
    await api(`projects/${P.id}/rounds`, { base: baseOf(), rounds, quality: quality.value, train_steps: +train.value });
    toast("All rounds are in the queue.");
  }) }, "Run all rounds");
  function paint() {
    const rounds = read(), [w, x, f] = P.guided_sizes[quality.value], one = P.timings[`guided-${w * x}-${f}-3`] ?? guidedGuess(w * x, f, 3) * 60;
    let n = 1, sum = 0;
    const splat = () => { sum += P.timings[`splat-${n}-${train.value}-false`] ?? splatGuess(n, train.value) * 60; };
    splat();
    for (const a of rounds) { sum += a.length * one; n += a.length; splat(); }
    more.disabled = rounds.length >= 4; start.disabled = !rounds.length || !baseOf();
    time.textContent = rounds.length ? `${plural(n - 1, "orbit")} and ${plural(rounds.length + 1, "splat")}, about ${mins(sum)}.` : "";
  }
  quality.onchange = train.onchange = () => paint();
  const el = h("details", { class: "panel" }, h("summary", {}, "Or run everything automatically"), h("div", { class: "stack", style: "max-width:720px" },
    h("p", { class: "dim small" }, "Trains a splat from the main orbit, films it from new heights to guide new orbits, trains a better splat with those, and repeats. Small climbs first and steep ones later work best, because each round can only build on what the last splat has seen. ±30°, then ±60° is a good start; the angles are yours to change."),
    rows, h("div", { class: "row" }, more), h("details", {}, h("summary", {}, "More options"), h("div", { class: "stack" }, h("label", { class: "field" }, h("span", {}, "Size of the orbits"), quality), h("label", { class: "field" }, h("span", {}, "Training length of each splat"), train))),
    h("p", { class: "dim small" }, "Nobody checks the orbits in between, so a bad one also harms the rounds after it. Look at the main orbit closely first. Every orbit and splat is kept, so you can reject one afterwards and train again."),
    h("div", { class: "row" }, start), time));
  SUGGESTED.forEach(add);
  return { el, paint() { labelGuided(quality); paint(); } };
}
const guidedGuess = (px, f, steps) => 4 + 1.6 * steps * px * f / (1032192 * 73);
const splatGuess = (n, steps) => 1.9 * n ** 1.5 + 0.5 * n + 2.8 * steps / 12000;
const guidedSizes = () => h("select", {}, h("option", { value: "sharp" }), h("option", { value: "long" }), h("option", { value: "draft" }));
function labelGuided(select) {
  for (const o of select.options) { const [w, x, f] = P.guided_sizes[o.value]; o.textContent = `${{ sharp: "Sharp, 3 seconds", long: "More views, 5 seconds", draft: "Draft, 3 seconds" }[o.value]} (${w}×${x}, ${f} frames)`; }
}

function extraView() {
  let wanted = [], last = "", lastGuides = "";
  const VIDEO = "video", base = h("select", {}), guide = h("select", {}), quality = h("select", {}, h("option", { value: "standard" }), h("option", { value: "draft" }), h("option", { value: "large" })), gquality = guidedSizes(), seed = seedField();
  const steps = h("select", {}, h("option", { value: 4 }, "4 steps, faster and usually just as good"), h("option", { value: 8 }, "8 steps, slower")), chips = h("div", { class: "row" }), time = h("p", { class: "dim small num" }), warn = h("p", { class: "note small", hidden: true });
  const free = h("select", {}, h("option", { value: 2 }, "Stay close to the splat"), h("option", { value: 3 }, "Balanced"), h("option", { value: 4 }, "Free, the splat only sets the camera"));
  free.value = 3;
  const guided = () => guide.value !== VIDEO, limits = () => guided() ? [-80, 80] : [-45, 60], ok = (a) => a >= limits()[0] && a <= limits()[1] && a !== 0;
  const add = (a) => { if (ok(a) && !wanted.includes(a) && wanted.length < 12) wanted.push(a); paint(); };
  const dial = angleDial(add), typed = h("input", { type: "number", min: -80, max: 80, placeholder: "e.g. 30", "aria-label": "Angle in degrees" });
  const addTyped = () => { const a = +typed.value; if (typed.value === "" || !ok(a)) return toast(`Give an angle between ${deg(limits()[0])} and ${deg(limits()[1])}, other than 0.`, true); add(a); typed.value = ""; };
  typed.onkeydown = (e) => { if (e.key === "Enter") addTyped(); };
  const start = (preview) => act(async () => {
    const how = guided() ? { guide: guide.value, quality: gquality.value, steps: +free.value } : { quality: quality.value, steps: +steps.value };
    await api(`projects/${P.id}/orbits`, { base: base.value, elevations: wanted, seed: seed.value(), preview, ...how }); wanted = [];
  });
  const go1 = h("button", { class: "primary", onclick: start(false) }), pre = h("button", { onclick: start(true) }), rounds = roundsPanel(() => base.value);
  const cards = h("div", { class: "cards" }), block = h("p", { class: "note" }, "You need a finished main orbit with a measured camera first. ", h("button", { class: "plain", onclick: () => go(P.id, "main") }, "Go to the main orbit"));
  const field = (label, input, note) => h("label", { class: "field" }, h("span", {}, label), input, note ? h("span", { class: "dim small" }, note) : "");
  const hint = h("div", { class: "row small" }), noSplat = h("p", { class: "note small" }, "Train a quick splat from the main orbit first and it can guide new orbits. They come out sharper and allow steeper angles. ", h("button", { class: "plain", onclick: () => go(P.id, "splat") }, "Go to the splat"));
  const stepsField = field("Speed", steps), freeField = field("How freely it redraws", free, "Balanced repairs the splat's holes and smears but keeps the person's shape."), sizeField = field("Size", quality), gsizeField = field("Size", gquality);
  const form = h("div", { class: "panel two" }, h("div", { class: "stack" }, dial.el), h("div", { class: "stack" }, field("Main orbit", base), field("Guided by", guide), noSplat,
    h("div", { class: "field" }, h("span", {}, "Camera heights to add"), h("p", { class: "dim small" }, "Click the arc or type an angle. Plus looks down from above, minus looks up from below. The thick part of the arc is the reliable range."),
      h("div", { class: "row" }, typed, h("button", { onclick: addTyped }, "Add")), hint, chips), warn, stepsField, gsizeField,
    h("details", {}, h("summary", {}, "More options"), h("div", { class: "stack" }, freeField, sizeField, seed.el)), h("div", { class: "row" }, go1, pre), time));
  /** The heights the guiding splat was trained on. */
  const seen = () => { const s = P.splats.find((x) => x.id === guide.value); return s ? s.orbits.map((id, i) => s.labels[i] === "main" ? 0 : parseFloat(s.labels[i].replace("−", "-"))) : [0]; };
  const reliable = () => { if (!guided()) return [-20, 30]; const a = seen(); return [Math.max(-75, Math.min(...a) - 35), Math.min(75, Math.max(...a) + 35)]; };
  /** A sensible next step up and down: 30 degrees beyond what the splat knows, as long as that is not overhead. */
  const suggestions = () => { if (!guided()) return [25, -15]; const a = seen(); return [Math.max(...a) + 30, Math.min(...a) - 30].map(Math.round).filter((x) => Math.abs(x) <= 65); };
  function paint() {
    const g = guided(), [lo, hi] = reliable();
    wanted = wanted.filter(ok);
    const have = P.orbits.filter((o) => o.kind === "extra" && o.base === base.value && !["failed", "preview"].includes(o.state) && o.verdict !== "bad").map((o) => o.elevation), n = wanted.length;
    dial.range(...limits(), [lo, hi]);
    dial.draw(have, wanted);
    stepsField.hidden = sizeField.hidden = g; freeField.hidden = gsizeField.hidden = !g;
    noSplat.hidden = guide.options.length > 1;
    const ideas = suggestions().filter((a) => !have.includes(a) && !wanted.includes(a));
    hint.replaceChildren(...ideas.length ? [h("span", { class: "dim" }, "Suggested next:"), ...ideas.map((a) => h("button", { class: "chip num", onclick: () => add(a) }, deg(a)))] : []);
    chips.replaceChildren(...wanted.map((a) => h("button", { class: "chip num on", "aria-label": `Remove ${deg(a)}`, onclick: () => { wanted = wanted.filter((x) => x !== a); paint(); } }, `${deg(a)} ×`)));
    go1.textContent = n > 1 ? `Generate ${n} orbits` : "Generate orbit"; pre.textContent = g ? "Preview the guide first" : n > 1 ? "Preview the angles first" : "Preview the angle first";
    go1.disabled = pre.disabled = !n || !base.value;
    const far = wanted.some((a) => a > hi || a < lo), large = !g && quality.value === "large";
    warn.hidden = !far && !large;
    warn.textContent = large ? "This size is untested on 8 GB graphics cards and may run out of memory." : g ? `This splat has only seen the person from ${seen().map(deg).join(", ")}. For steeper angles, add closer ones first and train a new splat with them.` : "Outside −20° to +30° much more has to be invented. Preview the angle first.";
    let each;
    if (g) { const [w, x, f] = P.guided_sizes[gquality.value]; each = P.timings[`guided-${w * x}-${f}-${free.value}`] ?? guidedGuess(w * x, f, free.value) * 60; }
    else { const [w, x] = P.extra_sizes[quality.value]; each = P.timings[`extra-${w * x}-${steps.value}`] ?? (7.5 + 2.98 * steps.value) * (w * x / 491520) ** 1.17 * 60; }
    time.textContent = n ? `About ${mins(each * n)}${n > 1 ? ` in total, ${mins(each)} each` : ""}. A preview takes about ${g ? guess("guided-preview", 0.6) : guess("preview", 1.5)}${n > 1 ? " each" : ""}.` : "";
    rounds.paint();
  }
  const fillGuides = () => {
    const ready = P.splats.filter((s) => s.state === "ready" && s.orbits.includes(base.value)), sig = JSON.stringify([base.value, ready.map((s) => [s.id, splatName(s)])]);
    if (sig === lastGuides) return;
    lastGuides = sig;
    const old = guide.value;
    guide.replaceChildren(...[...ready].reverse().map((s) => h("option", { value: s.id }, `${splatName(s)} (${s.labels.join(", ")})`)), h("option", { value: VIDEO }, "The main orbit's video"));
    guide.value = ready.some((s) => s.id === old) ? old : ready.at(-1)?.id ?? VIDEO;
  };
  base.onchange = () => { fillGuides(); paint(); };
  guide.onchange = quality.onchange = gquality.onchange = free.onchange = steps.onchange = paint;
  return {
    el: h("div", { class: "stack" }, h("p", { class: "dim" }, "More camera heights let you look at the person from above and below. Generate them, watch them, and mark the good ones; only those are suggested for the splat."), block, form, rounds.el, cards),
    update() {
      const mains = P.orbits.filter((o) => o.kind === "main" && o.state === "ready" && o.camera && o.verdict !== "bad"), sig = JSON.stringify(mains.map((o) => [o.id, orbitName(o), o.verdict]));
      if (sig !== last) {
        last = sig;
        const old = base.value;
        base.replaceChildren(...mains.map((o) => h("option", { value: o.id }, orbitName(o) + (o.verdict === "good" ? ", marked good" : ""))));
        base.value = mains.some((o) => o.id === old) ? old : (mains.find((o) => o.verdict === "good") || mains.at(-1))?.id ?? "";
      }
      for (const o of quality.options) o.textContent = `${{ draft: "Draft", standard: "Standard", large: "Large, experimental" }[o.value]} (${P.extra_sizes[o.value].join("×")})`;
      labelGuided(gquality);
      block.hidden = !!mains.length; form.hidden = rounds.el.hidden = !mains.length;
      if (mains.length) { fillGuides(); paint(); }
      keyed(cards, P.orbits.filter((o) => o.kind === "extra"), orbitSig, orbitCard);
    },
  };
}

// ---------- splat ----------
function splatView() {
  let picked = null, open = null, openId = null, lastList = "", busyOpening = false;
  const list = h("div", { class: "stack" }), start = h("button", { class: "primary" }), time = h("p", { class: "dim small num" }), none = h("p", { class: "note" }, "You need a finished main orbit whose frames are still on disk. ", h("button", { class: "plain", onclick: () => go(P.id, "main") }, "Go to the main orbit"));
  const steps = h("select", {}, h("option", { value: 3000 }, "Quick look, 3,000 steps"), h("option", { value: 12000 }, "Standard, 12,000 steps"), h("option", { value: 30000 }, "Long, 30,000 steps")), max = h("input", { type: "number", min: 10000, max: 3000000, step: 10000, value: 500000 });
  steps.value = 12000;
  const detail = h("select", {}, h("option", { value: "fine" }, "Fine, sharper and a larger file"), h("option", { value: "normal" }, "Normal, about a quarter of the size"));
  const edge = h("input", { type: "number", min: 0, max: 20, step: 0.1, value: 1 }), sh = h("select", {}, h("option", { value: 3 }, "Full, highlights follow the viewer"), h("option", { value: 1 }, "Low"), h("option", { value: 0 }, "None, smallest file")), tidy = h("input", { type: "checkbox", checked: true });
  const usable = () => P.orbits.filter((o) => o.state === "ready" && !o.frames_deleted);
  const chosen = () => usable().filter((o) => picked.has(o.id));
  start.onclick = act(async () => { await api(`projects/${P.id}/splats`, { orbits: chosen().map((o) => o.id), steps: +steps.value, max_splats: +max.value, edge_weight: +edge.value, detail: detail.value, sh_degree: +sh.value, tidy: tidy.checked }); toast("Added to the queue."); });
  const paint = () => {
    const c = chosen(), mains = c.filter((o) => o.kind === "main"), n = c.length;
    start.disabled = mains.length !== 1; start.textContent = `Train splat from ${plural(n, "orbit")}`;
    time.textContent = mains.length !== 1 ? "Tick exactly one main orbit." : `About ${guess(`splat-${n}-${steps.value}-false`, 1.9 * n ** 1.5 + 0.5 * n + 2.8 * steps.value / 12000)}. Retraining the same frames is quicker, because the camera positions are reused.`;
  };
  steps.onchange = paint;
  const box = h("div", { id: "viewer" }), bg = h("select", { "aria-label": "Background", onchange: () => open?.background(bg.value) }, [["#808080", "Grey background"], ["#ffffff", "White background"], ["#000000", "Black background"]].map(([v, t]) => h("option", { value: v }, t)));
  const spin = h("button", { "aria-pressed": "false", onclick: () => { const on = spin.classList.toggle("on"); spin.setAttribute("aria-pressed", on); open?.spin(on); } }, "Turn slowly"), title = h("h2", {});
  const stage = h("section", { class: "stack", hidden: true }, h("div", { class: "row", style: "justify-content:space-between" }, title, h("div", { class: "row" }, bg, spin, h("button", { onclick: () => open?.reset() }, "Back to the photo's view"), h("button", { onclick: () => { if (document.fullscreenElement) document.exitFullscreen(); else box.requestFullscreen(); } }, "Full screen"), h("button", { class: "plain", onclick: () => shut() }, "Close"))), box,
    h("p", { class: "dim small" }, "Drag to turn, scroll to zoom, right-drag to move."));
  const shut = () => { open?.close(); open = null; openId = null; stage.hidden = true; box.replaceChildren(); };
  const show = async (s) => {
    if (busyOpening) return;
    busyOpening = true;
    shut(); stage.hidden = false; openId = s.id; title.textContent = splatName(s);
    spin.classList.remove("on"); spin.setAttribute("aria-pressed", "false");
    const msg = h("p", {}, "Loading the splat");
    box.append(msg);
    stage.scrollIntoView({ behavior: "smooth", block: "start" });
    try {
      const got = await (await import("/web/viewer.js")).openSplat(box, `/api/projects/${P.id}/splats/${s.id}/splat.ply`, s.view, bg.value);
      if (openId === s.id && box.isConnected) { open = got; msg.remove(); } else got.close();
    } catch (e) { msg.textContent = `The splat could not be shown: ${e.message}`; }
    busyOpening = false;
  };
  const card = (s) => {
    const parts = [], unplaced = s.placed ? s.orbits.filter((o) => s.placed[o] < s.used[o] * 0.95) : [];
    const del = h("button", { class: "plain", onclick: act(async () => { if (await confirmBox(`Delete ${splatName(s)}?`, "The splat file is removed from disk. The orbits stay, so you can train it again.", "Delete")) { if (openId === s.id) shut(); await api(`projects/${P.id}/splats/${s.id}`, undefined, "DELETE"); } }) }, "Delete");
    if (s.state === "ready") {
      parts.push(h("p", { class: "small dim num" }, `${s.count.toLocaleString()} splats, ${s.steps.toLocaleString()} steps${s.psnr ? `, match with unseen frames ${s.psnr} dB` : ""}, took ${mins(s.made_in)}`));
      if (Object.keys(s.heights || {}).length > 1) parts.push(h("p", { class: "small dim num" }, `Measured camera heights: ${s.orbits.filter((o) => o in s.heights).map((o) => deg(s.heights[o])).join(", ")}`));
      if (unplaced.length) parts.push(h("p", { class: "small bad" }, `Not all frames could be positioned: ${unplaced.map((o) => `${s.labels[s.orbits.indexOf(o)]} ${s.placed[o]} of ${s.used[o]}`).join(", ")}. That orbit probably doesn't match the main one.`));
      parts.push(h("div", { class: "row" }, h("button", { class: "primary", onclick: () => show(s) }, "View in 3D"), h("a", { class: "button", href: `/api/projects/${P.id}/splats/${s.id}/${P.id}.ply?download` }, "Download .ply"), del));
    } else if (s.state === "failed") parts.push(h("p", { class: "small bad" }, s.error), h("div", { class: "row" }, del));
    else parts.push(h("p", { class: "small dim" }, jobFor(s.id)?.state === "running" ? "Training. Progress is in the queue on the left." : "Waiting in the queue."));
    return h("article", { class: "panel stack" }, h("div", {}, h("h3", {}, splatName(s)), h("p", { class: "small dim" }, `${s.labels.join(", ")} · ${when(s.created)}`)), parts);
  };
  const cards = h("div", { class: "cards", style: "grid-template-columns:repeat(auto-fill,minmax(330px,1fr))" });
  const form = h("div", { class: "panel two" }, h("div", { class: "stack" }, h("h2", {}, "Orbits to use"), list), h("div", { class: "stack" }, h("label", { class: "field" }, h("span", {}, "Training length"), steps),
    h("label", { class: "check" }, tidy, h("span", {}, "Delete working files afterwards", h("br"), h("span", { class: "dim small" }, "Saves a few hundred MB per splat. The orbits and the splat are kept."))),
    h("details", {}, h("summary", {}, "More options"), h("div", { class: "stack" }, h("label", { class: "field" }, h("span", {}, "Detail"), detail), h("label", { class: "field" }, h("span", {}, "Most splats allowed"), max), h("label", { class: "field" }, h("span", {}, "Outline strictness"), edge, h("span", { class: "dim small" }, "Higher removes more of the dark fringe around the person. Too high eats into fine hair.")), h("label", { class: "field" }, h("span", {}, "Reflections"), sh))), h("div", { class: "row" }, start), time));
  return {
    el: h("div", { class: "stack" }, none, form, cards, stage),
    close: shut,
    update() {
      const u = usable();
      if (!picked) { // start with the approved orbits of the best main orbit
        const mains = u.filter((o) => o.kind === "main"), m = mains.find((o) => o.verdict === "good") || mains.at(-1);
        picked = new Set(m ? [m.id, ...u.filter((o) => o.base === m.id && o.verdict === "good").map((o) => o.id)] : []);
      }
      none.hidden = u.some((o) => o.kind === "main"); form.hidden = !none.hidden;
      const sig = JSON.stringify(u.map((o) => [o.id, o.verdict, o.excluded, orbitName(o)]));
      if (sig !== lastList) {
        lastList = sig;
        list.replaceChildren(...u.map((o) => {
          const c = h("input", { type: "checkbox", checked: picked.has(o.id), onchange: () => { c.checked ? picked.add(o.id) : picked.delete(o.id); paint(); } });
          const notes = [o.verdict === "good" ? "marked good" : o.verdict === "bad" ? "rejected" : "not checked yet", o.kind === "extra" && P.orbits.filter((x) => x.kind === "main").length > 1 ? `from ${orbitName(P.orbits.find((x) => x.id === o.base)).toLowerCase()}` : "", o.excluded?.length ? `${plural(o.excluded.length, "frame")} left out` : ""].filter(Boolean);
          return h("label", { class: "check" }, c, h("span", {}, orbitName(o), h("br"), h("span", { class: "dim small" }, notes.join(", "))));
        }));
      }
      paint();
      keyed(cards, [...P.splats].reverse(), (s) => [s, P.splats.indexOf(s), jobFor(s.id)?.state], card);
    },
  };
}

// ---------- files ----------
function filesView() {
  const KIND = { splat: ["Splat", "The result. Keep this."], work: ["Working files of a splat", "Only needed while training. Safe to delete."], frames: ["Frames", "Needed to train new splats with this orbit."], video: ["Video", "Needed to watch the orbit, and to make extra orbits from a main one."] };
  const picked = new Set(), table = h("table"), total = h("p", { class: "num" }, "Measuring the files"), folder = h("span", { class: "dim small", style: "overflow-wrap:anywhere" }), del = h("button", { disabled: true }, "Delete selected");
  let F = null, last = "", loading = false;
  const nameOf = (g) => {
    if (g.kind === "splat" || g.kind === "work") return `Splat ${P.splats.findIndex((s) => s.id === g.item) + 1}`;
    const o = P.orbits.find((x) => x.id === g.item);
    return o ? orbitName(o) : g.item;
  };
  const load = async () => {
    if (loading) return;
    loading = true;
    try { const f = await api(`projects/${P.id}/files`); F = f; if (P) paint(); } catch (e) { toast(e.message, true); }
    loading = false;
  };
  const remove = async (ids, title, text) => {
    if (!ids.length) return toast("There is nothing to delete.");
    if (!await confirmBox(title, text, "Delete")) return;
    const r = await api(`projects/${P.id}/files/delete`, { ids });
    picked.clear();
    toast(`${bytes(r.freed)} freed.`);
    await load();
  };
  const paint = () => {
    for (const id of [...picked]) if (!F.groups.some((g) => g.id === id)) picked.delete(id);
    const sum = F.groups.filter((g) => picked.has(g.id)).reduce((a, g) => a + g.bytes, 0);
    total.textContent = `This project uses ${bytes(F.total)}, of which ${bytes(F.photo)} is the photo and cut-out.`;
    folder.textContent = F.folder;
    del.textContent = picked.size ? `Delete selected (${bytes(sum)})` : "Delete selected"; del.disabled = !picked.size;
    const rows = F.groups.map((g) => {
      const c = h("input", { type: "checkbox", checked: picked.has(g.id), "aria-label": `Select ${nameOf(g)} ${KIND[g.kind][0]}`, onchange: () => { c.checked ? picked.add(g.id) : picked.delete(g.id); paint(); } });
      return h("tr", {}, h("td", {}, c), h("td", {}, nameOf(g)), h("td", {}, KIND[g.kind][0], h("br"), h("span", { class: "dim small" }, KIND[g.kind][1])), h("td", { class: "num" }, bytes(g.bytes)));
    });
    table.replaceChildren(h("thead", {}, h("tr", {}, h("th"), h("th", {}, "Item"), h("th", {}, "What it is"), h("th", { class: "num" }, "Size"))), h("tbody", {}, rows.length ? rows : h("tr", {}, h("td", { colSpan: 4 }, "Nothing has been generated yet."))));
  };
  del.onclick = act(() => { const s = F.groups.filter((g) => picked.has(g.id)); return remove(s.map((g) => g.id), "Delete the selected files?", s.map((g) => `${nameOf(g)}: ${KIND[g.kind][0].toLowerCase()}`).join("; ") + ". This can't be undone."); });
  const ofKind = (...k) => (F?.groups || []).filter((g) => k.includes(g.kind)).map((g) => g.id);
  return {
    el: h("div", { class: "stack" }, h("div", { class: "row" }, h("button", { onclick: act(() => api(`projects/${P.id}/open`, {})) }, "Open project folder"), folder), total, h("div", { class: "row" },
      h("button", { onclick: act(() => remove(ofKind("work"), "Delete the working files?", "Splats and orbits stay. Nothing you can see in this interface is lost.")) }, "Delete working files"),
      h("button", { onclick: act(() => remove(ofKind("work", "frames"), "Keep videos and splats only?", "The orbit frames are deleted. You can still watch the orbits, but not use them in new splats.")) }, "Keep videos and splats"),
      h("button", { onclick: act(async () => {
        if (!P.splats.some((s) => s.state === "ready")) return toast("There is no finished splat yet, so nothing would be left.", true);
        await remove(ofKind("work", "frames", "video"), "Keep only the splats?", "Every orbit video and frame is deleted. The splats and your photo stay. To add orbits later you would have to start again from the photo.");
      }) }, "Keep only the splats"), del), table,
      h("div", { style: "margin-top:24px" }, h("button", { class: "plain bad", onclick: act(() => deleteProject(P)) }, "Delete this project"))),
    update() { const sig = JSON.stringify([P.orbits, P.splats]); if (sig !== last) { last = sig; load(); } },
  };
}

const VIEWS = { photo: photoView, main: mainView, extra: extraView, splat: splatView, files: filesView };
refresh();
