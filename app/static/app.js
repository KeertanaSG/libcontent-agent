// Library sweep client: get ready -> live sweep (or upload) -> packet.
// Media (live): 640 px JPEG once a second + 16 kHz mic audio over the websocket (what the voice agent sees and hears),
// and full-resolution keyframes (~3/s, max 2560 px) over HTTP for the offline pipeline, stamped in the server clock.
// Finish is definitive: camera, mic and uploads stop at once, then the server builds the packet.

const $ = (s) => document.querySelector(s);
const video = $("#video");
const S = {                                         // all mutable client state in one place
  ws: null, sid: null, token: null, stream: null, ctx: null, offset: 0, frames: 0, startedAt: 0,
  filming: false, micOn: false, muted: false, finished: false, roomTurn: false, roomTurnDone: false,
  shelves: [], current: null, missing: [], skipped: new Set(), inventory: { shelves: {}, items: [] },
  agentTurn: "", userTurn: "", talk: [], intervals: [], wakeLock: null, micLevel: 0,
  stage: {}, pkStart: 0, pkTimer: null, poll: null, blurHist: [],
};
let nextPlay = 0, sources = [], micBuf = [], lastQ = { blur: 0, glare: 0, motion: 0 }, prevGray = null;
const tiny = Object.assign(document.createElement("canvas"), { width: 160, height: 90 });
const mid = document.createElement("canvas"), big = document.createElement("canvas");

const b64 = (buf) => { let s = ""; const b = new Uint8Array(buf); for (let i = 0; i < b.length; i += 0x8000) s += String.fromCharCode(...b.subarray(i, i + 0x8000)); return btoa(s); };
const unb64 = (s) => Uint8Array.from(atob(s), (c) => c.charCodeAt(0)).buffer;
const serverMs = () => Math.round(performance.now() + S.offset);
const send = (m) => S.ws && S.ws.readyState === 1 && S.ws.send(JSON.stringify(m));
const show = (id) => document.querySelectorAll(".screen").forEach((s) => s.classList.toggle("active", s.id === id));
const openSheet = (id) => $(id).classList.add("open");
const closeSheets = () => document.querySelectorAll(".sheet-wrap").forEach((s) => s.classList.remove("open"));
const esc = (t) => String(t ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const icon = (n, cls = "i") => `<svg class="${cls}"><use href="#i-${n}"/></svg>`;
const money = (v, cur) => { try { return new Intl.NumberFormat(cur === "INR" ? "en-IN" : "en-US", { style: "currency", currency: cur || "INR", maximumFractionDigits: 0 }).format(v || 0); } catch { return `${cur} ${Math.round(v || 0)}`; } };
const fmtSize = (n) => n > 1e6 ? `${(n / 1e6).toFixed(1)} MB` : `${Math.max(1, Math.round(n / 1e3))} KB`;
const CAT_ICON = { seating: "chair", furniture: "chair", table: "box", lamp: "lamp", art: "image", shelving: "list" };

// ================================================================== 1. get ready
async function getMedia() {
  if (S.stream) return S.stream;
  try {
    S.stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: "environment" }, width: { ideal: 3840 }, height: { ideal: 2160 } },
      audio: { echoCancellation: true, noiseSuppression: true, channelCount: 1 },
    });
  } catch (e) {
    $("#ckCam").classList.add("fail"); $("#ckMic").classList.add("fail");
    const err = $("#startErr"); err.style.display = "block";
    err.textContent = "Camera or microphone is blocked. Allow both in your browser's site settings and try again.";
    throw e;
  }
  const pv = $("#previewVideo"); pv.srcObject = S.stream; await pv.play().catch(() => {});
  $("#previewEmpty").classList.add("hidden"); $("#previewGuide").classList.remove("hidden");
  const vt = S.stream.getVideoTracks()[0], st = vt && vt.getSettings ? vt.getSettings() : {};
  $("#ckCam").classList.add("done"); $("#ckCam").classList.remove("fail");
  if (st.width) $("#ckCamSub").textContent = `${st.width} × ${st.height}${st.facingMode === "environment" ? " · rear camera" : ""}`;
  $("#ckMic").classList.toggle("done", S.stream.getAudioTracks().length > 0);
  $("#startErr").style.display = "none";
  return S.stream;
}
$("#enableBtn").onclick = () => getMedia().catch(() => {});
$("#markerBox").onchange = (e) => $("#ckMarker").classList.toggle("done", e.target.checked);
$("#printLink").onclick = (e) => e.stopPropagation();

$("#startBtn").onclick = async () => {
  const btn = $("#startBtn");
  btn.disabled = true; btn.innerHTML = "Starting…";
  // Phone orientation for the room turn (measures how far the camera turned, even over blank walls). iOS asks for
  // permission and only inside a tap, so request it first; if refused, the room falls back to image matching.
  try { if (typeof DeviceOrientationEvent?.requestPermission === "function") await DeviceOrientationEvent.requestPermission(); } catch {}
  window.addEventListener("deviceorientation", (e) => {
    if (e.alpha != null && e.beta != null && e.gamma != null) S.orient = { a: e.alpha, b: e.beta, g: e.gamma };
  });
  try { await getMedia(); } catch { btn.disabled = false; btn.innerHTML = `${icon("mic")}Start live sweep`; return; }
  S.ctx = new AudioContext();                                   // created inside the tap (iOS)
  const r = await fetch("/api/sweeps", { method: "POST" });
  ({ sweep_id: S.sid, token: S.token } = await r.json());
  video.srcObject = S.stream; await video.play().catch(() => {});
  await startMic();
  S.ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws/live/${S.sid}?token=${S.token}`);
  S.ws.onmessage = (e) => onMessage(JSON.parse(e.data));
  S.ws.onclose = () => { if (!S.finished) toast("Connection lost. Tap Finish to build the packet from what was captured."); };
  show("sweep");
  S.filming = S.micOn = true; S.startedAt = Date.now();
  try { S.wakeLock = await navigator.wakeLock?.request("screen"); } catch {}
  S.intervals = [setInterval(tick, 500), setInterval(sendLowRes, 1000), setInterval(measureQuality, 500), setInterval(flushMic, 100)];
  uploadLoop(); requestAnimationFrame(animateOrb); renderStrip(); renderInventory();
};

// ================================================================== 2. sweep: controls
document.querySelectorAll("[data-close]").forEach((b) => (b.onclick = closeSheets));
document.querySelectorAll(".sheet-wrap").forEach((w) => w.addEventListener("click", (e) => { if (e.target === w) closeSheets(); }));
$("#invOpen").onclick = () => { renderInventory(); openSheet("#invSheet"); };
document.querySelectorAll(".tabs button").forEach((b) => (b.onclick = () => {
  document.querySelectorAll(".tabs button").forEach((x) => x.classList.toggle("on", x === b));
  ["books", "items", "talk"].forEach((t) => $(`#pane${t[0].toUpperCase() + t.slice(1)}`).classList.toggle("hidden", t !== b.dataset.tab));
}));
$("#muteBtn").onclick = () => {
  S.muted = !S.muted;
  $("#muteBtn").classList.toggle("off", S.muted);
  $("#muteBtn").innerHTML = icon(S.muted ? "micoff" : "mic");
  $("#muteBtn").setAttribute("aria-label", S.muted ? "Unmute microphone" : "Mute microphone");
  if (S.muted) micBuf = [];
};
$("#finishBtn").onclick = () => {
  if (S.finished) return;
  const warn = [];
  if (!S.roomTurnDone) warn.push("You haven't done the room turn, so room size won't be measured.");
  if (S.missing.length) warn.push(`Shelves not filmed: ${S.missing.join(", ")}.`);
  $("#finishWarn").classList.toggle("on", warn.length > 0);
  $("#finishWarnText").textContent = warn.join(" ") + (warn.length ? " They'll be listed for the adjuster." : "");
  openSheet("#finishSheet");
};
$("#confirmFinish").onclick = () => finishSweep("button");

function finishSweep(source) {
  if (S.finished) return;
  S.finished = true; S.filming = false; S.micOn = false;
  closeSheets();
  S.intervals.forEach(clearInterval);
  S.stream && S.stream.getTracks().forEach((t) => t.stop());     // camera light off, mic off
  micBuf = []; S.wakeLock?.release?.().catch(() => {});
  send({ type: "finish", source });
  startPacketScreen();
}

function tick() {
  const s = Math.floor((Date.now() - S.startedAt) / 1000);
  $("#timer").textContent = `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
  $("#ringFg").style.strokeDashoffset = String(50.3 * (1 - Math.min(1, s / 180)));
  $("#ringFg").style.stroke = s > 180 ? "var(--warn)" : "#fff";
}

// ================================================================== audio
async function startMic() {
  const src = `class Rec extends AudioWorkletProcessor { process(i) { const c = i[0][0]; if (c) this.port.postMessage(c.slice(0)); return true; } }
               registerProcessor("rec", Rec);`;
  await S.ctx.audioWorklet.addModule(URL.createObjectURL(new Blob([src], { type: "application/javascript" })));
  const node = new AudioWorkletNode(S.ctx, "rec");
  node.port.onmessage = (e) => { if (S.micOn && !S.muted) micBuf.push(e.data); };
  const mute = S.ctx.createGain(); mute.gain.value = 0;
  S.ctx.createMediaStreamSource(S.stream).connect(node); node.connect(mute).connect(S.ctx.destination); // keeps iOS processing
}
function flushMic() {
  if (!micBuf.length || !S.micOn) return;
  const n = micBuf.reduce((a, b) => a + b.length, 0), all = new Float32Array(n);
  let o = 0, sq = 0; for (const b of micBuf) { all.set(b, o); o += b.length; } micBuf = [];
  const ratio = S.ctx.sampleRate / 16000, out = new Int16Array(Math.floor(n / ratio));
  for (let i = 0; i < out.length; i++) {                         // average-and-decimate to 16 kHz PCM16
    let s = 0, c = 0; for (let j = Math.floor(i * ratio); j < Math.floor((i + 1) * ratio) && j < n; j++) { s += all[j]; c++; }
    const v = Math.max(-1, Math.min(1, s / (c || 1))); out[i] = v * 0x7fff; sq += v * v;
  }
  S.micLevel = Math.sqrt(sq / Math.max(1, out.length));
  send({ type: "audio", data: b64(out.buffer) });
}
function playPcm(buf) {                                          // agent voice: 24 kHz PCM16
  const pcm = new Int16Array(buf), ab = S.ctx.createBuffer(1, pcm.length, 24000), ch = ab.getChannelData(0);
  for (let i = 0; i < pcm.length; i++) ch[i] = pcm[i] / 0x8000;
  const s = S.ctx.createBufferSource(); s.buffer = ab; s.connect(S.ctx.destination);
  nextPlay = Math.max(nextPlay, S.ctx.currentTime + 0.03); s.start(nextPlay); nextPlay += ab.duration;
  sources.push(s); s.onended = () => (sources = sources.filter((x) => x !== s));
}
function stopPlayback() { sources.forEach((s) => { try { s.stop(); } catch {} }); sources = []; nextPlay = 0; }
function animateOrb() {
  const speaking = sources.length > 0, orb = $("#orb");
  orb.classList.toggle("speaking", speaking);
  const listening = !speaking && S.micOn && !S.muted;
  orb.style.transform = listening ? `scale(${1 + Math.min(0.35, S.micLevel * 4)})` : "scale(1)";
  $("#orbState").textContent = S.finished ? "preparing packet" : speaking ? "speaking" : S.muted ? "muted" : "listening";
  if (!S.finished || speaking) requestAnimationFrame(animateOrb);
}

// ================================================================== video + capture quality
function sendLowRes() {
  if (!S.filming || !video.videoWidth) return;
  mid.width = 640; mid.height = Math.round(640 * video.videoHeight / video.videoWidth);
  mid.getContext("2d").drawImage(video, 0, 0, mid.width, mid.height);
  send({ type: "video", data: mid.toDataURL("image/jpeg", 0.6).split(",")[1] });
}
function measureQuality() {                                      // same metrics the server's capture monitor reasons about
  if (!S.filming || !video.videoWidth) return;
  const g = tiny.getContext("2d", { willReadFrequently: true }); g.drawImage(video, 0, 0, 160, 90);
  const d = g.getImageData(0, 0, 160, 90).data, gray = new Float32Array(160 * 90);
  let glare = 0; for (let i = 0; i < gray.length; i++) { gray[i] = 0.299 * d[4 * i] + 0.587 * d[4 * i + 1] + 0.114 * d[4 * i + 2]; if (gray[i] >= 250) glare++; }
  let sum = 0, sq = 0, cnt = 0, motion = 0;
  for (let y = 1; y < 89; y++) for (let x = 1; x < 159; x++) {
    const i = y * 160 + x, l = 4 * gray[i] - gray[i - 1] - gray[i + 1] - gray[i - 160] - gray[i + 160]; sum += l; sq += l * l; cnt++;
  }
  if (prevGray) { for (let i = 0; i < gray.length; i++) motion += Math.abs(gray[i] - prevGray[i]); motion /= gray.length; }
  prevGray = gray;
  lastQ = { blur: sq / cnt - (sum / cnt) ** 2, glare: (100 * glare) / gray.length, motion };
  send({ type: "quality", ...lastQ });
  // pan meter: green < 20, amber < 35, red beyond (the server warns above 35)
  const fill = $("#speedFill"); fill.style.height = `${Math.min(100, (motion / 50) * 100)}%`;
  fill.style.background = motion < 20 ? "var(--ok)" : motion < 35 ? "var(--warn)" : "var(--bad)";
  S.blurHist.push(lastQ.blur); if (S.blurHist.length > 40) S.blurHist.shift();
  const sorted = [...S.blurHist].sort((a, b) => a - b), med = sorted[Math.floor(sorted.length / 2)] || 1;
  $("#sharpDot").style.background = lastQ.glare > 8 ? "var(--warn)" : lastQ.blur < 0.45 * med ? "var(--bad)" : "var(--ok)";
}
async function uploadLoop() {                                    // one upload in flight; aim for ~3 frames/s
  while (S.filming) {
    const t = performance.now();
    if (video.videoWidth) {
      const scale = Math.min(1, 2560 / video.videoWidth);
      big.width = Math.round(video.videoWidth * scale); big.height = Math.round(video.videoHeight * scale);
      big.getContext("2d").drawImage(video, 0, 0, big.width, big.height);
      const orient = S.orient && { ...S.orient, s: screen.orientation?.angle ?? window.orientation ?? 0 };  // at capture time
      const blob = await new Promise((r) => big.toBlob(r, "image/jpeg", 0.88));
      if (!S.filming) break;                                     // finish tapped while encoding: do not upload
      const fd = new FormData();
      fd.append("frame", blob, "f.jpg"); fd.append("ms", String(serverMs()));
      fd.append("blur", String(lastQ.blur)); fd.append("glare", String(lastQ.glare)); fd.append("motion", String(lastQ.motion));
      if (orient) fd.append("orient", JSON.stringify(orient));
      try { await fetch(`/api/frames/${S.sid}`, { method: "POST", body: fd, headers: { "x-token": S.token } }); S.frames++; $("#framesN").textContent = S.frames; }
      catch { toast("A photo failed to upload; continuing."); }
    }
    await new Promise((r) => setTimeout(r, Math.max(0, 333 - (performance.now() - t))));
  }
}

// ================================================================== HUD rendering
let toastTimer;
function toast(text) {
  $("#toastText").textContent = text; $("#toast").classList.add("show");
  navigator.vibrate?.(60);
  clearTimeout(toastTimer); toastTimer = setTimeout(() => $("#toast").classList.remove("show"), 6000);
}
function setPhase() {
  const p = $("#phasePill");
  p.classList.toggle("room", S.roomTurn);
  p.textContent = S.roomTurn ? "Room turn: turn slowly, then tilt up" : S.current ? `Filming shelf ${S.current}` : S.shelves.length ? "Between shelves" : "Getting ready";
  $("#panCue").classList.toggle("on", !!S.current && !S.roomTurn);
  $("#camGuide").style.opacity = S.roomTurn ? "0" : "1";
}
function renderStrip() {
  const labels = [...new Set([...S.shelves, ...S.missing])];
  const order = labels.sort((a, b) => a.localeCompare(b, undefined, { numeric: true }));
  $("#strip").innerHTML = order.map((l) => {
    const cls = S.skipped.has(l) ? "skip" : l === S.current ? "cur" : S.missing.includes(l) ? "miss" : "done";
    return `<span class="sh ${cls}">${cls === "done" ? icon("check") : cls === "miss" ? icon("alert") : ""}${esc(l)}</span>`;
  }).join("");
  setPhase();
}
function bump(el, value) { if (el.textContent !== String(value)) { el.textContent = value; el.classList.remove("bump"); void el.offsetWidth; el.classList.add("bump"); } }
function renderInventory() {
  const inv = S.inventory, entries = Object.entries(inv.shelves);
  const books = entries.reduce((a, [, s]) => a + (s.skipped ? 0 : s.count || 0), 0);
  bump($("#bookN"), books); bump($("#itemN"), inv.items.length);
  $("#invBadge").textContent = books; $("#invBadge").classList.toggle("hidden", !books);
  const maxCount = Math.max(1, ...entries.map(([, s]) => s.count || 0));
  const booksHtml = entries.length ? entries.map(([label, s]) => {
    const state = s.skipped ? `<span class="state skip">Not yours</span>` : label === S.current ? `<span class="state cur">Filming</span>` : "";
    const readable = s.count ? Math.max(0, s.count - (s.unreadable || 0)) : 0;
    return `<div class="shelfrow"><div class="top"><span class="lab">Shelf ${esc(label)}</span>${state}
      <span class="meta">${s.skipped ? "—" : `~${s.count || 0} books${s.count ? ` · ${readable} readable` : ""}`}</span></div>
      ${s.skipped ? "" : `<div class="prog"><i style="width:${Math.round(100 * (s.count || 0) / maxCount)}%"></i></div>`}
      <div class="titles">${(s.titles || []).slice(0, 10).map((t) => `<span>${esc(t)}</span>`).join("")}</div></div>`;
  }).join("") : `<div class="empty">Shelves appear here as the assistant names them.</div>`;
  const itemsHtml = inv.items.length ? inv.items.map((i) =>
    `<div class="itemrow"><span class="ic">${icon(CAT_ICON[i.category] || "box")}</span><div><div>${esc(i.description)}</div><div class="cat">${esc(i.category)}</div></div></div>`).join("")
    : `<div class="empty">Lamps, chairs, pictures and other items appear here when the assistant spots them.</div>`;
  $("#paneBooks").innerHTML = booksHtml; $("#paneItems").innerHTML = itemsHtml;
  $("#side").innerHTML = `<div class="section">Shelves</div>${booksHtml}<div class="section">Other items</div>${itemsHtml}`;
  $("#paneTalk").innerHTML = S.talk.length ? S.talk.slice().reverse().map((m) =>
    `<div class="msg ${m.who}"><div class="w">${m.who === "agent" ? "Assistant" : "You"}</div>${esc(m.text)}</div>`).join("")
    : `<div class="empty">The conversation appears here.</div>`;
}

// ================================================================== 3. packet
const STAGES = [["keyframes", "Sorting photos by shelf"], ["shelves", "Stitching each shelf"], ["spines", "Reading spines"],
  ["identify", "Matching books to catalogues"], ["measure", "Measuring spines"], ["price", "Finding prices"],
  ["items", "Listing other items"], ["room", "Measuring the room"], ["assemble", "Adding up totals"], ["report", "Writing the report"]];
function startPacketScreen() {
  show("packet");
  S.pkStart = Date.now();
  S.pkTimer = setInterval(() => ($("#pkTime").textContent = `${Math.round((Date.now() - S.pkStart) / 1000)} s`), 500);
  renderStages();
}
function renderStages() {
  let done = 0, running = null;
  $("#stages").innerHTML = STAGES.map(([k, label]) => {
    const st = S.stage[k] || {};
    if (st.status === "done" || st.status === "error") done++;
    if (st.status === "running" && !running) running = label;
    const ic = st.status === "done" ? icon("check") : st.status === "error" ? icon("x") : "";
    return `<li class="${st.status || ""}"><span class="st">${ic}</span><div>${label}${st.error ? `<div class="err-sub">${esc(st.error)}</div>` : ""}</div></li>`;
  }).join("");
  $("#overallBar").style.width = `${Math.round((100 * done) / STAGES.length)}%`;
  $("#pkStep").textContent = running ? `${running}…` : done ? `${done} of ${STAGES.length} steps done` : "Starting…";
  $("#stepsSummary").textContent = `Steps (${done}/${STAGES.length})`;
}
function showResults(m) {
  clearInterval(S.pkTimer); clearInterval(S.poll);
  const t = m.totals || {}, cur = m.currency || "INR", room = m.room || {};
  $("#pkEyebrow").textContent = "Claim packet ready";
  $("#pkTitle").textContent = `Built in ${Math.round(m.seconds)} seconds`;
  $("#overallBar").style.width = "100%"; $("#pkStep").textContent = "All steps done";
  $("#pkTime").textContent = `${Math.round(m.seconds)} s`;
  const idPct = t.book_count ? Math.round((100 * (t.books_identified || 0)) / t.book_count) : 0;
  $("#cards").innerHTML = `
    <div class="card"><div class="k">${icon("book")}Books found</div><div class="v">${t.book_count ?? 0}</div>
      <div class="d">${t.books_identified ?? 0} identified (${idPct}%) · ${t.books_needs_appraisal ?? 0} for appraisal</div></div>
    <div class="card"><div class="k">${icon("list")}Shelf run</div><div class="v">${(t.shelf_run_m ?? 0).toFixed(1)} m</div>
      <div class="d">${t.books_unidentified ?? 0} books not identified</div></div>
    <div class="card"><div class="k">${icon("coins")}Books, replacement</div><div class="v">${money(t.books_replacement_cost, cur)}</div><div class="d">new, from priced books</div></div>
    <div class="card"><div class="k">${icon("coins")}Books, used value</div><div class="v">${money(t.books_used_value, cur)}</div><div class="d">condition assumed: good</div></div>
    <div class="card wide"><div class="k">${icon("box")}Other items (${m.items ?? 0})</div>
      <div class="v">${money(t.items_replacement_cost_low, cur)} – ${money(t.items_replacement_cost_high, cur)}</div><div class="d">replacement range from sourced listings</div></div>
    <div class="card ${room.floor_area_m2 ? "" : "warn"}"><div class="k">${icon("area")}Room</div>
      <div class="v">${room.floor_area_m2 ? `${room.floor_area_m2.toFixed(1)} m²` : "Not measured"}</div>
      <div class="d">${room.floor_area_m2 ? (room.wall_area_m2 ? `walls ${room.wall_area_m2.toFixed(1)} m²` : "ceiling not seen") : "see review list"}</div></div>
    <div class="card ${m.review ? "warn" : ""}"><div class="k">${icon("review")}For the adjuster</div><div class="v">${m.review ?? 0}</div>
      <div class="d">lines to review · ${t.excluded_from_totals ?? 0} excluded from totals</div></div>`;
  $("#cards").classList.remove("hidden");
  $("#summaryText").textContent = m.summary; $("#summaryText").classList.remove("hidden");
  $("#pkActions").classList.remove("hidden");
  $("#openBtn").onclick = () => window.open(m.report, "_blank");
  $("#jsonBtn").onclick = () => window.open(m.json, "_blank");
  $("#againBtn").onclick = () => location.reload();
  $("#stepsDetail").open = false;
}

// ================================================================== upload mode
let shelfFiles = [], roomFile = null;
$("#uploadOpen").onclick = () => openSheet("#uploadSheet");
function renderFiles() {
  $("#fileList").innerHTML = shelfFiles.map((f, i) => `<div class="file"><span class="lab">U${i + 1}</span>${icon(f.type.startsWith("video") ? "video" : "image")}
    <span class="nm">${esc(f.name)}</span><span class="sz">${fmtSize(f.size)}</span><button data-rm="${i}" aria-label="Remove">${icon("x")}</button></div>`).join("");
  $("#fileList").querySelectorAll("[data-rm]").forEach((b) => (b.onclick = () => { shelfFiles.splice(+b.dataset.rm, 1); renderFiles(); }));
  $("#uploadGo").disabled = !shelfFiles.length;
  $("#upText").textContent = shelfFiles.length ? `${shelfFiles.length} shelf file${shelfFiles.length > 1 ? "s" : ""}: each becomes shelf U1, U2… in this order.` : "";
}
$("#shelfFiles").onchange = (e) => { shelfFiles.push(...e.target.files); e.target.value = ""; renderFiles(); };
$("#roomFile").onchange = (e) => { roomFile = e.target.files[0] || null; $("#roomName").textContent = roomFile ? `${roomFile.name} · ${fmtSize(roomFile.size)}` : "A slow turn from the middle of the room"; };
for (const id of ["#shelfDrop", "#roomDrop"]) {
  const el = $(id);
  el.addEventListener("dragover", (e) => { e.preventDefault(); el.classList.add("drag"); });
  el.addEventListener("dragleave", () => el.classList.remove("drag"));
  el.addEventListener("drop", (e) => {
    e.preventDefault(); el.classList.remove("drag");
    const files = [...e.dataTransfer.files].filter((f) => /^(image|video)\//.test(f.type));
    if (id === "#shelfDrop") { shelfFiles.push(...files); renderFiles(); }
    else if (files[0]) { roomFile = files[0]; $("#roomName").textContent = `${roomFile.name} · ${fmtSize(roomFile.size)}`; }
  });
}
$("#uploadGo").onclick = () => {
  const fd = new FormData();
  shelfFiles.forEach((f) => fd.append("shelves", f, f.name));
  if (roomFile) fd.append("room", roomFile, roomFile.name);
  fd.append("country", "IN");
  const xhr = new XMLHttpRequest();
  $("#uploadGo").disabled = true; $("#uploadCancel").disabled = true; $("#upBar").classList.remove("hidden");
  xhr.upload.onprogress = (e) => { if (e.lengthComputable) { const p = Math.round((100 * e.loaded) / e.total); $("#upFill").style.width = `${p}%`; $("#upText").textContent = p < 100 ? `Uploading… ${p}%` : "Extracting frames…"; } };
  xhr.onload = () => {
    if (xhr.status !== 200) { $("#upText").textContent = `Upload failed: ${xhr.responseText.slice(0, 160)}`; $("#uploadGo").disabled = false; $("#uploadCancel").disabled = false; return; }
    const r = JSON.parse(xhr.responseText); S.sid = r.sweep_id; S.token = r.token; S.finished = true;
    closeSheets(); $("#pkTitle").textContent = "Reading your uploads"; startPacketScreen();
    S.poll = setInterval(async () => {
      const st = await (await fetch(`/api/sweeps/${S.sid}/status?token=${S.token}`)).json();
      S.stage = st.stages || {}; renderStages();
      if (st.done) showResults(st.done);
    }, 1000);
  };
  xhr.onerror = () => { $("#upText").textContent = "Upload failed: network error."; $("#uploadGo").disabled = false; $("#uploadCancel").disabled = false; };
  xhr.open("POST", "/api/upload"); xhr.send(fd);
};

// ================================================================== server messages (live)
function onMessage(m) {
  switch (m.type) {
    case "hello": S.offset = m.server_ms - performance.now(); break;
    case "audio": playPcm(unb64(m.data)); if (!S.finished) requestAnimationFrame(() => {}); break;
    case "interrupted": stopPlayback(); break;
    case "transcript":
      if (m.who === "agent") { S.agentTurn += m.text; $("#agentLine").textContent = S.agentTurn; }
      else { S.userTurn += m.text; $("#userLine").textContent = "You: " + S.userTurn; }
      break;
    case "turn_complete":
      if (S.userTurn) S.talk.push({ who: "user", text: S.userTurn });
      if (S.agentTurn) S.talk.push({ who: "agent", text: S.agentTurn });
      S.userTurn = ""; S.agentTurn = ""; renderInventory(); break;
    case "note": toast(m.text.replace(/^\[[A-Z ]+\]\s*/, "").replace(/; ask the user.*$/, ".")); break;
    case "inventory":
      S.inventory = m.inventory; S.current = m.shelf;
      S.shelves = Object.keys(m.inventory.shelves);
      S.skipped = new Set(Object.entries(m.inventory.shelves).filter(([, s]) => s.skipped).map(([k]) => k));
      S.missing = S.missing.filter((x) => !S.shelves.includes(x));
      renderStrip(); renderInventory(); break;
    case "tool":
      if (m.name === "start_room_turn") { S.roomTurn = true; S.current = null; }
      if (m.name === "end_room_turn") { S.roomTurn = false; S.roomTurnDone = true; }
      if (m.result && Array.isArray(m.result.missing)) S.missing = m.result.missing.filter((x) => /^[A-Z]\d+$/.test(x));
      if (m.name === "finish_sweep" && m.result && m.result.ok) finishSweep("agent");
      renderStrip(); break;
    case "pipeline":
      if (!S.finished) finishSweep("agent");
      S.stage[m.stage] = { status: m.status || "running", error: m.error }; renderStages(); break;
    case "done": showResults(m); break;
  }
}
