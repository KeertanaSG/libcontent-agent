// Phone/laptop client. Three screens: start -> sweep -> packet.
// Media: 640 px JPEG once a second + 16 kHz mic audio over the websocket (what the voice agent sees and hears), and
// full-resolution keyframes (~3/s, max 2560 px) over HTTP for the offline pipeline, stamped in the server's clock.
// Finish is definitive: it stops the camera, mic and uploads at once, then the server builds the packet.

const $ = (s) => document.querySelector(s);
const video = $("#video");
let ws, sid, token, stream, ctx, offset = 0, frames = 0, startedAt = 0, timerId, finished = false;
let filming = false, micOn = false, roomTurnDone = false, intervals = [];
let nextPlay = 0, sources = [], micBuf = [], lastQ = { blur: 0, glare: 0, motion: 0 }, prevGray = null;
const tiny = Object.assign(document.createElement("canvas"), { width: 160, height: 90 });
const mid = document.createElement("canvas"), big = document.createElement("canvas");

const b64 = (buf) => { let s = ""; const b = new Uint8Array(buf); for (let i = 0; i < b.length; i += 0x8000) s += String.fromCharCode(...b.subarray(i, i + 0x8000)); return btoa(s); };
const unb64 = (s) => Uint8Array.from(atob(s), (c) => c.charCodeAt(0)).buffer;
const serverMs = () => Math.round(performance.now() + offset);
const send = (m) => ws && ws.readyState === 1 && ws.send(JSON.stringify(m));
const show = (id) => document.querySelectorAll(".screen").forEach((s) => s.classList.toggle("active", s.id === id));
const openSheet = (id) => $(id).classList.add("open");
const closeSheets = () => document.querySelectorAll(".sheet-wrap").forEach((s) => s.classList.remove("open"));

// ------------------------------------------------------------------ buttons
document.querySelectorAll("[data-close]").forEach((b) => (b.onclick = closeSheets));
document.querySelectorAll(".sheet-wrap").forEach((w) => w.addEventListener("click", (e) => { if (e.target === w) closeSheets(); }));
$("#invBtn").onclick = () => openSheet("#invSheet");
$("#finishBtn").onclick = () => {
  if (finished) return;
  $("#finishSheet p").textContent = roomTurnDone
    ? "This stops the camera and builds your claim packet."
    : "You haven't done the room turn yet, so room size won't be measured. Finish anyway, or keep filming and ask the assistant for the turn.";
  openSheet("#finishSheet");
};
$("#confirmFinish").onclick = () => finishSweep("button");
$("#againBtn").onclick = () => location.reload();

$("#startBtn").onclick = async () => {
  const btn = $("#startBtn");
  btn.disabled = true; btn.textContent = "Starting…"; $("#startErr").style.display = "none";
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: "environment" }, width: { ideal: 3840 }, height: { ideal: 2160 } },
      audio: { echoCancellation: true, noiseSuppression: true, channelCount: 1 },
    });
  } catch (e) {
    btn.disabled = false; btn.textContent = "Start sweep";
    const err = $("#startErr"); err.style.display = "block";
    err.textContent = "Camera or microphone was blocked. Allow both in the browser's site settings, then try again.";
    return;
  }
  ctx = new AudioContext();                         // must be created inside the tap (iOS)
  const r = await fetch("/api/sweeps", { method: "POST" });
  ({ sweep_id: sid, token } = await r.json());
  video.srcObject = stream; await video.play();
  await startMic();
  ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws/live/${sid}?token=${token}`);
  ws.onmessage = (e) => onMessage(JSON.parse(e.data));
  ws.onclose = () => { if (!finished) note("Connection lost. Tap Finish sweep to build the packet from what was captured."); };
  show("sweep");
  filming = true; micOn = true; startedAt = Date.now();
  timerId = setInterval(() => { const s = Math.floor((Date.now() - startedAt) / 1000); $("#timer").textContent = `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`; }, 500);
  intervals = [setInterval(sendLowRes, 1000), setInterval(measureQuality, 500), setInterval(flushMic, 100)];
  uploadLoop();
};

function finishSweep(source) {
  if (finished) return;
  finished = true; filming = false; micOn = false;
  closeSheets();
  intervals.forEach(clearInterval); clearInterval(timerId);
  stream && stream.getTracks().forEach((t) => t.stop());   // camera light off, mic off
  micBuf = [];
  send({ type: "finish", source });
  show("packet");
  renderStages();
}

// ------------------------------------------------------------------ audio
async function startMic() {
  const src = `class Rec extends AudioWorkletProcessor { process(i) { const c = i[0][0]; if (c) this.port.postMessage(c.slice(0)); return true; } }
               registerProcessor("rec", Rec);`;
  await ctx.audioWorklet.addModule(URL.createObjectURL(new Blob([src], { type: "application/javascript" })));
  const node = new AudioWorkletNode(ctx, "rec");
  node.port.onmessage = (e) => { if (micOn) micBuf.push(e.data); };
  const mute = ctx.createGain(); mute.gain.value = 0;
  ctx.createMediaStreamSource(stream).connect(node); node.connect(mute).connect(ctx.destination); // keeps iOS processing
}

function flushMic() {
  if (!micBuf.length || !micOn) return;
  const n = micBuf.reduce((a, b) => a + b.length, 0), all = new Float32Array(n);
  let o = 0; for (const b of micBuf) { all.set(b, o); o += b.length; } micBuf = [];
  const ratio = ctx.sampleRate / 16000, out = new Int16Array(Math.floor(n / ratio));
  for (let i = 0; i < out.length; i++) {            // average-and-decimate to 16 kHz PCM16
    let s = 0, c = 0; for (let j = Math.floor(i * ratio); j < Math.floor((i + 1) * ratio) && j < n; j++) { s += all[j]; c++; }
    out[i] = Math.max(-1, Math.min(1, s / (c || 1))) * 0x7fff;
  }
  send({ type: "audio", data: b64(out.buffer) });
}

function playPcm(buf) {                              // agent voice: 24 kHz PCM16
  const pcm = new Int16Array(buf), ab = ctx.createBuffer(1, pcm.length, 24000), ch = ab.getChannelData(0);
  for (let i = 0; i < pcm.length; i++) ch[i] = pcm[i] / 0x8000;
  const s = ctx.createBufferSource(); s.buffer = ab; s.connect(ctx.destination);
  nextPlay = Math.max(nextPlay, ctx.currentTime + 0.03); s.start(nextPlay); nextPlay += ab.duration;
  sources.push(s); s.onended = () => (sources = sources.filter((x) => x !== s));
}
function stopPlayback() { sources.forEach((s) => { try { s.stop(); } catch {} }); sources = []; nextPlay = 0; }

// ------------------------------------------------------------------ video + quality
function sendLowRes() {
  if (!filming || !video.videoWidth) return;
  mid.width = 640; mid.height = Math.round(640 * video.videoHeight / video.videoWidth);
  mid.getContext("2d").drawImage(video, 0, 0, mid.width, mid.height);
  send({ type: "video", data: mid.toDataURL("image/jpeg", 0.6).split(",")[1] });
}

function measureQuality() {                          // same metrics the server's capture monitor reasons about
  if (!filming || !video.videoWidth) return;
  const g = tiny.getContext("2d", { willReadFrequently: true }); g.drawImage(video, 0, 0, 160, 90);
  const d = g.getImageData(0, 0, 160, 90).data, gray = new Float32Array(160 * 90);
  let glare = 0; for (let i = 0; i < gray.length; i++) { gray[i] = 0.299 * d[4 * i] + 0.587 * d[4 * i + 1] + 0.114 * d[4 * i + 2]; if (gray[i] >= 250) glare++; }
  let sum = 0, sq = 0, cnt = 0, motion = 0;
  for (let y = 1; y < 89; y++) for (let x = 1; x < 159; x++) {
    const i = y * 160 + x, l = 4 * gray[i] - gray[i - 1] - gray[i + 1] - gray[i - 160] - gray[i + 160];
    sum += l; sq += l * l; cnt++;
  }
  if (prevGray) { for (let i = 0; i < gray.length; i++) motion += Math.abs(gray[i] - prevGray[i]); motion /= gray.length; }
  prevGray = gray;
  lastQ = { blur: sq / cnt - (sum / cnt) ** 2, glare: (100 * glare) / gray.length, motion };
  send({ type: "quality", ...lastQ });
  const label = lastQ.motion > 35 ? "Moving fast" : lastQ.glare > 8 ? "Glare" : "Camera OK";
  $("#qualityPill").textContent = label; $("#qualityPill").className = "pill " + (label === "Camera OK" ? "ok" : "warn");
}

async function uploadLoop() {                        // one upload in flight; aim for ~3 frames/s
  while (filming) {
    const t = performance.now();
    if (video.videoWidth) {
      const scale = Math.min(1, 2560 / video.videoWidth);
      big.width = Math.round(video.videoWidth * scale); big.height = Math.round(video.videoHeight * scale);
      big.getContext("2d").drawImage(video, 0, 0, big.width, big.height);
      const blob = await new Promise((r) => big.toBlob(r, "image/jpeg", 0.88));
      if (!filming) break;                             // finish was tapped while encoding: do not upload
      const fd = new FormData();
      fd.append("frame", blob, "f.jpg"); fd.append("ms", String(serverMs()));
      fd.append("blur", String(lastQ.blur)); fd.append("glare", String(lastQ.glare)); fd.append("motion", String(lastQ.motion));
      try { await fetch(`/api/frames/${sid}`, { method: "POST", body: fd, headers: { "x-token": token } }); frames++; $("#framesPill").textContent = `${frames} photos`; }
      catch { note("A photo failed to upload; continuing."); }
    }
    await new Promise((r) => setTimeout(r, Math.max(0, 333 - (performance.now() - t))));
  }
}

// ------------------------------------------------------------------ captions, inventory, packet
let agentTurn = "", userTurn = "", lastNoteTimer;
function note(text) { $("#noteLine").textContent = text; clearTimeout(lastNoteTimer); lastNoteTimer = setTimeout(() => ($("#noteLine").textContent = ""), 8000); }
function logLine(who, text) {
  const d = Object.assign(document.createElement("div"), { className: who, textContent: (who === "agent" ? "Assistant: " : "You: ") + text });
  $("#transcript").prepend(d);
}
function renderInventory(inv, current) {
  const box = $("#shelves"); box.innerHTML = "";
  let total = 0;
  for (const [label, s] of Object.entries(inv.shelves)) {
    total += s.skipped ? 0 : s.count;
    const row = document.createElement("div"); row.className = "shelf";
    row.innerHTML = `<div><b></b> <span class="tag"></span><div class="titles"></div></div><div class="count"></div>`;
    row.querySelector("b").textContent = `Shelf ${label}`;
    row.querySelector(".tag").textContent = label === current ? "filming now" : s.skipped ? "skipped: not yours" : "";
    row.querySelector(".titles").textContent = (s.titles || []).slice(0, 8).join(" · ");
    row.querySelector(".count").textContent = s.skipped ? "—" : `~${s.count} books`;
    box.append(row);
  }
  if (!box.children.length) box.innerHTML = `<div class="tag">No shelves yet.</div>`;
  $("#items").textContent = inv.items.length ? inv.items.map((i) => i.description).join(" · ") : "None yet";
  $("#invCount").textContent = total ? `· ~${total}` : "";
}

const STAGES = [["keyframes", "Sorting photos by shelf"], ["shelves", "Stitching each shelf"], ["spines", "Reading spines"],
  ["identify", "Matching books to catalogues"], ["measure", "Measuring spines"], ["price", "Finding prices"],
  ["items", "Listing other items"], ["room", "Measuring the room"], ["assemble", "Adding up totals"], ["report", "Writing the report"]];
const stageState = {};
function renderStages() {
  $("#stages").innerHTML = STAGES.map(([k, label]) => {
    const st = stageState[k] || {};
    return `<li class="${st.status || ""}"><span class="ico"></span><div>${label}${st.error ? `<div class="stage-sub">${st.error}</div>` : ""}</div></li>`;
  }).join("");
}

function onMessage(m) {
  if (m.type === "hello") offset = m.server_ms - performance.now();
  else if (m.type === "audio") playPcm(unb64(m.data));
  else if (m.type === "interrupted") { stopPlayback(); }
  else if (m.type === "transcript") {
    if (m.who === "agent") { agentTurn += m.text; $("#agentLine").textContent = agentTurn; if (finished && $("#summaryBox").style.display !== "block") $("#packetTitle").textContent = agentTurn.slice(-120); }
    else { userTurn += m.text; $("#userLine").textContent = "You: " + userTurn; }
  }
  else if (m.type === "turn_complete") { if (agentTurn) logLine("agent", agentTurn); if (userTurn) logLine("user", userTurn); agentTurn = ""; userTurn = ""; }
  else if (m.type === "note") note(m.text.replace(/^\[[A-Z ]+\]\s*/, ""));
  else if (m.type === "inventory") { renderInventory(m.inventory, m.shelf); $("#shelfPill").textContent = m.shelf ? `Shelf ${m.shelf}` : "Between shelves"; }
  else if (m.type === "tool") {
    if (m.name === "start_room_turn") $("#shelfPill").textContent = "Room turn";
    if (m.name === "end_room_turn") roomTurnDone = true;
    if (m.name === "finish_sweep" && m.result && m.result.ok) finishSweep("agent");
  }
  else if (m.type === "pipeline") {
    if (!finished) finishSweep("agent");
    stageState[m.stage] = { status: m.status || "running", error: m.error };
    renderStages();
  }
  else if (m.type === "done") {
    $("#packetTitle").textContent = `Packet ready in ${Math.round(m.seconds)} seconds`;
    const box = $("#summaryBox"); box.style.display = "block"; box.textContent = m.summary;
    const open = $("#openBtn"); open.style.display = "block"; open.onclick = () => window.open(m.report, "_blank");
    $("#againBtn").style.display = "block";
  }
}
