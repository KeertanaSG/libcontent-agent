// Phone client: camera + mic to the server, agent voice back, live transcript and provisional inventory.
// Two video paths: 640 px JPEG once a second over the websocket (what the voice agent sees) and full-resolution
// keyframes (~3/s, max 2560 px) over HTTP for the offline pipeline. Frames are stamped in the server's clock.

const $ = (s) => document.querySelector(s);
const video = $("#video");
let ws, sid, token, stream, ctx, offset = 0, running = false, filming = false, frames = 0;
let nextPlay = 0, sources = [], micBuf = [], lastQ = { blur: 0, glare: 0, motion: 0 }, prevGray = null;
const tiny = Object.assign(document.createElement("canvas"), { width: 160, height: 90 });
const mid = document.createElement("canvas");
const big = document.createElement("canvas");

const b64 = (buf) => { let s = ""; const b = new Uint8Array(buf); for (let i = 0; i < b.length; i += 0x8000) s += String.fromCharCode(...b.subarray(i, i + 0x8000)); return btoa(s); };
const unb64 = (s) => Uint8Array.from(atob(s), (c) => c.charCodeAt(0)).buffer;
const serverMs = () => Math.round(performance.now() + offset);
const send = (m) => ws && ws.readyState === 1 && ws.send(JSON.stringify(m));

let lastWho = null, lastLine = null;
function say(who, text) {
  if (who !== lastWho || !lastLine) {
    lastLine = Object.assign(document.createElement("div"), { className: who });
    $("#transcript").prepend(lastLine); lastWho = who;
    while ($("#transcript").children.length > 30) $("#transcript").lastChild.remove();
  }
  lastLine.textContent += text;
}
function note(text) { const d = Object.assign(document.createElement("div"), { className: "note", textContent: text }); $("#transcript").prepend(d); lastWho = null; }

$("#start").onclick = async () => {
  $("#start").disabled = true;
  const r = await fetch("/api/sweeps", { method: "POST" });
  ({ sweep_id: sid, token } = await r.json());
  stream = await navigator.mediaDevices.getUserMedia({
    video: { facingMode: { ideal: "environment" }, width: { ideal: 3840 }, height: { ideal: 2160 } },
    audio: { echoCancellation: true, noiseSuppression: true, channelCount: 1 },
  });
  video.srcObject = stream; await video.play();
  ctx = new AudioContext();                       // created inside the tap: required by iOS
  await startMic();
  ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws/live/${sid}?token=${token}`);
  ws.onmessage = (e) => onMessage(JSON.parse(e.data));
  ws.onclose = () => note("Connection closed.");
  running = true; filming = true; $("#finish").disabled = false;
  setInterval(sendLowRes, 1000);
  setInterval(measureQuality, 500);
  setInterval(flushMic, 100);
  uploadLoop();
};

$("#finish").onclick = () => { send({ type: "finish" }); $("#finish").disabled = true; };

async function startMic() {
  const src = `class Rec extends AudioWorkletProcessor { process(i) { const c = i[0][0]; if (c) this.port.postMessage(c.slice(0)); return true; } }
               registerProcessor("rec", Rec);`;
  await ctx.audioWorklet.addModule(URL.createObjectURL(new Blob([src], { type: "application/javascript" })));
  const node = new AudioWorkletNode(ctx, "rec");
  node.port.onmessage = (e) => micBuf.push(e.data);
  const mute = ctx.createGain(); mute.gain.value = 0;
  ctx.createMediaStreamSource(stream).connect(node); node.connect(mute).connect(ctx.destination); // keeps iOS processing
}

function flushMic() {
  if (!micBuf.length || !running) return;
  const n = micBuf.reduce((a, b) => a + b.length, 0), all = new Float32Array(n);
  let o = 0; for (const b of micBuf) { all.set(b, o); o += b.length; } micBuf = [];
  const ratio = ctx.sampleRate / 16000, out = new Int16Array(Math.floor(n / ratio));
  for (let i = 0; i < out.length; i++) {              // average-and-decimate to 16 kHz PCM16
    let s = 0, c = 0; for (let j = Math.floor(i * ratio); j < Math.floor((i + 1) * ratio) && j < n; j++) { s += all[j]; c++; }
    out[i] = Math.max(-1, Math.min(1, s / (c || 1))) * 0x7fff;
  }
  send({ type: "audio", data: b64(out.buffer) });
}

function playPcm(buf) {                                // agent voice: 24 kHz PCM16
  const pcm = new Int16Array(buf), ab = ctx.createBuffer(1, pcm.length, 24000), ch = ab.getChannelData(0);
  for (let i = 0; i < pcm.length; i++) ch[i] = pcm[i] / 0x8000;
  const s = ctx.createBufferSource(); s.buffer = ab; s.connect(ctx.destination);
  nextPlay = Math.max(nextPlay, ctx.currentTime + 0.03); s.start(nextPlay); nextPlay += ab.duration;
  sources.push(s); s.onended = () => (sources = sources.filter((x) => x !== s));
}
function stopPlayback() { sources.forEach((s) => { try { s.stop(); } catch {} }); sources = []; nextPlay = 0; }

function sendLowRes() {
  if (!filming || !video.videoWidth) return;
  mid.width = 640; mid.height = Math.round(640 * video.videoHeight / video.videoWidth);
  mid.getContext("2d").drawImage(video, 0, 0, mid.width, mid.height);
  send({ type: "video", data: mid.toDataURL("image/jpeg", 0.6).split(",")[1] });
}

function measureQuality() {                            // same metrics the server's capture monitor reasons about
  if (!running || !video.videoWidth) return;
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
  const bad = lastQ.motion > 35 ? "moving fast" : lastQ.glare > 8 ? "glare" : "ok";
  $("#chipQ").textContent = bad; $("#chipQ").className = "chip" + (bad === "ok" ? "" : " warn");
}

async function uploadLoop() {                          // one upload in flight; aim for ~3 frames/s
  while (filming) {
    const t = performance.now();
    if (video.videoWidth) {
      const scale = Math.min(1, 2560 / video.videoWidth);
      big.width = Math.round(video.videoWidth * scale); big.height = Math.round(video.videoHeight * scale);
      big.getContext("2d").drawImage(video, 0, 0, big.width, big.height);
      const blob = await new Promise((r) => big.toBlob(r, "image/jpeg", 0.88));
      const fd = new FormData();
      fd.append("frame", blob, "f.jpg"); fd.append("ms", String(serverMs()));
      fd.append("blur", String(lastQ.blur)); fd.append("glare", String(lastQ.glare)); fd.append("motion", String(lastQ.motion));
      try { await fetch(`/api/frames/${sid}`, { method: "POST", body: fd, headers: { "x-token": token } }); frames++; $("#chipFrames").textContent = `${frames} frames`; }
      catch (e) { note("frame upload failed"); }
    }
    await new Promise((r) => setTimeout(r, Math.max(0, 333 - (performance.now() - t))));
  }
}

function renderInventory(inv, current) {
  $("#shelves").innerHTML = "";
  for (const [label, s] of Object.entries(inv.shelves)) {
    const d = document.createElement("div"); d.className = "shelf";
    d.innerHTML = `<b>${label}</b>${label === current ? " ◀" : ""} ${s.skipped ? "(skipped: not owner's)" : `~${s.count} books, ${s.unreadable} unreadable`}
      <div class="titles"></div>`;
    d.querySelector(".titles").textContent = (s.titles || []).slice(0, 12).join(" · ");
    $("#shelves").append(d);
  }
  $("#items").textContent = inv.items.length ? "Items: " + inv.items.map((i) => i.description).join(", ") : "";
}

function onMessage(m) {
  if (m.type === "hello") offset = m.server_ms - performance.now();
  else if (m.type === "audio") playPcm(unb64(m.data));
  else if (m.type === "interrupted") stopPlayback();
  else if (m.type === "transcript") say(m.who, m.text);
  else if (m.type === "turn_complete") lastWho = null;
  else if (m.type === "note") note(m.text);
  else if (m.type === "inventory") { renderInventory(m.inventory, m.shelf); $("#chipShelf").textContent = m.shelf ? `shelf ${m.shelf}` : "no shelf"; }
  else if (m.type === "tool") { if (m.name === "finish_sweep") { $("#finish").disabled = true; } }
  else if (m.type === "pipeline") { $("#pipeline").textContent = m.error ? `${m.stage}: error ${m.error}` : `Working: ${m.stage}…`; filming = false; }
  else if (m.type === "done") {
    filming = false;                                  // mic stays on so the user can still talk to the agent
    $("#pipeline").textContent = `Packet ready in ${m.seconds} s.`;
    const s = $("#summary"); s.style.display = "block"; s.textContent = m.summary + " ";
    const a = Object.assign(document.createElement("a"), { href: m.report, textContent: "Open the claim packet", target: "_blank" }); s.append(a);
  }
}
