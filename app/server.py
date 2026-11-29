"""Live sweep server: phone <-> FastAPI <-> Gemini Live, plus frame capture and the post-sweep pipeline.

Endpoints
  POST /api/sweeps                     create a sweep -> {sweep_id, token}
  POST /api/frames/{sid}               high-res keyframe (multipart "frame") + ms/blur/glare/motion form fields
  WS   /ws/live/{sid}?token=           audio + low-res video to Gemini Live; transcripts, audio, events back
  GET  /open/{sid}?token=              sets a cookie, then redirects to the report
  GET  /runs/{sid}/{path}              report and saved frames (cookie or token required)

Clock: the server counts ms from sweep creation and sends it on connect; the phone stamps frames in that clock, so
set_shelf events and frames line up even if the phone's own clock is off.
Access: a random per-sweep token (not the reference app's localhost-only check), so a phone can connect through an
HTTPS tunnel. Not production auth (out of scope for the brief).
"""

from __future__ import annotations

import asyncio
import base64
import dataclasses
import json
import os
import secrets
import statistics
import time
import uuid
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse
from google import genai
from google.genai import types

from app.live import live_config
from claimagent.cli import run_stage
from claimagent.config import LOCALES, get_settings, locale_for
from claimagent.coverage import coverage_report
from claimagent.roomgeom import camera_to_world_from_device
from claimagent.runs import Run
from claimagent.vision import quick_read

STATIC = Path(__file__).parent / "static"
HINT_COOLDOWN_S = 6.0
QUICK_READ_EVERY_S = 3.0
POST_SWEEP_BOOKS = ["keyframes", "shelves", "spines", "identify", "measure", "price"]

app = FastAPI(title="Library contents claim agent")
SESSIONS: dict[str, "SweepSession"] = {}


class SweepSession:
    def __init__(self, sweep_id: str, device: str):
        self.id, self.token = sweep_id, secrets.token_urlsafe(18)
        self.run = Run.create(sweep_id)
        self.t0 = time.monotonic()
        self.settings = get_settings()
        self.shelf: str | None = None
        self.turn_start_ms: int | None = None
        self.ws: WebSocket | None = None
        self.live = None
        self.loop: asyncio.AbstractEventLoop | None = None
        self.last_hint = 0.0
        self.quality: deque = deque(maxlen=6)
        self.blur_history: deque = deque(maxlen=400)
        self.latest_frame: tuple[int, str, float] | None = None   # (ms, path, blur)
        self.inventory = {"shelves": {}, "items": []}
        self.pipeline_started = False
        self.progress: dict[str, dict] = {}   # stage -> {"status", "error"} (polled by upload clients)
        self.done_payload: dict | None = None
        self.last_input = time.monotonic()   # last audio/video from the phone (keepalive)
        self.run.write_json("sweep.json", {
            "id": sweep_id, "captured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "device": device, "duration_s": 0, "country": self.settings.country})

    def now_ms(self) -> int:
        return int((time.monotonic() - self.t0) * 1000)

    def event(self, record: dict) -> dict:
        record = {"ms": self.now_ms(), **record}
        self.run.append_jsonl("events.jsonl", record)
        return record

    async def send(self, msg: dict) -> None:
        if msg.get("type") == "pipeline":
            self.progress[msg["stage"]] = {"status": msg.get("status", "running"), "error": msg.get("error")}
        elif msg.get("type") == "done":
            self.done_payload = msg
        if self.ws is not None:
            try:
                await self.ws.send_json(msg)
            except Exception:
                pass

    async def tell_agent(self, text: str, force: bool = False) -> None:
        """App-originated note to the live agent (capture monitor, live read, summary). Rate-limited unless forced."""
        if self.live is None or (not force and time.monotonic() - self.last_hint < HINT_COOLDOWN_S):
            return
        self.last_hint = time.monotonic()
        self.event({"type": "agent_note", "text": text})
        await self.send({"type": "note", "text": text})
        await self.live.send_client_content(turns=types.Content(role="user", parts=[types.Part(text=text)]),
                                            turn_complete=True)

    # ------------------------------------------------------------------ tools
    async def handle_tool(self, name: str, args: dict) -> dict:
        if name == "confirm_locale":
            cc = str(args.get("country_code", "")).upper()
            if cc not in LOCALES:
                return {"ok": False, "error": f"Unsupported country {cc}; supported: {', '.join(LOCALES)}"}
            meta = self.run.read_json("sweep.json")
            meta.update(country=cc, currency=locale_for(cc).currency)
            self.run.write_json("sweep.json", meta)
            self.event({"type": "locale", "country": cc})
            return {"ok": True, "country": cc, "currency": locale_for(cc).currency}
        if name == "set_shelf":
            self.shelf = str(args.get("shelf", "")).upper()[:8] or None
            self.event({"type": "set_shelf", "shelf": self.shelf})
            self.inventory["shelves"].setdefault(self.shelf, {"count": 0, "unreadable": 0, "titles": [], "skipped": False})
            await self.send({"type": "inventory", "inventory": self.inventory, "shelf": self.shelf})
            return {"ok": True, "shelf": self.shelf}
        if name == "skip_shelf":
            shelf = str(args.get("shelf", self.shelf or "")).upper()[:8]
            self.event({"type": "skip_shelf", "shelf": shelf, "reason": args.get("reason", "")})
            self.inventory["shelves"].setdefault(shelf, {"count": 0, "unreadable": 0, "titles": []})["skipped"] = True
            await self.send({"type": "inventory", "inventory": self.inventory, "shelf": self.shelf})
            return {"ok": True, "skipped": shelf}
        if name == "log_item":
            desc = str(args.get("description", ""))[:120]
            if desc.lower() not in {i["description"].lower() for i in self.inventory["items"]}:
                self.inventory["items"].append({"description": desc, "category": args.get("category", "other")})
            self.event({"type": "log_item", "description": desc, "category": args.get("category", "")})
            await self.send({"type": "inventory", "inventory": self.inventory, "shelf": self.shelf})
            return {"ok": True}
        if name == "record_user_fact":
            self.event({"type": "user_fact", "about": args.get("about", ""), "fact": args.get("fact", ""), "shelf": self.shelf})
            return {"ok": True}
        if name == "request_recapture":
            self.event({"type": "recapture", "shelf": args.get("shelf", self.shelf), "reason": args.get("reason", "")})
            return {"ok": True}
        if name == "start_room_turn":
            cov = self.coverage()
            self.shelf, self.turn_start_ms = None, self.now_ms()
            self.event({"type": "room_turn_start"})
            return {"ok": True, "coverage": cov["message"], "missing": cov["missing"], "thin": cov["thin"]}
        if name == "end_room_turn":
            start = self.turn_start_ms if self.turn_start_ms is not None else max(0, self.now_ms() - 30000)
            self.event({"type": "room_pan", "start_ms": start, "end_ms": self.now_ms()})
            return {"ok": True}
        if name == "finish_sweep":
            cov = self.coverage()
            if not cov["ok"] and not args.get("confirmed_complete"):
                # Give the user one chance to fill gaps while still in the room; the agent can confirm and call again.
                return {"ok": False, "coverage": cov["message"], "missing": cov["missing"], "thin": cov["thin"],
                        "next": "Tell the user what is missing. If they film it, continue; if they say there is no "
                                "such shelf, call finish_sweep again with confirmed_complete=true."}
            asyncio.create_task(self.finish())
            return {"ok": True, "note": "Packet is being prepared; a [SUMMARY] message will follow."}
        return {"ok": False, "error": f"unknown tool {name}"}

    def coverage(self) -> dict:
        cov = coverage_report(self.run.read_jsonl("events.jsonl"), self.run.read_jsonl("frames/index.jsonl"))
        self.event({"type": "coverage_check", **{k: cov[k] for k in ("missing", "thin", "recapture_pending", "ok")}})
        return cov

    def ingest_upload(self, shelf_files: list[tuple[str, bytes]], room_file: tuple[str, bytes] | None) -> dict:
        """Upload mode: each shelf file (photo or video) becomes one shelf U1, U2...; an optional room video becomes the
        room turn. Videos are sampled at 3 frames/s like a live sweep. Events are written on one timeline so the
        normal pipeline (keyframes -> shelves -> ...) runs unchanged."""
        from claimagent.ingest_video import frame_quality
        up = self.run.root / "uploads"
        up.mkdir(exist_ok=True)
        t = 0
        counts = {}

        def add_frame(img: np.ndarray, shelf: str | None) -> None:
            nonlocal t
            rel = f"frames/f_{t:09d}.jpg"
            cv2.imwrite(str(self.run.root / rel), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            self.run.append_jsonl("frames/index.jsonl", {"ms": t, "path": rel, "w": img.shape[1], "h": img.shape[0],
                                                         **frame_quality(img), "shelf": shelf})
            t += 333

        def add_file(name: str, data: bytes, shelf: str | None) -> int:
            path = up / f"{len(list(up.iterdir())):02d}_{Path(name).name}"
            path.write_bytes(data)
            img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if img is not None:                       # a photo
                add_frame(img, shelf)
                return 1
            cap, n, next_ms = cv2.VideoCapture(str(path)), 0, 0.0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                ms = cap.get(cv2.CAP_PROP_POS_MSEC)
                if ms + 1e-6 < next_ms:
                    continue
                next_ms += 333
                add_frame(frame, shelf)
                n += 1
            cap.release()
            if n == 0:
                raise HTTPException(status_code=400, detail=f"{name}: not a readable photo or video")
            return n

        for i, (name, data) in enumerate(shelf_files, start=1):
            label = f"U{i}"
            self.run.append_jsonl("events.jsonl", {"ms": t, "type": "set_shelf", "shelf": label})
            counts[label] = add_file(name, data, label)
        if room_file:
            start = t
            counts["room"] = add_file(*room_file, None)
            self.run.append_jsonl("events.jsonl", {"ms": start, "type": "room_pan", "start_ms": start, "end_ms": t})
        self.run.append_jsonl("events.jsonl", {"ms": t, "type": "finish"})
        meta = self.run.read_json("sweep.json")
        meta.update(device="upload: " + meta.get("device", ""), duration_s=0, mode="upload")
        self.run.write_json("sweep.json", meta)
        return counts

    # ------------------------------------------------------------------ capture monitor
    async def on_quality(self, q: dict) -> None:
        if self.shelf is None:
            return
        self.quality.append(q)
        self.blur_history.append(q.get("blur", 0))
        if len(self.quality) < 4:
            return
        recent = list(self.quality)[-4:]
        typical = statistics.median(self.blur_history) if len(self.blur_history) > 10 else None
        blur_now = statistics.median(r.get("blur", 0) for r in recent)
        if statistics.median(r.get("motion", 0) for r in recent) > 35:  # same threshold as the phone chip
            await self.tell_agent(f"[CAPTURE MONITOR] Shelf {self.shelf}: the camera is moving too fast; frames are smeared.")
        elif typical and blur_now < 0.45 * typical:
            await self.tell_agent(f"[CAPTURE MONITOR] Shelf {self.shelf}: the last two seconds are blurry.")
        elif statistics.median(r.get("glare", 0) for r in recent) > 8:
            await self.tell_agent(f"[CAPTURE MONITOR] Shelf {self.shelf}: strong glare is washing out part of the view; "
                                  "suggest a slightly different angle.")

    async def quick_reader(self) -> None:
        """Provisional live inventory (Haiku): counts and readable titles for the current shelf, plus a legibility warning."""
        last_done = -1
        while True:
            await asyncio.sleep(QUICK_READ_EVERY_S)
            if self.shelf is None or self.latest_frame is None or self.latest_frame[0] == last_done:
                continue
            ms, path, _ = self.latest_frame
            last_done, shelf = ms, self.shelf
            img = cv2.imread(str(self.run.root / path))
            if img is None:
                continue
            try:
                r = await asyncio.to_thread(quick_read, self.settings, self.run, img)
            except Exception as e:  # live preview is best effort
                await self.send({"type": "note", "text": f"live read failed: {type(e).__name__}"})
                continue
            entry = self.inventory["shelves"].setdefault(shelf, {"count": 0, "unreadable": 0, "titles": [], "skipped": False})
            entry["count"] = max(entry["count"], r.book_count)
            entry["unreadable"] = r.unreadable_count
            entry["titles"] = list(dict.fromkeys(entry["titles"] + r.titles))[:40]
            await self.send({"type": "inventory", "inventory": self.inventory, "shelf": self.shelf})
            if r.book_count >= 6 and r.unreadable_count > 0.6 * r.book_count:
                await self.tell_agent(f"[LIVE READ] Shelf {shelf}: {r.unreadable_count} of {r.book_count} spines are not "
                                      "readable at this distance; ask the user to step closer and pan slowly.")

    # ------------------------------------------------------------------ post-sweep
    async def finish(self) -> None:
        if self.pipeline_started:
            return
        self.pipeline_started = True
        end = self.now_ms()
        if (self.run.read_json("sweep.json") or {}).get("mode") != "upload":
            self.event({"type": "finish"})
        meta = self.run.read_json("sweep.json")
        meta["duration_s"] = round(end / 1000, 1)
        self.run.write_json("sweep.json", meta)
        t0 = time.monotonic()
        settings = dataclasses.replace(get_settings(), country=meta.get("country", self.settings.country))

        def stage(name: str):
            asyncio.run_coroutine_threadsafe(self.send({"type": "pipeline", "stage": name, "status": "running"}), self.loop)
            try:
                result = run_stage(name, self.run, settings)
                asyncio.run_coroutine_threadsafe(self.send({"type": "pipeline", "stage": name, "status": "done"}), self.loop)
                return result
            except Exception as e:  # keep going: assemble treats a failed stage as empty and the report says so
                self.event({"type": "stage_error", "stage": name, "error": f"{type(e).__name__}: {e}"[:300]})
                asyncio.run_coroutine_threadsafe(self.send(
                    {"type": "pipeline", "stage": name, "status": "error",
                     "error": f"{type(e).__name__}: {str(e)[:120]}"}), self.loop)

        compare = dataclasses.replace(settings, country=settings.compare_country.upper())

        def book_chain():
            for name in POST_SWEEP_BOOKS:
                stage(name)
            if compare.country != settings.country.upper():
                try:  # second-country prices for the same books (locale comparison in the report)
                    run_stage("price", self.run, compare)
                except Exception as e:
                    self.event({"type": "stage_error", "stage": "price_compare", "error": str(e)[:300]})

        books = asyncio.to_thread(book_chain)
        items = asyncio.to_thread(stage, "items")
        await asyncio.gather(books, items)
        await asyncio.to_thread(stage, "room")
        await asyncio.to_thread(stage, "assemble")
        await asyncio.to_thread(stage, "report")
        secs = round(time.monotonic() - t0, 1)
        summary = summary_text(self.run, secs)
        packet = self.run.read_json("claim_packet.json") or {}
        await self.send({"type": "done", "summary": summary, "seconds": secs,
                         "report": f"/open/{self.id}?token={self.token}",
                         "json": f"/open/{self.id}?token={self.token}&file=claim_packet.json",
                         "totals": packet.get("totals", {}), "currency": packet.get("sweep", {}).get("currency", ""),
                         "room": {k: packet.get("room", {}).get(k) for k in ("floor_area_m2", "wall_area_m2", "confidence")},
                         "items": len(packet.get("items", [])), "review": len(packet.get("review_queue", [])),
                         "cost_usd": packet.get("run_stats", {}).get("cost_usd")})
        try:
            if self.live is not None:
                await self.tell_agent(f"[SUMMARY] {summary}", force=True)
            elif self.ws is not None:          # live session dropped but the phone is still connected
                await self.speak_once(summary)
        except Exception as e:  # the summary is on screen and in the report either way
            await self.send({"type": "note", "text": f"could not speak the summary: {type(e).__name__}"})

    async def keepalive(self) -> None:
        """Gemini Live closes idle sessions ("client inactivity"). Whenever the phone has sent no audio/video for 4 s
        (mic stalled, or the packet is being built), send 100 ms of silence every 2 s so the session stays open."""
        silence = b"\x00\x00" * 1600
        while True:
            await asyncio.sleep(2)
            if self.live is not None and time.monotonic() - self.last_input > 4:
                try:
                    await self.live.send_realtime_input(audio=types.Blob(data=silence, mime_type="audio/pcm;rate=16000"))
                except Exception:
                    pass

    async def speak_once(self, summary: str) -> None:
        """If the live session dropped, open a short new one only to read the summary aloud to the phone."""
        cfg = types.LiveConnectConfig(
            response_modalities=["AUDIO"], output_audio_transcription=types.AudioTranscriptionConfig(),
            system_instruction=("Read the user's text aloud in English, exactly, without changing any number, in the same "
                                "calm, friendly voice and pace as the rest of the session."),
            speech_config=types.SpeechConfig(language_code=self.settings.live_language, voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=self.settings.live_voice))))
        client = genai.Client(api_key=self.settings.google_api_key,
                              http_options=types.HttpOptions(api_version=self.settings.live_api_version))
        async with client.aio.live.connect(model=self.settings.live_model, config=cfg) as live:
            await live.send_client_content(turns=types.Content(role="user", parts=[types.Part(text=summary)]),
                                           turn_complete=True)
            async for resp in live.receive():
                c = resp.server_content
                if c and c.model_turn:
                    for part in c.model_turn.parts or []:
                        if part.inline_data and part.inline_data.data:
                            await self.send({"type": "audio", "data": base64.b64encode(part.inline_data.data).decode()})
                if c and c.output_transcription and c.output_transcription.text:
                    await self.send({"type": "transcript", "who": "agent", "text": c.output_transcription.text})
                if c and c.turn_complete:
                    break


def summary_text(run: Run, seconds: float) -> str:
    """Spoken/onscreen summary. Every number comes from claim_packet.json, formatted here; the model only reads it out."""
    p = run.read_json("claim_packet.json")
    if not p:
        return "The packet could not be built; see the report for errors."
    t, r, cur = p["totals"], p["room"], p["sweep"]["currency"]
    parts = [f"I found {t['book_count']} books: {t['books_identified']} identified, {t['books_unidentified']} I could not "
             f"identify, and {t['books_needs_appraisal']} that need a human appraiser."]
    parts.append(f"Book replacement cost is {cur} {t['books_replacement_cost']:,.0f} and used value {cur} "
                 f"{t['books_used_value']:,.0f}, from the books I could price.")
    if p["items"]:
        parts.append(f"I listed {len(p['items'])} other items, worth {cur} {t['items_replacement_cost_low']:,.0f} to "
                     f"{t['items_replacement_cost_high']:,.0f} to replace.")
    if r.get("floor_area_m2"):
        parts.append(f"The floor is about {r['floor_area_m2']:.1f} square metres"
                     + (f" and the walls {r['wall_area_m2']:.1f} square metres." if r.get("wall_area_m2") else "."))
    else:
        parts.append("I could not measure the room size reliably; that is in the review list.")
    parts.append(f"{t['excluded_from_totals']} lines are left out of the totals and {len(p['review_queue'])} review notes "
                 f"are listed for the adjuster. The packet took {seconds:.0f} seconds to prepare.")
    return " ".join(parts)


def _session(sid: str, token: str | None) -> SweepSession:
    s = SESSIONS.get(sid)
    if s is None or not token or not secrets.compare_digest(token, s.token):
        raise HTTPException(status_code=403, detail="unknown sweep or bad token")
    return s


@app.post("/api/sweeps")
async def create_sweep(request: Request) -> dict:
    sid = f"{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:4]}"
    s = SweepSession(sid, request.headers.get("user-agent", "")[:200])
    SESSIONS[sid] = s
    return {"sweep_id": sid, "token": s.token}


@app.post("/api/frames/{sid}")
async def upload_frame(sid: str, request: Request, frame: UploadFile = File(...), ms: int = Form(...),
                       blur: float = Form(0), glare: float = Form(0), motion: float = Form(0),
                       orient: str = Form("")) -> dict:
    s = _session(sid, request.headers.get("x-token"))
    data = await frame.read()
    if len(data) > 8_000_000 or not data.startswith(b"\xff\xd8"):
        raise HTTPException(status_code=400, detail="frame must be a JPEG under 8 MB")
    rel = f"frames/f_{ms:09d}.jpg"
    (s.run.root / rel).write_bytes(data)
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise HTTPException(status_code=400, detail="frame could not be decoded")
    full_blur = float(cv2.Laplacian(cv2.resize(img, (640, int(640 * img.shape[0] / img.shape[1]))), cv2.CV_64F).var())
    entry = {"ms": ms, "path": rel, "w": img.shape[1], "h": img.shape[0], "blur_var": round(full_blur, 1),
             "glare_pct": glare, "motion": motion, "shelf": s.shelf}
    if orient:   # phone orientation at capture -> camera rotation, used by the room stage for the turn
        try:
            o = json.loads(orient)
            R = camera_to_world_from_device(float(o["a"]), float(o["b"]), float(o["g"]), float(o.get("s", 0)))
            entry.update(orient=o, R_wc=np.round(R, 5).tolist())
        except (ValueError, KeyError, TypeError):
            pass
    s.run.append_jsonl("frames/index.jsonl", entry)
    s.latest_frame = (ms, rel, full_blur)
    return {"ok": True}


@app.websocket("/ws/live/{sid}")
async def live_ws(websocket: WebSocket, sid: str) -> None:
    try:
        s = _session(sid, websocket.query_params.get("token"))
    except HTTPException:
        await websocket.close(code=1008)
        return
    await websocket.accept()
    s.ws, s.loop = websocket, asyncio.get_running_loop()
    await s.send({"type": "hello", "server_ms": s.now_ms()})
    settings = s.settings
    client = genai.Client(api_key=settings.google_api_key,
                          http_options=types.HttpOptions(api_version=settings.live_api_version))
    try:
        async with client.aio.live.connect(model=settings.live_model, config=live_config(settings.live_voice, settings.live_language)) as live:
            s.live = live
            await live.send_client_content(turns=types.Content(role="user", parts=[types.Part(
                text="[APP] The user has opened the app and the camera is on. Greet them and begin.")]), turn_complete=True)

            async def from_phone():
                while True:
                    msg = json.loads(await websocket.receive_text())
                    kind = msg.get("type")
                    if kind in ("audio", "video"):
                        s.last_input = time.monotonic()
                    if kind == "audio":
                        await live.send_realtime_input(audio=types.Blob(data=base64.b64decode(msg["data"]),
                                                                        mime_type="audio/pcm;rate=16000"))
                    elif kind == "video":
                        await live.send_realtime_input(video=types.Blob(data=base64.b64decode(msg["data"]),
                                                                        mime_type="image/jpeg"))
                    elif kind == "quality":
                        await s.on_quality(msg)
                    elif kind == "text":
                        await live.send_client_content(turns=types.Content(role="user", parts=[types.Part(text=msg["text"][:500])]),
                                                       turn_complete=True)
                    elif kind == "finish" and s.pipeline_started:
                        pass  # already finishing (agent called finish_sweep, or a second tap)
                    elif kind == "finish":
                        # The user tapped Finish: capture has already stopped on the phone. Record coverage gaps
                        # for the review queue, let the agent say one line, and build the packet.
                        s.coverage()
                        s.shelf = None
                        asyncio.create_task(s.finish())
                        try:
                            await s.tell_agent("[APP] The user tapped Finish and the camera is off. In one short "
                                               "sentence, say the packet is being prepared and you will read the "
                                               "summary shortly. Do not ask them to film anything else.", force=True)
                        except Exception:
                            pass

            async def from_gemini():
                while True:
                    async for resp in live.receive():
                        if resp.tool_call and resp.tool_call.function_calls:
                            replies = []
                            for fc in resp.tool_call.function_calls:
                                result = await s.handle_tool(fc.name, dict(fc.args or {}))
                                await s.send({"type": "tool", "name": fc.name, "args": dict(fc.args or {}), "result": result})
                                replies.append(types.FunctionResponse(id=fc.id, name=fc.name, response=result))
                            await live.send_tool_response(function_responses=replies)
                        c = resp.server_content
                        if not c:
                            continue
                        if c.interrupted:
                            await s.send({"type": "interrupted"})
                        if c.input_transcription and c.input_transcription.text:
                            await s.send({"type": "transcript", "who": "user", "text": c.input_transcription.text})
                        if c.output_transcription and c.output_transcription.text:
                            await s.send({"type": "transcript", "who": "agent", "text": c.output_transcription.text})
                        if c.model_turn and not c.interrupted:
                            for part in c.model_turn.parts or []:
                                if part.inline_data and part.inline_data.data:
                                    await s.send({"type": "audio", "data": base64.b64encode(part.inline_data.data).decode()})
                        if c.turn_complete:
                            await s.send({"type": "turn_complete"})

            phone = asyncio.create_task(from_phone())
            helpers = [asyncio.create_task(t()) for t in (from_gemini, s.quick_reader, s.keepalive)]
            gemini = helpers[0]
            done, _ = await asyncio.wait([phone, gemini], return_when=asyncio.FIRST_COMPLETED)
            if gemini in done and gemini.exception():
                # Live session ended (e.g. timeout). Keep the phone connected so the packet and summary still arrive.
                s.live = None
                await s.send({"type": "note", "text": f"Voice session ended ({str(gemini.exception())[:80]})."})
                await phone
            for t in helpers + [phone]:
                t.cancel()
    except WebSocketDisconnect:
        pass
    finally:
        s.live, s.ws = None, None


def _authorised(sid: str, request: Request) -> SweepSession:
    return _session(sid, request.cookies.get(f"tok_{sid}") or request.query_params.get("token"))


@app.get("/open/{sid}")
def open_report(sid: str, token: str, file: str = "report.html") -> RedirectResponse:
    _session(sid, token)
    if file not in ("report.html", "claim_packet.json"):
        raise HTTPException(status_code=404)
    resp = RedirectResponse(f"/runs/{sid}/{file}")
    resp.set_cookie(f"tok_{sid}", token, httponly=True, samesite="lax")
    return resp


@app.get("/runs/{sid}/{path:path}")
def run_file(sid: str, path: str, request: Request) -> FileResponse:
    s = _authorised(sid, request)
    target = (s.run.root / path).resolve()
    if s.run.root.resolve() not in target.parents or not target.is_file():
        raise HTTPException(status_code=404)
    return FileResponse(target)


@app.post("/api/upload")
async def upload_sweep(request: Request, shelves: list[UploadFile] = File(...), room: UploadFile | None = File(None),
                       country: str = Form("IN")) -> dict:
    """Upload mode (testing, or when a live sweep is not possible): one photo or video per shelf, optional room video."""
    if not shelves or len(shelves) > 30:
        raise HTTPException(status_code=400, detail="send 1-30 shelf files")
    sid = f"{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:4]}"
    s = SweepSession(sid, request.headers.get("user-agent", "")[:200])
    SESSIONS[sid] = s
    cc = country.upper() if country.upper() in LOCALES else s.settings.country
    meta = s.run.read_json("sweep.json")
    meta.update(country=cc, currency=locale_for(cc).currency)
    s.run.write_json("sweep.json", meta)
    shelf_data = [(f.filename or "file", await f.read()) for f in shelves]
    room_data = (room.filename or "room", await room.read()) if room is not None and room.filename else None
    counts = await asyncio.to_thread(s.ingest_upload, shelf_data, room_data)
    s.loop = asyncio.get_running_loop()
    asyncio.create_task(s.finish())
    return {"sweep_id": sid, "token": s.token, "frames": counts}


@app.get("/api/sweeps/{sid}/status")
def sweep_status(sid: str, token: str) -> dict:
    s = _session(sid, token)
    return {"stages": s.progress, "done": s.done_payload, "started": s.pipeline_started}


@app.get("/marker")
def marker() -> FileResponse:
    return FileResponse(Path(__file__).resolve().parent.parent / "assets" / "marker_10cm.pdf", media_type="application/pdf")


@app.get("/api/health")
def health() -> dict:
    s = get_settings()
    return {"ok": True, "country": s.country, "currency": s.locale.currency, "live_model": s.live_model,
            "keys": {"google": bool(s.google_api_key), "anthropic": bool(s.anthropic_api_key),
                     "serper": bool(s.serper_api_key), "google_books": bool(os.getenv("GOOGLE_BOOKS_API_KEY"))}}


NO_CACHE = {"Cache-Control": "no-store, max-age=0"}


@app.get("/")
def index() -> HTMLResponse:
    """The page is never cached, and the script URL carries the file's modification time, so a browser can never
    pair a new page with an old script (a stale cached copy showed the previous UI during testing)."""
    version = int((STATIC / "app.js").stat().st_mtime)
    html = (STATIC / "index.html").read_text().replace('src="/app.js"', f'src="/app.js?v={version}"')
    return HTMLResponse(html, headers=NO_CACHE)


@app.get("/app.js")
def js() -> FileResponse:
    return FileResponse(STATIC / "app.js", media_type="text/javascript", headers=NO_CACHE)
