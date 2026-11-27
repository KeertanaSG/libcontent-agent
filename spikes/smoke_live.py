"""End-to-end smoke test of the live server without a phone.

Starts from a running server (uvicorn app.server:app --port 8080), creates a sweep, talks to the agent by text,
uploads real frames from a recorded clip while "on shelf A1", asks it to finish, and waits for the packet + summary.

  uv run python spikes/smoke_live.py --frames runs/mixkit_50729/frames --base http://127.0.0.1:8080
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

import httpx
import websockets


async def main(args) -> None:
    async with httpx.AsyncClient(base_url=args.base, timeout=60) as http:
        sweep = (await http.post("/api/sweeps")).json()
        sid, token = sweep["sweep_id"], sweep["token"]
        print("sweep", sid)
        url = args.base.replace("http", "ws") + f"/ws/live/{sid}?token={token}"
        async with websockets.connect(url, max_size=None) as ws:
            state = {"offset": 0.0, "tools": [], "agent": "", "done": None, "t0": time.perf_counter()}

            async def reader():
                async for raw in ws:
                    m = json.loads(raw)
                    if m["type"] == "hello":
                        state["offset"] = m["server_ms"] - (time.perf_counter() - state["t0"]) * 1000
                    elif m["type"] == "tool":
                        state["tools"].append(m["name"]); print(f"  TOOL {m['name']} {m['args']} -> {m['result']}")
                    elif m["type"] == "transcript" and m["who"] == "agent":
                        state["agent"] += m["text"]
                    elif m["type"] == "turn_complete" and state["agent"]:
                        print("  AGENT:", state["agent"].strip()[:300]); state["agent"] = ""
                    elif m["type"] in ("note", "pipeline"):
                        print(" ", m["type"].upper(), m.get("text") or m.get("stage"), m.get("error", ""))
                    elif m["type"] == "done":
                        state["done"] = m; print("  DONE in", m["seconds"], "s\n  SUMMARY:", m["summary"])

            rd = asyncio.create_task(reader())

            async def user(text, wait=8):
                print("USER:", text); await ws.send(json.dumps({"type": "text", "text": text})); await asyncio.sleep(wait)

            def now_ms():
                return int((time.perf_counter() - state["t0"]) * 1000 + state["offset"])

            await asyncio.sleep(8)
            await user("Hi. I'm in India, rupees is fine. The marker is on the shelf. Ready.")
            await user("OK, starting with the first bookcase, top shelf now.", wait=8)
            for f in sorted(Path(args.frames).glob("f_*.jpg")):
                await http.post(f"/api/frames/{sid}", headers={"x-token": token},
                                files={"frame": ("f.jpg", f.read_bytes(), "image/jpeg")},
                                data={"ms": str(now_ms()), "blur": "500", "glare": "0", "motion": "5"})
                await asyncio.sleep(0.3)
            await user("Done with that shelf. That framed picture on the wall is just a print. That was the only shelf.", wait=10)
            await user("I've done the turn around the room already. Please finish the sweep now.", wait=5)
            for _ in range(int(args.timeout)):
                if state["done"]:
                    break
                await asyncio.sleep(1)
            rd.cancel()
            print("tools called:", state["tools"])
            print("report:", args.base + state["done"]["report"] if state["done"] else "NOT DONE")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", default="runs/mixkit_50729/frames")
    ap.add_argument("--base", default="http://127.0.0.1:8080")
    ap.add_argument("--timeout", type=float, default=400)
    asyncio.run(main(ap.parse_args()))
