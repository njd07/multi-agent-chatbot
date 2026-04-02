"""FastAPI server with WebSocket for live council streaming to web frontend.

Supports:
  python server.py            → local only (http://localhost:8000)
  python server.py --ngrok    → local + public ngrok tunnel
"""

import asyncio
import json
import sys
import threading
from pathlib import Path
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

# Ensure council modules can be imported
sys.path.insert(0, str(Path(__file__).parent))

import display as display_module
from council import Council


app = FastAPI(title="Council — Multi-Agent Evolutionary Debate System")

# Serve static files from web/ directory
WEB_DIR = Path(__file__).parent / "web"
if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


@app.get("/")
async def index():
    """Serve the main page."""
    return FileResponse(str(WEB_DIR / "index.html"))


@app.get("/favicon.ico")
async def favicon():
    """Serve favicon to prevent browser 404."""
    favicon_path = WEB_DIR / "favicon.svg"
    if favicon_path.exists():
        return FileResponse(str(favicon_path), media_type="image/svg+xml")
    return FileResponse(str(WEB_DIR / "index.html"))  # fallback


def run_council_with_events(question: str, generations: int, event_queue: asyncio.Queue, loop):
    """
    Run the council in a background thread, pushing events to the async queue.
    Monkey-patches the display module so all council output becomes WebSocket events.
    """

    def send_event(event_type: str, data: dict):
        """Thread-safe event sender."""
        event = {"type": event_type, **data}
        asyncio.run_coroutine_threadsafe(event_queue.put(event), loop)

    # --- Monkey-patch display functions to emit events ---
    original_funcs = {}

    def patch(name, replacement):
        original_funcs[name] = getattr(display_module, name)
        setattr(display_module, name, replacement)

    # Phase headers
    patch("phase_header", lambda phase_num, name, gen=0, total_gens=0:
        send_event("phase", {"phase": str(phase_num), "name": name, "gen": gen, "total_gens": total_gens}))

    # Agent generation
    patch("agent_generating_start", lambda name, emoji:
        send_event("agent_start", {"name": name, "emoji": emoji}))

    patch("agent_generating_done", lambda name, emoji, response:
        send_event("agent_done", {"name": name, "emoji": emoji, "response": response}))

    patch("agent_generating_stream_line", lambda name, emoji, text:
        send_event("agent_stream", {"name": name, "emoji": emoji, "snippet": text[:80]}))

    patch("agent_generating_token", lambda token: None)

    # Response summaries
    patch("show_all_responses", lambda responses:
        send_event("all_responses", {"responses": [
            {"emoji": e, "name": n, "response": r} for e, n, r in responses
        ]}))

    # Embedding analysis
    patch("show_info", lambda msg:
        send_event("info", {"message": msg}))

    patch("show_diversity_score", lambda score:
        send_event("diversity", {"score": score}))

    patch("show_similarity_matrix", lambda names, matrix:
        send_event("similarity_matrix", {
            "names": names,
            "matrix": [[round(v, 3) for v in row] for row in matrix]
        }))

    patch("show_redundant_pairs", lambda pairs:
        send_event("redundant_pairs", {
            "pairs": [{"a": a, "b": b, "sim": round(s, 3)} for a, b, s in pairs]
        }))

    patch("show_clusters", lambda clusters:
        send_event("clusters", {"clusters": clusters}))

    # Evaluation
    patch("eval_start", lambda name, emoji:
        send_event("eval_start", {"name": name, "emoji": emoji}))

    patch("eval_done", lambda name, emoji, scores:
        send_event("eval_done", {"name": name, "emoji": emoji, "scores": scores}))

    patch("show_evaluator_weights", lambda report:
        send_event("evaluator_weights", {
            "report": [{"name": n, "weight": w, "std_dev": s, "verdict": v}
                       for n, w, s, v in report]
        }))

    # Standings and elimination
    patch("show_standings", lambda standings, highlight_last=True:
        send_event("standings", {
            "standings": [{"emoji": e, "name": n, "score": round(s, 2)}
                          for e, n, s in standings],
            "highlight_last": highlight_last
        }))

    patch("show_elimination", lambda name, emoji, reason:
        send_event("elimination", {"name": name, "emoji": emoji, "reason": reason}))

    # Mutation
    patch("show_mutation", lambda name, traits, parents:
        send_event("mutation", {"name": name, "traits": traits, "parents": parents}))

    # Synthesis
    patch("show_synthesis_start", lambda:
        send_event("synthesis_start", {}))

    patch("show_final_answer", lambda answer, top, runner, stats:
        send_event("final_answer", {
            "answer": answer, "top_agent": top, "runner_up": runner, "stats": stats
        }))

    patch("show_error", lambda msg:
        send_event("error", {"message": msg}))

    # --- Run the council ---
    try:
        council = Council()
        council.run(question, generations=generations)
        send_event("done", {})
    except Exception as e:
        send_event("error", {"message": str(e)})
    finally:
        # Restore original display functions
        for name, func in original_funcs.items():
            setattr(display_module, name, func)


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    """WebSocket endpoint for live council streaming."""
    await ws.accept()

    try:
        while True:
            # Receive question from client
            data = await ws.receive_json()
            question = data.get("question", "").strip()
            generations = data.get("generations", 2)

            if not question:
                await ws.send_json({"type": "error", "message": "Empty question"})
                continue

            # Create event queue
            event_queue = asyncio.Queue()
            loop = asyncio.get_event_loop()

            # Run council in background thread
            thread = threading.Thread(
                target=run_council_with_events,
                args=(question, generations, event_queue, loop),
                daemon=True,
            )
            thread.start()

            # Stream events to client
            while True:
                try:
                    event = await asyncio.wait_for(event_queue.get(), timeout=180)
                    await ws.send_json(event)
                    if event.get("type") in ("done", "error"):
                        break
                except asyncio.TimeoutError:
                    await ws.send_json({"type": "error", "message": "Council timed out"})
                    break

    except WebSocketDisconnect:
        pass
    except Exception as e:
        try:
            await ws.send_json({"type": "error", "message": str(e)})
        except Exception:
            pass


if __name__ == "__main__":
    import uvicorn

    use_ngrok = "--ngrok" in sys.argv
    port = 8000

    print("\n  🧠 Council Web Server starting...")
    print(f"  📡 Local:  http://localhost:{port}")

    if use_ngrok:
        try:
            from pyngrok import ngrok

            # Start ngrok tunnel
            public_url = ngrok.connect(port, "http")
            print(f"  🌐 Public: {public_url}")
            print(f"\n  📋 Share this URL with friends: {public_url}")
            print("  ⚠️  Anyone with this URL can use your Council (your GPU does the work)\n")
        except Exception as e:
            print(f"\n  ❌ ngrok failed: {e}")
            print("  💡 Run: ngrok config add-authtoken <YOUR_TOKEN>")
            print("     Get token from: https://dashboard.ngrok.com/get-started/your-authtoken\n")
    else:
        print(f"  🔗 For public access, run: python server.py --ngrok\n")

    uvicorn.run(app, host="0.0.0.0", port=port)
