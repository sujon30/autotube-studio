import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from agent_runtime import GEMINI_MODEL, resolve_api_key, route_agents_with_gemini
from engine_manager import ENGINE_CATALOG, EngineManager
from meeting_store import MeetingStore

BASE_DIR = Path(__file__).resolve().parent
manager = EngineManager(BASE_DIR)
store = MeetingStore(BASE_DIR, [e["id"] for e in ENGINE_CATALOG])

STANDUP_ROTATION = ["yt-audit", "yt-plan", "yt-viral", "yt-script", "yt-seo", "yt-package"]
_standup_index = 0


async def _run_proactive_tick(agent_ids: list[str], api_key_override: Optional[str] = None) -> list[dict[str, Any]]:
    """Have selected agents post proactive updates about the saved YouTube channel."""
    channel = store.get_channel()
    created: list[dict[str, Any]] = []
    for aid in agent_ids:
        meta = manager.get_engine(aid)
        store.set_agent_state(aid, "thinking", "Analyzing channel...")
        try:
            prompt = (
                f"Give a proactive, high-impact update or next-step recommendation for the channel "
                f"'{channel.get('name')}' ({channel.get('niche')}) based on your specialty."
            )
            res = await manager.run_agent(
                engine_id=aid,
                prompt=prompt,
                channel_profile=channel,
                language_pref="bilingual",
                api_key_override=api_key_override,
                meeting_mode=True,
            )
            store.set_agent_state(aid, "done", res["spoken_reply"])
            msg = store.add_message(
                sender_id=aid,
                sender_name=meta["name"],
                sender_role=meta["bn_role"],
                text=res["reply"],
                spoken_text=res["spoken_reply"],
                kind="auto_standup",
            )
            created.append(msg)
        except Exception as exc:
            store.set_agent_state(aid, "idle", f"Standby ({exc})")
    return created


async def _autonomous_channel_loop() -> None:
    """Background loop: while server is awake, an agent posts a channel check-in every 10 minutes."""
    global _standup_index
    await asyncio.sleep(20)
    while True:
        try:
            aid = STANDUP_ROTATION[_standup_index % len(STANDUP_ROTATION)]
            _standup_index += 1
            await _run_proactive_tick([aid])
        except Exception:
            pass
        await asyncio.sleep(600)


@asynccontextmanager
async def lifespan(_: FastAPI):
    task = asyncio.create_task(_autonomous_channel_loop())
    try:
        yield
    finally:
        task.cancel()


app = FastAPI(title="AutoTube AI Studio", version="2.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class RunRequest(BaseModel):
    engine_id: str
    prompt: str = ""
    context: dict[str, Any] = Field(default_factory=dict)
    language: str = "bilingual"
    gemini_key: Optional[str] = None


class ChannelProfileRequest(BaseModel):
    name: str = ""
    handle: str = ""
    niche: str = ""
    audience: str = ""
    language: str = ""
    goals: str = ""
    voice_notes: str = ""


class MeetingCommandRequest(BaseModel):
    command: str
    target_agent: str = "auto"
    language: str = "bilingual"
    gemini_key: Optional[str] = None


class StandupRequest(BaseModel):
    gemini_key: Optional[str] = None


@app.get("/api/health")
def health():
    gemini_ready = bool(resolve_api_key())
    return {
        "ok": True,
        "app": "AutoTube AI Studio",
        "model": GEMINI_MODEL,
        "gemini_configured": gemini_ready,
        "mode": "gemini-3.5-flash-lite" if gemini_ready else "offline-rules",
        "agents_count": len(ENGINE_CATALOG),
        "auto_loop": True,
    }


@app.get("/api/engines")
def engines():
    gemini_ready = bool(resolve_api_key())
    items = manager.list_engines(gemini_ready=gemini_ready)
    for item in items:
        item["live"] = store.agent_states.get(item["id"], {})
    return {"count": len(items), "engines": items}


@app.post("/api/run")
async def run_engine(req: RunRequest):
    try:
        res = await manager.run_agent(
            engine_id=req.engine_id,
            prompt=req.prompt,
            context=req.context,
            channel_profile=store.get_channel(),
            language_pref=req.language,
            api_key_override=req.gemini_key,
            meeting_mode=False,
        )
        store.set_agent_state(req.engine_id, "done", res["spoken_reply"])
        return {"engine_id": req.engine_id, "result": res}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Agent failed: {exc}") from exc


@app.get("/api/channel")
def get_channel():
    return {"channel": store.get_channel()}


@app.post("/api/channel")
def save_channel(req: ChannelProfileRequest):
    updated = store.update_channel(req.model_dump())
    store.add_message(
        sender_id="director",
        sender_name="Meeting Director",
        sender_role="AutoTube Lead",
        text=f"চ্যানেল প্রোফাইল আপডেট হয়েছে: {updated.get('name')} ({updated.get('niche')})। সব এজেন্ট এখন এই তথ্য অনুযায়ী কাজ করবে।",
        spoken_text=f"চ্যানেল প্রোফাইল আপডেট হয়েছে: {updated.get('name')}।",
        kind="director",
    )
    return {"channel": updated}


@app.get("/api/meeting/feed")
def meeting_feed():
    return {
        "feed": store.feed,
        "agent_states": store.agent_states,
        "channel": store.get_channel(),
        "gemini_configured": bool(resolve_api_key()),
    }


@app.post("/api/meeting/command")
async def meeting_command(req: MeetingCommandRequest):
    cmd = (req.command or "").strip()
    if not cmd:
        raise HTTPException(status_code=400, detail="Command cannot be empty.")

    user_msg = store.add_message(
        sender_id="creator",
        sender_name="You (Creator)",
        sender_role="Channel Owner",
        text=cmd,
        spoken_text=cmd,
        kind="user",
    )

    api_key = resolve_api_key(req.gemini_key)
    if req.target_agent and req.target_agent != "auto":
        manager.get_engine(req.target_agent)
        selected_ids = [req.target_agent]
    else:
        selected_ids = await route_agents_with_gemini(cmd, ENGINE_CATALOG, api_key)

    for aid in selected_ids:
        store.set_agent_state(aid, "thinking", f"Working on: {cmd[:60]}")

    async def _run_one(aid: str):
        meta = manager.get_engine(aid)
        try:
            res = await manager.run_agent(
                engine_id=aid,
                prompt=cmd,
                channel_profile=store.get_channel(),
                language_pref=req.language,
                api_key_override=req.gemini_key,
                meeting_mode=True,
            )
            store.set_agent_state(aid, "speaking", res["spoken_reply"])
            return store.add_message(
                sender_id=aid,
                sender_name=meta["name"],
                sender_role=meta["bn_role"],
                text=res["reply"],
                spoken_text=res["spoken_reply"],
                kind="agent",
            )
        except Exception as exc:
            store.set_agent_state(aid, "idle", f"Error: {exc}")
            return store.add_message(
                sender_id=aid,
                sender_name=meta["name"],
                sender_role=meta["bn_role"],
                text=f"দুঃখিত, এই মুহূর্তে উত্তর তৈরি করা যায়নি: {exc}",
                spoken_text="দুঃখিত, এই মুহূর্তে উত্তর তৈরি করা যায়নি।",
                kind="agent",
            )

    replies = await asyncio.gather(*[_run_one(aid) for aid in selected_ids])
    return {
        "user_message": user_msg,
        "selected_agents": selected_ids,
        "replies": list(replies),
        "agent_states": store.agent_states,
    }


@app.post("/api/meeting/standup")
async def trigger_standup(req: StandupRequest):
    messages = await _run_proactive_tick(["yt-audit", "yt-plan", "yt-viral"], api_key_override=req.gemini_key)
    return {"count": len(messages), "messages": messages, "agent_states": store.agent_states}


@app.post("/api/meeting/clear")
def clear_meeting():
    store.clear_feed()
    return {"ok": True, "feed": store.feed}


@app.get("/")
def home():
    return FileResponse(BASE_DIR / "web" / "index.html")


@app.get("/manifest.json")
def manifest():
    return FileResponse(BASE_DIR / "web" / "manifest.json")


@app.get("/sw.js")
def service_worker():
    return FileResponse(BASE_DIR / "web" / "sw.js", media_type="application/javascript")


@app.get("/health")
def health_alias():
    return {"ok": True}
