import asyncio
import os
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from agent_runtime import GEMINI_MODEL, resolve_api_key, route_agents_with_gemini
from engine_manager import ENGINE_CATALOG, EngineManager
from master_agent import MasterAgent
from meeting_store import MeetingStore

BASE_DIR = Path(__file__).resolve().parent
manager = EngineManager(BASE_DIR)
store = MeetingStore(BASE_DIR, [e["id"] for e in ENGINE_CATALOG])
master = MasterAgent(BASE_DIR, manager, store)
manager.lesson_provider = master.relevant_lessons

STANDUP_ROTATION = ["yt-audit", "yt-plan", "yt-viral", "yt-script", "yt-seo", "yt-package"]
_standup_index = 0

# Agent check-ins call Gemini on a timer, so they spend API quota even when nobody is using the app.
# AUTO_LOOP_ENABLED=0 turns them off; AUTO_LOOP_MINUTES sets the interval (default 10).
AUTO_LOOP_ENABLED = os.getenv("AUTO_LOOP_ENABLED", "1").strip().lower() in {"1", "true", "yes", "on"}
try:
    AUTO_LOOP_MINUTES = max(1, int(os.getenv("AUTO_LOOP_MINUTES", "10")))
except ValueError:
    AUTO_LOOP_MINUTES = 10

# Master self-check runs on its own timer. It makes no Gemini calls, so it costs no quota.
try:
    MASTER_CHECK_MINUTES = max(1, int(os.getenv("MASTER_CHECK_MINUTES", "15")))
except ValueError:
    MASTER_CHECK_MINUTES = 15

MASTER_WORDS = ("master", "মাস্টার", "diagnose", "সিস্টেম", "ত্রুটি", "error", "কাজ করছে না", "সমস্যা", "মেরামত")
REPORT_WORDS = ("report", "রিপোর্ট", "status", "স্ট্যাটাস", "সবার অবস্থা")
TEACH_PREFIXES = ("শেখো:", "শেখাও:", "learn:", "teach:")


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
            master.record_error(f"standup:{aid}", exc)
            store.set_agent_state(aid, "idle", f"Standby ({exc})")
    return created


async def _master_check_loop() -> None:
    """Master self-check: repairs stuck state and tidies lessons. No Gemini calls."""
    await asyncio.sleep(15)
    while True:
        try:
            master.background_tick()
        except Exception as exc:
            master.record_error("master:tick", exc)
        await asyncio.sleep(MASTER_CHECK_MINUTES * 60)


async def _autonomous_channel_loop() -> None:
    """Background loop: while server is awake, an agent posts a channel check-in every AUTO_LOOP_MINUTES."""
    global _standup_index
    await asyncio.sleep(20)
    while True:
        try:
            aid = STANDUP_ROTATION[_standup_index % len(STANDUP_ROTATION)]
            _standup_index += 1
            await _run_proactive_tick([aid])
        except Exception as exc:
            master.record_error("autoloop", exc)
        await asyncio.sleep(AUTO_LOOP_MINUTES * 60)


@asynccontextmanager
async def lifespan(_: FastAPI):
    tasks = [asyncio.create_task(_master_check_loop())]
    if AUTO_LOOP_ENABLED:
        tasks.append(asyncio.create_task(_autonomous_channel_loop()))
    try:
        yield
    finally:
        for task in tasks:
            task.cancel()
        for task in tasks:
            with suppress(asyncio.CancelledError):
                await task


app = FastAPI(title="AutoTube AI Studio", version="2.1.0", lifespan=lifespan)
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


class HealRequest(BaseModel):
    actions: Optional[list[str]] = None


class AskRequest(BaseModel):
    question: str = ""
    gemini_key: Optional[str] = None


class TeachRequest(BaseModel):
    instruction: str


class FeedbackRequest(BaseModel):
    message_id: str
    score: int
    note: str = ""


def _master_message(reply_text: str, spoken: str, kind: str = "master"):
    return store.add_message(
        sender_id="master",
        sender_name="Master AI",
        sender_role="মাস্টার এজেন্ট",
        text=reply_text,
        spoken_text=spoken,
        kind=kind,
    )


@app.get("/api/health")
def health():
    gemini_ready = bool(resolve_api_key())
    return {
        "ok": True,
        "app": "AutoTube AI Studio",
        "model": GEMINI_MODEL,
        "gemini_configured": gemini_ready,
        "mode": GEMINI_MODEL if gemini_ready else "offline-rules",
        "agents_count": len(ENGINE_CATALOG),
        "auto_loop": AUTO_LOOP_ENABLED,
        "auto_loop_minutes": AUTO_LOOP_MINUTES,
        "master_check_minutes": MASTER_CHECK_MINUTES,
    }


@app.get("/api/engines")
def engines():
    gemini_ready = bool(resolve_api_key())
    items = manager.list_engines(gemini_ready=gemini_ready)
    for item in items:
        item["live"] = store.agent_states.get(item["id"], {})
    return {
        "count": len(items),
        "engines": items,
        "master": {"id": "master", "name": "Master AI", "bn_role": "মাস্টার এজেন্ট", "kind": "master"},
    }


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
        master.record_error(f"run:{req.engine_id}", exc)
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
        text=f"চ্যানেল প্রোফাইল আপডেট হয়েছে: {updated.get('name')} ({updated.get('niche')})। সব এজেন্ট এখন এই তথ্য অনুযায়ী কাজ করবে।",
        spoken_text=f"চ্যানেল প্রোফাইল আপডেট হয়েছে: {updated.get('name')}।",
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
    low = cmd.lower()

    # Teach the master a standing instruction: "শেখো: ...".
    teach = next((p for p in TEACH_PREFIXES if low.startswith(p)), None)
    if teach:
        try:
            lesson = master.add_lesson(cmd[len(teach):], source="chat")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        text = f"শিখে নিলাম: {lesson['text']}\nএখন থেকে সব এজেন্ট এই নির্দেশনা মেনে কাজ করবে।"
        msg = _master_message(text, "শিখে নিলাম।", kind="master")
        return {"user_message": user_msg, "selected_agents": ["master"], "replies": [msg], "agent_states": store.agent_states}

    # Master: diagnose, self-repair, explain, answer.
    if req.target_agent == "master" or any(w in low for w in MASTER_WORDS):
        res = await master.ask(cmd, api_key)
        msg = _master_message(res["reply"], res["spoken_reply"])
        return {"user_message": user_msg, "selected_agents": ["master"], "replies": [msg], "agent_states": store.agent_states, "master": res}

    if any(w in low for w in REPORT_WORDS):
        text = master.report_text()
        msg = _master_message(text, text[:300])
        return {"user_message": user_msg, "selected_agents": ["master"], "replies": [msg], "agent_states": store.agent_states}

    if req.target_agent and req.target_agent != "auto":
        try:
            manager.get_engine(req.target_agent)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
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
            master.record_error(f"meeting:{aid}", exc)
            store.set_agent_state(aid, "idle", f"Error: {exc}")
            return store.add_message(
                sender_id=aid,
                sender_name=meta["name"],
                sender_role=meta["bn_role"],
                text=f"দুঃখিত, এই মুহূর্তে উত্তর তৈরি করা যায়নি: {exc}",
                spoken_text="দুঃখিত, এই মুহূর্তে উত্তর তৈরি করা যায়নি।",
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


# ---------- Master AI ----------

@app.get("/api/master/diagnose")
def master_diagnose():
    return master.diagnose()


@app.post("/api/master/heal")
def master_heal(req: HealRequest):
    return master.heal(req.actions)


@app.post("/api/master/ask")
async def master_ask(req: AskRequest):
    return await master.ask(req.question, resolve_api_key(req.gemini_key))


@app.get("/api/master/report")
def master_report():
    return master.report()


@app.post("/api/master/teach")
def master_teach(req: TeachRequest):
    try:
        return {"lesson": master.add_lesson(req.instruction, source="api")}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/master/lessons")
def master_lessons():
    return {"count": len(master.kb["lessons"]), "lessons": master.kb["lessons"]}


@app.post("/api/master/feedback")
def master_feedback(req: FeedbackRequest):
    try:
        return {"feedback": master.record_feedback(req.message_id, req.score, req.note)}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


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
