import json
import os
from typing import Any, Optional
import httpx

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
GEMINI_API_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"


def resolve_api_key(override_key: Optional[str] = None) -> str:
    """Return request-level key if provided, otherwise environment GEMINI_API_KEY."""
    key = (override_key or "").strip()
    if key:
        return key
    return (os.getenv("GEMINI_API_KEY") or "").strip()


async def call_gemini(
    system_prompt: str,
    user_prompt: str,
    api_key: str,
    temperature: float = 0.6,
    max_output_tokens: int = 1600,
) -> str:
    """Call the Gemini REST API (GEMINI_MODEL) asynchronously using httpx."""
    if not api_key:
        raise ValueError("GEMINI_API_KEY is not configured.")

    url = GEMINI_API_URL.format(model=GEMINI_MODEL)
    payload: dict[str, Any] = {
        "system_instruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": {
            "temperature": temperature,
            "maxOutputTokens": max_output_tokens,
        },
    }

    async with httpx.AsyncClient(timeout=45.0) as client:
        resp = await client.post(url, params={"key": api_key}, json=payload)

    if resp.status_code >= 400:
        detail = resp.text[:400]
        raise RuntimeError(f"Gemini API error ({resp.status_code}): {detail}")

    data = resp.json()
    candidates = data.get("candidates") or []
    if not candidates:
        raise RuntimeError("Gemini returned no candidates.")

    parts = candidates[0].get("content", {}).get("parts") or []
    text = "\n".join(p.get("text", "") for p in parts if p.get("text")).strip()
    if not text:
        raise RuntimeError("Gemini returned an empty response.")
    return text


def route_agents_offline(command: str, all_ids: list[str]) -> list[str]:
    """Deterministic keyword router for Bangla + English commands when offline or as fallback."""
    low = (command or "").lower()
    if any(w in low for w in ["all", "team", "standup", "everyone", "সবাই", "টিম", "মিটিং", "সব"]):
        return ["yt-audit", "yt-plan", "yt-script", "yt-seo"]

    mapping = [
        ("yt-audit", ["audit", "channel", "review", "grow", "অডিট", "চ্যানেল", "গ্রো", "সমস্যা"]),
        ("yt-script", ["script", "hook", "intro", "story", "স্ক্রিপ্ট", "হুক", "ভিডিও বানাবো", "লিখে দাও"]),
        ("yt-package", ["title", "thumbnail", "ctr", "টাইটেল", "থাম্বনেইল", "শিরোনাম"]),
        ("yt-seo", ["seo", "tag", "description", "keyword", "ট্যাগ", "ডিসক্রিপশন", "এসইও", "সার্চ"]),
        ("yt-plan", ["plan", "schedule", "calendar", "weekly", "প্ল্যান", "রুটিন", "সপ্তাহ", "কবে"]),
        ("yt-shorts", ["short", "reel", "clip", "শর্টস", "শর্ট", "ক্লিপ"]),
        ("yt-viral", ["viral", "competitor", "trend", "median", "ভাইরাল", "ট্রেন্ড", "কম্পিটিটর"]),
        ("yt-comment", ["comment", "reply", "audience", "কমেন্ট", "রিপ্লাই", "উত্তর"]),
        ("yt-retention", ["retention", "drop", "watch time", "csv", "রিটেনশন", "ওয়াচ টাইম"]),
        ("yt-chapters", ["chapter", "timestamp", "অধ্যায়", "চ্যাপ্টার", "টাইমস্ট্যাম্প"]),
        ("yt-edit", ["edit", "dead air", "cut", "srt", "filler", "এডিট", "কাট"]),
    ]
    chosen = [eid for eid, keys in mapping if any(k in low for k in keys)]
    if not chosen:
        chosen = ["yt-audit", "yt-script", "yt-seo"]
    return [eid for eid in chosen if eid in all_ids][:4]


async def route_agents_with_gemini(
    command: str,
    agent_catalog: list[dict[str, str]],
    api_key: str,
) -> list[str]:
    """Use Gemini (GEMINI_MODEL) as Meeting Director to pick 1-4 best agents for the user's command."""
    all_ids = [a["id"] for a in agent_catalog]
    if not api_key:
        return route_agents_offline(command, all_ids)

    catalog_text = "\n".join(f"- {a['id']}: {a['name']} ({a['bn_role']}) - {a['description']}" for a in agent_catalog)
    sys_prompt = (
        "You are the Meeting Director of AutoTube AI Studio. "
        "Given a creator's command in Bangla or English, select 1 to 4 most relevant agent IDs from the catalog. "
        "Return ONLY a JSON array of agent IDs, e.g. [\"yt-script\", \"yt-seo\"]."
    )
    user_prompt = f"Catalog:\n{catalog_text}\n\nCreator command: {command}"

    try:
        raw = await call_gemini(sys_prompt, user_prompt, api_key, temperature=0.1, max_output_tokens=150)
        start = raw.find("[")
        end = raw.rfind("]")
        if start != -1 and end != -1:
            parsed = json.loads(raw[start : end + 1])
            valid = [x for x in parsed if isinstance(x, str) and x in all_ids]
            if valid:
                return valid[:4]
    except Exception:
        pass
    return route_agents_offline(command, all_ids)
