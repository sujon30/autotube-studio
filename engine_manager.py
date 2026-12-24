from pathlib import Path
import importlib.util
import json
import re
import statistics
import tempfile
from typing import Any, Optional

from agent_runtime import call_gemini, resolve_api_key

ENGINE_CATALOG = [
    {
        "id": "yt-audit",
        "name": "Channel Audit",
        "bn_role": "চ্যানেল অডিটর",
        "avatar": "🔍",
        "color": "#38bdf8",
        "description": "Channel checklist, bottleneck finder and evidence-based audit",
    },
    {
        "id": "yt-script",
        "name": "Script Writer",
        "bn_role": "স্ক্রিপ্ট ও হুক স্পেশালিস্ট",
        "avatar": "✍️",
        "color": "#a78bfa",
        "description": "Draft a script outline, retention beats and high-CTR hooks",
    },
    {
        "id": "yt-package",
        "name": "Title & Thumbnail",
        "bn_role": "টাইটেল ও থাম্বনেইল আর্কিটেক্ট",
        "avatar": "🎨",
        "color": "#fb7185",
        "description": "Lint title & thumbnail pairing for mobile CTR",
    },
    {
        "id": "yt-seo",
        "name": "YouTube SEO",
        "bn_role": "এসইও ও সার্চ এক্সপার্ট",
        "avatar": "📈",
        "color": "#34d399",
        "description": "Draft searchable descriptions, queries and relevant tags",
    },
    {
        "id": "yt-plan",
        "name": "Content Planner",
        "bn_role": "কনটেন্ট প্ল্যানার",
        "avatar": "📅",
        "color": "#fbbf24",
        "description": "Build a realistic weekly publishing and growth calendar",
    },
    {
        "id": "yt-shorts",
        "name": "Shorts Finder",
        "bn_role": "শর্টস স্ট্র্যাটেজিস্ট",
        "avatar": "⚡",
        "color": "#f472b6",
        "description": "Find self-contained viral short segments and hooks",
    },
    {
        "id": "yt-viral",
        "name": "Viral Research",
        "bn_role": "ভাইরাল রিসার্চার",
        "avatar": "🚀",
        "color": "#f97316",
        "description": "Compare videos against channel median and spot outlier topics",
    },
    {
        "id": "yt-retention",
        "name": "Retention Analyzer",
        "bn_role": "রিটেনশন অ্যানালিস্ট",
        "avatar": "📊",
        "color": "#2dd4bf",
        "description": "Analyze audience-retention CSV drops and pacing",
    },
    {
        "id": "yt-edit",
        "name": "Edit Decision List",
        "bn_role": "ভিডিও এডিট ডিরেক্টর",
        "avatar": "🎬",
        "color": "#60a5fa",
        "description": "Find dead air, filler and repeated starts in transcript",
    },
    {
        "id": "yt-chapters",
        "name": "Chapter Generator",
        "bn_role": "চ্যাপ্টার ম্যানেজার",
        "avatar": "⏱️",
        "color": "#818cf8",
        "description": "Create clean chapter timestamps from transcript",
    },
    {
        "id": "yt-comment",
        "name": "Comment Manager",
        "bn_role": "কমিউনিটি ম্যানেজার",
        "avatar": "💬",
        "color": "#4ade80",
        "description": "Triage audience comments and draft engaging replies",
    },
]

ENGINE_MAP = {e["id"]: e for e in ENGINE_CATALOG}


def _clean_for_speech(text: str) -> str:
    """Strip markdown formatting so TTS reads responses naturally."""
    cleaned = re.sub(r"[`*_#>]+", "", text)
    cleaned = re.sub(r"\n{2,}", ". ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned[:350]


class EngineManager:
    def __init__(self, root: Path):
        self.root = root
        self.skills = root / "skills"
        self.voice_template = root / "templates" / "voice.md"
        # Set by main.py: returns the creator's relevant standing instructions for a query.
        self.lesson_provider = None

    def _lessons_for(self, query: str) -> list[str]:
        if self.lesson_provider is None:
            return []
        try:
            return list(self.lesson_provider(query))
        except Exception:
            return []

    def list_engines(self, gemini_ready: bool = False) -> list[dict[str, Any]]:
        mode = "gemini-3.5-flash-lite" if gemini_ready else "rules/offline"
        return [{**item, "mode": mode} for item in ENGINE_CATALOG]

    def get_engine(self, engine_id: str) -> dict[str, Any]:
        if engine_id not in ENGINE_MAP:
            raise KeyError(f"Unknown engine: {engine_id}")
        return ENGINE_MAP[engine_id]

    def _load(self, rel: str, name: str):
        path = self.skills / rel / name
        spec = importlib.util.spec_from_file_location("autotube_" + path.stem, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def _read_skill_doc(self, engine_id: str) -> str:
        skill_file = self.skills / engine_id / "SKILL.md"
        if skill_file.exists():
            return skill_file.read_text(encoding="utf-8")[:4000]
        return ""

    def _read_voice_doc(self) -> str:
        if self.voice_template.exists():
            return self.voice_template.read_text(encoding="utf-8")[:1500]
        return ""

    def run_rules(self, engine_id: str, prompt: str, context: dict[str, Any]) -> dict[str, Any]:
        """Run deterministic Python tools / rule-based fallback for any of the 11 engines."""
        self.get_engine(engine_id)
        p = (prompt or "").strip()
        c = context or {}

        if engine_id == "yt-package":
            title = c.get("title") or p
            thumb = c.get("thumbnail", "")
            if not title:
                raise ValueError("Enter a video title.")
            m = self._load("yt-package", "title.py")
            return m.check(title, thumb)

        if engine_id == "yt-script":
            idea = p or c.get("idea", "")
            if not idea:
                raise ValueError("Enter a video idea.")
            hooks = [
                f"আপনি কি জানেন {idea} কেন কাজ করছে না?",
                f"{idea} নিয়ে ৩টি ভুল যা নতুন ক্রিয়েটররা করেন",
                f"{idea} শুরু করার আগে এই বিষয়টি বুঝুন",
                f"আমি {idea} পরীক্ষা করে যা শিখেছি",
                f"{idea} সহজ করার বাস্তব পদ্ধতি",
            ]
            m = self._load("yt-script", "hookscore.py")
            scored = []
            for h in hooks:
                _, verdict, formula, _ = m.score(h)
                scored.append({"hook": h, "score": verdict, "band": m.band(verdict), "formula": formula})
            scored.sort(key=lambda x: x["score"], reverse=True)
            return {
                "notice": "Offline rule-based draft; add GEMINI_API_KEY for full AI answers.",
                "top_hooks": scored[:2],
                "outline": [
                    {"beat": "Hook (0-15s)", "on_screen": "Show the result or problem immediately."},
                    {"beat": "Turn (15-45s)", "on_screen": "Explain what the viewer will learn."},
                    {"beat": "Body", "on_screen": "One clear idea per beat; show evidence."},
                    {"beat": "Payoff", "on_screen": "Deliver the promised result."},
                    {"beat": "Close", "on_screen": "One relevant call to action."},
                ],
            }

        if engine_id == "yt-edit":
            transcript = c.get("transcript", p)
            if not transcript:
                raise ValueError("Paste SRT/VTT transcript text in context.transcript.")
            m = self._load("yt-edit", "deadair.py")
            with tempfile.NamedTemporaryFile("w", suffix=".srt", encoding="utf-8", delete=False) as fh:
                fh.write(transcript)
                temp_name = fh.name
            try:
                cues = m.load(temp_name)
            finally:
                Path(temp_name).unlink(missing_ok=True)
            if not cues:
                raise ValueError("No SRT/VTT cues found. Paste a timestamped transcript.")
            cuts = []
            for i, (start, end, spoken) in enumerate(cues):
                if m.FILLER_ONLY.match(spoken):
                    cuts.append({"kind": "FILLER", "start": start, "end": end, "why": spoken[:48]})
                if i:
                    gap = start - cues[i - 1][1]
                    if gap > 0.45:
                        cuts.append({
                            "kind": "DEAD",
                            "start": round(cues[i - 1][1] + 0.225, 3),
                            "end": round(start - 0.225, 3),
                            "why": f"{gap:.2f}s gap",
                        })
            return {
                "duration_seconds": cues[-1][1],
                "cuts": cuts,
                "notice": "Edit decision list only; it does not modify video files.",
            }

        if engine_id == "yt-chapters":
            transcript = c.get("transcript", p)
            if not transcript:
                raise ValueError("Paste timestamped transcript.")
            lines = []
            for line in transcript.splitlines():
                m = re.match(r"\s*(\d{1,2}:\d{2}(?::\d{2})?)\s+(.+)", line)
                if m:
                    lines.append({"timestamp": m.group(1), "label": m.group(2).strip()[:70]})
            if not lines:
                raise ValueError("No timestamped lines found. Use lines like 00:00 Intro.")
            return {"chapters": lines}

        if engine_id == "yt-comment":
            comments = [x.strip(" -•") for x in p.splitlines() if x.strip()]
            buckets = {"questions": [], "corrections": [], "praise": [], "possible_bait": []}
            for x in comments:
                low = x.lower()
                if "?" in x:
                    buckets["questions"].append(x)
                elif any(w in low for w in ["wrong", "ভুল", "incorrect", "fact"]):
                    buckets["corrections"].append(x)
                elif any(w in low for w in ["great", "love", "ভালো", "ধন্যবাদ", "nice"]):
                    buckets["praise"].append(x)
                else:
                    buckets["possible_bait"].append(x)
            return {
                "counts": {k: len(v) for k, v in buckets.items()},
                "groups": buckets,
                "notice": "Classification is heuristic. Review before replying.",
            }

        if engine_id == "yt-plan":
            if not p:
                raise ValueError("Enter your niche, available hours and existing drafts.")
            return {
                "plan": [
                    {"day": "Day 1", "format": "Long video", "task": f"Main video about: {p}"},
                    {"day": "Day 3", "format": "Short", "task": "Extract one self-contained moment from the main video."},
                    {"day": "Day 5", "format": "Short / follow-up", "task": "Answer a repeated audience question."},
                ],
                "note": "Confirm your available hours and channel analytics before scheduling.",
            }

        if engine_id == "yt-seo":
            if not p:
                raise ValueError("Enter the video topic.")
            words = re.findall(r"[\w'-]+", p.lower())
            tags = list(dict.fromkeys(words))[:15]
            return {
                "description": (
                    f"{p}\n\nএই ভিডিওতে {p} সম্পর্কে মূল বিষয়গুলো সহজভাবে আলোচনা করা হয়েছে।\n\n"
                    "আপনার প্রশ্ন বা অভিজ্ঞতা কমেন্টে জানান।"
                ),
                "suggested_queries": [p, f"{p} কীভাবে করবেন", f"{p} বাংলা"],
                "tags": tags,
                "notice": "Search suggestions are drafts, not keyword-volume research.",
            }

        if engine_id == "yt-audit":
            return {
                "checklist": [
                    "Channel positioning and target viewer are clear",
                    "Recent titles make a specific promise",
                    "Thumbnails are readable on a phone",
                    "First 15 seconds deliver the title promise",
                    "Descriptions include accurate context and links",
                    "Upload cadence matches creator capacity",
                    "Review analytics before changing strategy",
                ],
                "input_needed": "Provide channel URL and recent video/analytics data for a real audit.",
            }

        if engine_id == "yt-shorts":
            transcript = c.get("transcript", p)
            if not transcript:
                raise ValueError("Paste a transcript with timestamps.")
            spans = []
            for line in transcript.splitlines():
                m = re.match(r"\s*(\d{1,2}:\d{2}(?::\d{2})?)\s+(.+)", line)
                if m:
                    spans.append({"start": m.group(1), "opening": m.group(2)[:180]})
            return {
                "candidate_openings": spans[:5],
                "notice": "Confirm each clip is 20-55 seconds and self-contained.",
            }

        if engine_id == "yt-retention":
            csv_text = c.get("csv", p)
            rows = []
            for line in csv_text.splitlines():
                vals = re.findall(r"\d+(?:\.\d+)?", line.replace("%", ""))
                if len(vals) >= 2:
                    rows.append((float(vals[0]), float(vals[1])))
            if len(rows) < 3:
                raise ValueError("Paste at least 3 CSV data rows: position, retention%.")
            drops = [
                {"from": rows[i - 1][0], "to": rows[i][0], "lost": round(rows[i - 1][1] - rows[i][1], 2)}
                for i in range(1, len(rows))
            ]
            biggest = max(drops, key=lambda x: x["lost"])
            return {
                "points": len(rows),
                "start_retention": rows[0][1],
                "end_retention": rows[-1][1],
                "largest_drop": biggest,
            }

        if engine_id == "yt-viral":
            try:
                data = json.loads(c.get("videos_json", p))
            except Exception as exc:
                raise ValueError('Provide JSON list: [{"channel":"Name","title":"...","views":1234}, ...]') from exc
            by: dict[str, list[dict[str, Any]]] = {}
            for v in data:
                by.setdefault(v.get("channel", "?"), []).append(v)
            out = []
            skipped = []
            for channel, vids in by.items():
                if len(vids) < 4:
                    skipped.append({"channel": channel, "videos": len(vids)})
                    continue
                med = statistics.median(float(v.get("views", 0)) for v in vids) or 1
                for v in vids:
                    out.append({
                        "channel": channel,
                        "title": v.get("title", ""),
                        "views": v.get("views", 0),
                        "median": med,
                        "multiple": round(float(v.get("views", 0)) / med, 2),
                    })
            return {"ranked": sorted(out, key=lambda x: x["multiple"], reverse=True), "skipped_channels": skipped}

        raise KeyError(engine_id)

    def run(self, engine_id: str, prompt: str, context: dict[str, Any]) -> dict[str, Any]:
        """Backwards-compatible synchronous wrapper for offline rules."""
        return self.run_rules(engine_id, prompt, context)

    async def run_agent(
        self,
        engine_id: str,
        prompt: str,
        context: Optional[dict[str, Any]] = None,
        channel_profile: Optional[dict[str, str]] = None,
        language_pref: str = "bilingual",
        api_key_override: Optional[str] = None,
        meeting_mode: bool = False,
    ) -> dict[str, Any]:
        """Run an AI Agent powered by Gemini (GEMINI_MODEL) + skill docs + Python tool grounding."""
        meta = self.get_engine(engine_id)
        c = context or {}
        p = (prompt or "").strip()

        # Run deterministic tool analysis first if input fits it (never fail the AI agent if optional tool input is absent).
        tool_output: Any = None
        try:
            tool_output = self.run_rules(engine_id, p, c)
        except Exception:
            # Bad or missing tool input must never take down the agent; the AI still answers without tool data.
            tool_output = None

        api_key = resolve_api_key(api_key_override)
        if not api_key:
            if tool_output is None:
                tool_output = {
                    "notice": "Gemini API key not configured yet. Set GEMINI_API_KEY in Render Environment Variables.",
                    "prompt_received": p,
                }
            text = json.dumps(tool_output, ensure_ascii=False, indent=2)
            return {
                "engine_id": engine_id,
                "agent": meta,
                "mode": "rules/offline",
                "reply": text,
                "spoken_reply": f"{meta['bn_role']} অফলাইন মোডে রেজাল্ট দিয়েছে। সম্পূর্ণ এআই চালাতে রেন্ডারে জেমিনি এপিআই কী সেট করুন।",
                "tool_data": tool_output,
            }

        skill_doc = self._read_skill_doc(engine_id)
        voice_doc = self._read_voice_doc()
        channel_json = json.dumps(channel_profile or {}, ensure_ascii=False)

        lang_rule = {
            "bn": "Reply primarily in natural, clear Bengali (বাংলা), keeping technical YouTube terms clear.",
            "en": "Reply in clear, concise English.",
            "bilingual": (
                "Match the user's language: if they ask in Bengali or Banglish, reply in natural Bengali (বাংলা) "
                "with clear YouTube terms; if in English, reply in English."
            ),
        }.get(language_pref, "Match the user's language (Bangla or English).")

        style_rule = (
            "You are speaking live in a Zoom team meeting with the YouTube creator. "
            "Be crisp, actionable, energetic, and concise (max 140 words unless detailed script/SEO is requested)."
            if meeting_mode
            else "Provide a thorough, well-structured, practical deliverable."
        )

        lessons = self._lessons_for(p or engine_id)
        lessons_block = (
            "=== CREATOR'S TRAINED INSTRUCTIONS (follow these) ===\n" + "\n".join(f"- {x}" for x in lessons) + "\n\n"
            if lessons else ""
        )

        system_prompt = (
            f"You are {meta['name']} ({meta['bn_role']}), an elite YouTube AI specialist in AutoTube AI Studio.\n"
            f"{lang_rule}\n{style_rule}\n"
            "Never invent fake analytics numbers. If data is missing, say what is needed.\n\n"
            f"{lessons_block}"
            f"=== CHANNEL PROFILE ===\n{channel_json}\n\n"
            f"=== VOICE GUIDELINES ===\n{voice_doc}\n\n"
            f"=== SKILL INSTRUCTIONS ({engine_id}) ===\n{skill_doc}"
        )

        user_parts = [f"Creator request: {p or 'Give a proactive channel update based on your specialty.'}"]
        if c:
            user_parts.append(f"Additional context: {json.dumps(c, ensure_ascii=False)[:2500]}")
        if tool_output is not None:
            user_parts.append(f"Verified local Python tool output:\n{json.dumps(tool_output, ensure_ascii=False)[:2500]}")

        ai_text = await call_gemini(system_prompt, "\n\n".join(user_parts), api_key)
        return {
            "engine_id": engine_id,
            "agent": meta,
            "mode": "gemini-3.5-flash-lite",
            "reply": ai_text,
            "spoken_reply": _clean_for_speech(ai_text),
            "tool_data": tool_output,
        }
