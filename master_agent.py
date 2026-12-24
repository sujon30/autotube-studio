"""Master AI agent for AutoTube AI Studio.

What it does
- Diagnose: self-tests every engine, checks files, saved state, Gemini key and recent errors.
- Self-heal: runs only whitelisted, reversible runtime repairs (reset stuck agents, repair a corrupt
  state file, recreate data folders). It never rewrites code on the running server; code faults are
  explained as step-by-step fixes instead.
- Learn: keeps the creator's standing instructions ("শেখো: ...") and feedback as lessons, and feeds the
  most relevant ones into every agent's prompt. This is retrieval-based memory, not retraining of model weights.
- Explain: turns any unresolved problem into short, numbered steps that a beginner can follow.
- Report: one status view across all engines.
"""

from __future__ import annotations

import json
import re
import uuid
from collections import deque
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

from agent_runtime import GEMINI_MODEL, call_gemini, resolve_api_key
from engine_manager import ENGINE_CATALOG, EngineManager
from meeting_store import MeetingStore

STUCK_AFTER = timedelta(minutes=10)
MAX_LESSONS = 200
MAX_FEEDBACK = 200
MAX_ERRORS = 50
CONSOLIDATE_EVERY = timedelta(hours=24)

# Small, fixed inputs used to smoke-test each engine. They must stay tiny and deterministic.
SELFTEST_INPUTS: dict[str, dict[str, Any]] = {
    "yt-audit": {"prompt": "audit"},
    "yt-script": {"prompt": "Python for beginners"},
    "yt-package": {"prompt": "How to start a YouTube channel in Bangla 2026"},
    "yt-seo": {"prompt": "python tutorial"},
    "yt-plan": {"prompt": "Tech niche, 3 hours a week"},
    "yt-shorts": {"context": {"transcript": "00:10 Start here\n00:40 Next part"}},
    "yt-viral": {"context": {"videos_json": json.dumps([
        {"channel": "A", "title": "x", "views": 1},
        {"channel": "A", "title": "y", "views": 2},
        {"channel": "A", "title": "z", "views": 3},
        {"channel": "A", "title": "w", "views": 4},
    ])}},
    "yt-retention": {"context": {"csv": "0,100\n10,82\n20,70"}},
    "yt-edit": {"context": {"transcript": "1\n00:00:00,000 --> 00:00:02,000\nHello\n\n2\n00:00:02,900 --> 00:00:04,000\num hello again\n"}},
    "yt-chapters": {"context": {"transcript": "00:00 Intro\n01:00 Main part"}},
    "yt-comment": {"prompt": "Great video!\nWhat is this?"},
}

# Step-by-step help for common problems, written for a beginner.
STEP_GUIDES: dict[str, list[str]] = {
    "gemini": [
        "Google AI Studio (aistudio.google.com) খুলুন এবং একটি API key তৈরি করুন।",
        "Render-এর Dashboard খুলুন, আপনার service-এ যান।",
        "Environment ট্যাবে গিয়ে GEMINI_API_KEY নামে key-টি বসান।",
        "Save করুন। Render নিজে service restart করবে; এক মিনিট অপেক্ষা করুন।",
    ],
    "state_file": [
        "এই সমস্যা নিজে থেকে ঠিক করা হয়েছে কি না তা Master-এর ফলাফলে দেখুন।",
        "আবার চেক করতে 'মাস্টার চেক' লিখে পাঠান।",
        "এখনও ব্যর্থ হলে data ফোল্ডার মুছে সার্ভার restart দিন; চ্যানেল তথ্য আবার বসাতে হবে।",
    ],
    "stuck_agents": [
        "এটি নিজে থেকে reset করা হয়েছে। কোনো এজেন্ট বারবার আটকে গেলে সার্ভার restart দিন।",
    ],
    "engine": [
        "কোন engine ব্যর্থ হয়েছে তা ফলাফলের নাম থেকে দেখুন।",
        "GitHub repo-তে সেই engine-এর skills ফোল্ডারের Python ফাইলটি খুলুন।",
        "ত্রুটির বার্তায় লেখা লাইন নম্বরটি খুঁজে বের করুন।",
        "ওই লাইনে ইনপুট ফাঁকা বা অপ্রত্যাশিত হলে সেখানে একটি সুরক্ষা-চেক (if ... is None) যোগ করুন।",
        "পরিবর্তন commit করে push করুন, তারপর আবার 'মাস্টার চেক' দিন।",
    ],
    "files": [
        "Repo-তে skills ও templates ফোল্ডার ঠিক আছে কি না দেখুন; zip থেকে আবার আপলোড করলে সাধারণত ঠিক হয়।",
    ],
    "data_dir": [
        "সার্ভারে লেখার অনুমতি নেই। Render-এ সার্ভিসটি restart দিন; সমস্যা থাকলে ডিস্ক বা হোস্টিং সেটিং দেখুন।",
    ],
    "errors": [
        "রিপোর্টের 'সাম্প্রতিক ত্রুটি' অংশ পড়ুন; বারবার একই বার্তা এলে তার বিষয় আগে ঠিক করুন।",
    ],
    "network": [
        "Render-এর ফ্রি সার্ভিস ঘুমিয়ে থাকলে প্রথম অনুরোধে ১ মিনিট সময় লাগে। এক মিনিট পরে আবার চেষ্টা করুন।",
        "APK ব্যবহার করলে ⚙️ Setup-এ Backend URL ঠিকমতো বসান (https://...onrender.com)।",
    ],
}

_WORD = re.compile(r"[\w\u0980-\u09FF']+", re.UNICODE)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _norm(text: str) -> str:
    return " ".join(_WORD.findall(text.lower()))


def _words(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower()) if len(w) > 2}


class MasterAgent:
    def __init__(self, root: Path, manager: EngineManager, store: MeetingStore):
        self.root = root
        self.manager = manager
        self.store = store
        self.data_dir = root / "data"
        self.kb_file = self.data_dir / "master_kb.json"
        self.errors: deque[dict[str, Any]] = deque(maxlen=MAX_ERRORS)
        self.kb: dict[str, Any] = {"lessons": [], "feedback": [], "last_consolidated": ""}
        self.last_heal_note = ""
        self.kb_problem = ""
        self._load_kb()

    # ---------- persistence ----------
    def _load_kb(self) -> None:
        if not self.kb_file.exists():
            return
        try:
            raw = json.loads(self.kb_file.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                raise ValueError("knowledge file is not an object")
            self.kb["lessons"] = [x for x in raw.get("lessons", []) if isinstance(x, dict) and x.get("text")]
            self.kb["feedback"] = [x for x in raw.get("feedback", []) if isinstance(x, dict)]
            self.kb["last_consolidated"] = str(raw.get("last_consolidated", ""))
        except Exception as exc:
            self.kb_problem = f"master_kb.json পড়া যায়নি: {exc}"

    def _save_kb(self) -> bool:
        try:
            self.data_dir.mkdir(parents=True, exist_ok=True)
            self.kb_file.write_text(json.dumps(self.kb, ensure_ascii=False, indent=2), encoding="utf-8")
            return True
        except Exception:
            return False

    # ---------- learning ----------
    def add_lesson(self, text: str, source: str = "chat") -> dict[str, Any]:
        clean = " ".join((text or "").split())
        if not clean:
            raise ValueError("শেখানোর জন্য কোনো নির্দেশনা লেখা হয়নি।")
        if len(clean) > 500:
            clean = clean[:500]
        key = _norm(clean)
        for existing in self.kb["lessons"]:
            if _norm(existing["text"]) == key:
                existing["hits"] = int(existing.get("hits", 1)) + 1
                existing["updated_at"] = _now().isoformat()
                self._save_kb()
                return existing
        lesson = {
            "id": uuid.uuid4().hex[:8],
            "text": clean,
            "source": source,
            "created_at": _now().isoformat(),
            "hits": 1,
        }
        self.kb["lessons"].append(lesson)
        self._trim_lessons()
        self._save_kb()
        return lesson

    def _trim_lessons(self) -> None:
        # Keep the most useful: most repeated first, then newest. Older one-off notes drop out first.
        lessons = self.kb["lessons"]
        if len(lessons) <= MAX_LESSONS:
            return
        ranked = sorted(lessons, key=lambda x: (int(x.get("hits", 1)), x.get("created_at", "")), reverse=True)
        self.kb["lessons"] = ranked[:MAX_LESSONS]

    def relevant_lessons(self, query: str = "", k: int = 6) -> list[str]:
        """Lessons most related to the query, padded with the newest standing instructions."""
        lessons = self.kb["lessons"]
        if not lessons:
            return []
        q = _words(query or "")
        scored = []
        for les in lessons:
            overlap = len(q & _words(les["text"]))
            scored.append((overlap, les.get("created_at", ""), les["text"]))
        scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
        picked: list[str] = []
        for overlap, _, text in scored:
            if len(picked) >= k:
                break
            if text not in picked:
                picked.append(text)
        return picked

    def record_feedback(self, message_id: str, score: int, note: str = "") -> dict[str, Any]:
        if score not in (-1, 1):
            raise ValueError("score must be 1 (good) or -1 (bad).")
        text = next((m["text"] for m in self.store.feed if m.get("id") == message_id), "")
        entry = {"message_id": message_id, "score": score, "note": note[:300], "at": _now().isoformat()}
        self.kb["feedback"].append(entry)
        self.kb["feedback"] = self.kb["feedback"][-MAX_FEEDBACK:]
        if score < 0 and note.strip():
            self.add_lesson(f"এটি চাই না: {note.strip()}", source="feedback")
        elif score > 0 and text:
            self.add_lesson(f"এই ধরনের উত্তর ভালো লেগেছে: {text[:160]}", source="feedback")
        self._save_kb()
        return entry

    def consolidate(self) -> dict[str, Any]:
        """Once a day: merge duplicate lessons and trim the store."""
        before = len(self.kb["lessons"])
        seen: dict[str, dict[str, Any]] = {}
        for les in self.kb["lessons"]:
            key = _norm(les["text"])
            if key in seen:
                seen[key]["hits"] = int(seen[key].get("hits", 1)) + int(les.get("hits", 1))
            else:
                seen[key] = les
        self.kb["lessons"] = list(seen.values())
        self._trim_lessons()
        self.kb["last_consolidated"] = _now().isoformat()
        self._save_kb()
        return {"before": before, "after": len(self.kb["lessons"])}

    def _consolidation_due(self) -> bool:
        last = self.kb.get("last_consolidated", "")
        if not last:
            return True
        try:
            return _now() - datetime.fromisoformat(last) >= CONSOLIDATE_EVERY
        except ValueError:
            return True

    # ---------- diagnosis ----------
    def record_error(self, source: str, exc: BaseException) -> None:
        self.errors.append({"source": source, "error": str(exc)[:300], "at": _now().isoformat()})

    def _selftest_engine(self, engine_id: str) -> Optional[str]:
        payload = SELFTEST_INPUTS.get(engine_id, {})
        try:
            self.manager.run_rules(engine_id, payload.get("prompt", ""), payload.get("context", {}))
            return None
        except Exception as exc:
            return f"{type(exc).__name__}: {exc}"

    def diagnose(self) -> dict[str, Any]:
        checks: list[dict[str, Any]] = []

        def add(name: str, ok: bool, detail: str, severity: str = "error") -> None:
            checks.append({"name": name, "ok": ok, "severity": "info" if ok else severity, "detail": detail})

        add(
            "gemini",
            bool(resolve_api_key()),
            "GEMINI_API_KEY সেট করা আছে।" if resolve_api_key() else "GEMINI_API_KEY নেই; এজেন্টরা অফলাইন নিয়মে কাজ করছে।",
            severity="warn",
        )

        for eng in ENGINE_CATALOG:
            eid = eng["id"]
            skill = self.root / "skills" / eid / "SKILL.md"
            if not skill.exists():
                add(f"skill:{eid}", False, f"skills/{eid}/SKILL.md পাওয়া যায়নি।")
            err = self._selftest_engine(eid)
            add(f"engine:{eid}", err is None, "ঠিক আছে।" if err is None else f"ব্যর্থ: {err}")

        # Saved state file: must be readable JSON if it exists.
        state_file = self.store.state_file
        if state_file.exists():
            try:
                json.loads(state_file.read_text(encoding="utf-8"))
                add("state_file", True, "সেভ করা অবস্থা ঠিক আছে।")
            except Exception as exc:
                add("state_file", False, f"studio_state.json নষ্ট: {exc}")
        else:
            add("state_file", True, "এখনো কোনো অবস্থা সেভ হয়নি (নতুন ইনস্টল)।")

        # Data folder must be writable.
        try:
            self.data_dir.mkdir(parents=True, exist_ok=True)
            probe = self.data_dir / ".probe"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink(missing_ok=True)
            add("data_dir", True, "data ফোল্ডারে লেখা যায়।")
        except Exception as exc:
            add("data_dir", False, f"data ফোল্ডারে লেখা যায় না: {exc}")

        if self.kb_problem:
            add("knowledge_file", False, self.kb_problem)
        else:
            add("knowledge_file", True, f"শেখা তথ্য: {len(self.kb['lessons'])}টি।")

        stuck = self._stuck_agents()
        add("stuck_agents", not stuck, "কোনো এজেন্ট আটকে নেই।" if not stuck else f"আটকে আছে: {', '.join(stuck)}", severity="warn")

        recent = self._recent_errors(hours=1)
        add("recent_errors", len(recent) <= 5, f"গত ১ ঘণ্টায় ত্রুটি: {len(recent)}টি।", severity="warn")

        failed = [c for c in checks if not c["ok"]]
        return {
            "healthy": not any(c["severity"] == "error" for c in failed),
            "failed": [c["name"] for c in failed],
            "checks": checks,
            "checked_at": _now().isoformat(),
        }

    def _stuck_agents(self) -> list[str]:
        stuck = []
        for aid, st in self.store.agent_states.items():
            if st.get("status") not in ("thinking",):
                continue
            try:
                since = datetime.fromisoformat(st.get("updated_at", ""))
            except ValueError:
                since = _now() - STUCK_AFTER * 2
            if _now() - since >= STUCK_AFTER:
                stuck.append(aid)
        return stuck

    def _recent_errors(self, hours: int) -> list[dict[str, Any]]:
        cutoff = _now() - timedelta(hours=hours)
        out = []
        for e in self.errors:
            try:
                if datetime.fromisoformat(e["at"]) >= cutoff:
                    out.append(e)
            except ValueError:
                pass
        return out

    # ---------- self-healing (whitelisted, reversible only) ----------
    def heal(self, actions: Optional[list[str]] = None) -> dict[str, Any]:
        allowed = {
            "reset_stuck_agents": self._heal_stuck_agents,
            "repair_state_file": self._heal_state_file,
            "ensure_data_dir": self._heal_data_dir,
            "repair_knowledge_file": self._heal_knowledge_file,
            "consolidate_knowledge": self._heal_consolidate,
        }
        wanted = actions or list(allowed)
        results = []
        for name in wanted:
            fn = allowed.get(name)
            if fn is None:
                results.append({"action": name, "done": False, "detail": "এই কাজটি অনুমোদিত নয়।"})
                continue
            try:
                results.append({"action": name, **fn()})
            except Exception as exc:
                results.append({"action": name, "done": False, "detail": f"ব্যর্থ: {exc}"})
        after = self.diagnose()
        self.last_heal_note = _now().isoformat()
        return {"actions": results, "after": after}

    def _heal_stuck_agents(self) -> dict[str, Any]:
        stuck = self._stuck_agents()
        for aid in stuck:
            self.store.set_agent_state(aid, "idle", "Standby (auto-reset)")
        return {"done": bool(stuck), "detail": f"reset: {', '.join(stuck)}" if stuck else "আটকে থাকা কিছু ছিল না।"}

    def _heal_state_file(self) -> dict[str, Any]:
        path = self.store.state_file
        if not path.exists():
            return {"done": False, "detail": "সেভ ফাইল নেই, মেরামতের কিছু নেই।"}
        try:
            json.loads(path.read_text(encoding="utf-8"))
            return {"done": False, "detail": "সেভ ফাইল ঠিক আছে।"}
        except Exception:
            backup = path.with_suffix(f".bak-{_now().strftime('%Y%m%d%H%M%S')}.json")
            path.replace(backup)
            self.store._save()
            return {"done": True, "detail": f"নষ্ট ফাইল {backup.name} হিসেবে রাখা হয়েছে, নতুন ফাইল তৈরি হয়েছে।"}

    def _heal_data_dir(self) -> dict[str, Any]:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        return {"done": True, "detail": "data ফোল্ডার প্রস্তুত।"}

    def _heal_knowledge_file(self) -> dict[str, Any]:
        if not self.kb_problem:
            return {"done": False, "detail": "শেখার ফাইল ঠিক আছে।"}
        if self.kb_file.exists():
            backup = self.kb_file.with_suffix(f".bak-{_now().strftime('%Y%m%d%H%M%S')}.json")
            self.kb_file.replace(backup)
        self.kb = {"lessons": [], "feedback": [], "last_consolidated": ""}
        self.kb_problem = ""
        self._save_kb()
        return {"done": True, "detail": "নষ্ট শেখার ফাইল সরিয়ে নতুন ফাইল তৈরি হয়েছে।"}

    def _heal_consolidate(self) -> dict[str, Any]:
        if not self._consolidation_due():
            return {"done": False, "detail": "আজকের মধ্যে ইতিমধ্যে গোছানো হয়েছে।"}
        res = self.consolidate()
        return {"done": True, "detail": f"শেখা তথ্য গোছানো হয়েছে: {res['before']} → {res['after']}"}

    # ---------- explanation ----------
    def explain(self, diagnosis: dict[str, Any]) -> list[dict[str, Any]]:
        """Beginner steps for every failed check. Empty list means nothing needs explaining."""
        out = []
        for check in diagnosis["checks"]:
            if check["ok"]:
                continue
            name = check["name"]
            if name == "gemini":
                key = "gemini"
            elif name.startswith("engine:"):
                key = "engine"
            elif name == "state_file":
                key = "state_file"
            elif name == "stuck_agents":
                key = "stuck_agents"
            elif name == "data_dir":
                key = "data_dir"
            elif name == "recent_errors":
                key = "errors"
            elif name.startswith("skill:") or name == "knowledge_file":
                key = "files"
            else:
                key = "network"
            out.append({"problem": f"{name}: {check['detail']}", "steps": STEP_GUIDES.get(key, [])})
        return out

    @staticmethod
    def _format_steps(blocks: list[dict[str, Any]]) -> str:
        if not blocks:
            return "কোনো সমস্যা পাওয়া যায়নি। সব ঠিক আছে।"
        lines = []
        for i, b in enumerate(blocks, 1):
            lines.append(f"{i}. {b['problem']}")
            for j, step in enumerate(b["steps"], 1):
                lines.append(f"   ধাপ {j}: {step}")
        return "\n".join(lines)

    # ---------- reports ----------
    def report(self) -> dict[str, Any]:
        diag = self.diagnose()
        agents = []
        for eng in ENGINE_CATALOG:
            st = self.store.agent_states.get(eng["id"], {})
            agents.append({
                "id": eng["id"],
                "name": eng["name"],
                "bn_role": eng["bn_role"],
                "status": st.get("status", "idle"),
                "last_task": st.get("last_task", ""),
            })
        fb = self.kb["feedback"]
        return {
            "generated_at": _now().isoformat(),
            "health": "সুস্থ" if diag["healthy"] else "সমস্যা আছে",
            "failed_checks": diag["failed"],
            "agents": agents,
            "lessons_count": len(self.kb["lessons"]),
            "feedback": {
                "good": sum(1 for x in fb if x.get("score", 0) > 0),
                "bad": sum(1 for x in fb if x.get("score", 0) < 0),
            },
            "recent_errors": list(self.errors)[-5:],
        }

    def report_text(self) -> str:
        r = self.report()
        lines = [f"সিস্টেম অবস্থা: {r['health']}"]
        if r["failed_checks"]:
            lines.append("সমস্যা: " + ", ".join(r["failed_checks"]))
        lines.append("এজেন্ট:")
        for a in r["agents"]:
            lines.append(f"- {a['name']} ({a['bn_role']}): {a['status']} — {a['last_task'] or 'প্রস্তুত'}")
        lines.append(f"শেখা নির্দেশনা: {r['lessons_count']}টি; ভালো {r['feedback']['good']} / খারাপ {r['feedback']['bad']}")
        if r["recent_errors"]:
            lines.append("সাম্প্রতিক ত্রুটি: " + " | ".join(e["error"][:80] for e in r["recent_errors"]))
        return "\n".join(lines)

    # ---------- conversation ----------
    async def ask(self, question: str, api_key: str = "") -> dict[str, Any]:
        """Answer a creator's question. Checks and repairs first when the question is about a problem."""
        q = (question or "").strip()
        diag = self.diagnose()
        heal = self.heal()  # safe, reversible repairs only
        blocks = self.explain(heal["after"])
        steps_text = self._format_steps(blocks)
        lessons = self.relevant_lessons(q)

        fixed = [a["detail"] for a in heal["actions"] if a.get("done")]
        head = []
        if fixed:
            head.append("নিজে থেকে ঠিক করা হয়েছে: " + "; ".join(fixed))
        head.append("সিস্টেম অবস্থা: " + ("সুস্থ" if heal["after"]["healthy"] else "সমস্যা আছে"))
        rules_reply = "\n".join(head) + "\n\n" + steps_text

        if not api_key:
            reply = rules_reply + "\n\n(AI উত্তরের জন্য GEMINI_API_KEY সেট করুন।)"
            mode = "rules/offline"
        else:
            system = (
                "You are the Master AI of AutoTube AI Studio. You keep the app running, explain problems and "
                "teach the creator. Answer in simple Bangla. Use short numbered steps that a child could follow. "
                "Never invent analytics. Never claim you changed code; you only repair runtime state. "
                "If you are unsure, say so and give the next safe step.\n\n"
                f"=== CREATOR'S STANDING INSTRUCTIONS ===\n" + "\n".join(f"- {x}" for x in lessons) + "\n\n"
                f"=== SYSTEM CHECK RESULT ===\n{json.dumps(heal['after'], ensure_ascii=False)[:2500]}\n\n"
                f"=== STEP GUIDE ===\n{steps_text}"
            )
            try:
                reply = await call_gemini(system, q or "সিস্টেমের অবস্থা বলুন।", api_key, temperature=0.4, max_output_tokens=900)
                reply = rules_reply + "\n\n---\n" + reply
                mode = GEMINI_MODEL
            except Exception as exc:
                reply = rules_reply + f"\n\n(AI উত্তর এখন পাওয়া যায়নি: {exc})"
                mode = "rules/offline"

        spoken = " ".join(reply.split())[:350]
        return {
            "reply": reply,
            "spoken_reply": spoken,
            "mode": mode,
            "healthy": heal["after"]["healthy"],
            "fixed": fixed,
            "steps": blocks,
            "lessons_used": lessons,
            "diagnosed_before": diag["failed"],
        }

    # ---------- background ----------
    def background_tick(self) -> dict[str, Any]:
        """Called by the autonomous loop: quiet self-check, repairs, and a daily tidy-up of lessons."""
        return self.heal()
