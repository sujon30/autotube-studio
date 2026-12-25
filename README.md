# AutoTube AI Starter (Android-first)

This starter turns the 11 folders in the supplied YouTube skill pack into 11 callable FastAPI engines. It preserves the original skill documents and Python tools under `skills/`.

## Important scope and honesty

- The original ZIP contains 11 Claude-oriented skill instruction folders. They are not 11 trained AI models.
- The included backend offers rule-based/offline processing for all 11 engine IDs. It is not a generative LLM.
- `yt-package`, `yt-script` hook scoring, transcript parsing, retention calculations and viral median comparisons reuse or adapt the supplied Python tools.
- Audit, planning, SEO and some comment/shorts functions are starter heuristics. Review their output.
- No YouTube publishing, deleting, liking, commenting or channel login is automated in this starter. YouTube OAuth and official API integration are a separate next step.
- No API key is required for these rule-based engines. For generative AI, choose a local model runtime or a provider; no-key access to a cloud model is not guaranteed.
- A 4 GB RAM Android phone is not a good target for running a capable LLM locally. Keep the app lightweight; use the offline rule engines on-device only after a native implementation, or connect to a separately hosted backend. This starter APK is a WebView client and calls the backend URL you configure.

## Run backend locally

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Android Termux: source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000
```

Open `http://127.0.0.1:8000`. On Android, a Termux-hosted backend is reachable locally only from the same phone if the app is configured with a suitable local URL; the APK WebView origin/network permissions may need native adjustments. For the simplest first test, deploy the backend to a hosting provider and paste its HTTPS URL into the app.

## Deploy backend

Deploy this repository as a Python web service. Build command:

```bash
pip install -r requirements.txt
```

Start command:

```bash
uvicorn main:app --host 0.0.0.0 --port $PORT
```

Then open the deployed root URL and save the same URL in the app's Backend URL field. Free hosting can sleep, impose quotas, and change terms; it is not guaranteed permanent or always-on.

## Build APK from Android using GitHub Actions

1. Create a GitHub repository and upload all files in this project.
2. Open the repository's **Actions** tab.
3. Select **Build Android APK**.
4. Tap **Run workflow** (or push a change to `web/`).
5. Open the completed workflow run, scroll to **Artifacts**, download `AutoTube-AI-APK`.
6. Extract the downloaded artifact ZIP and install `app-debug.apk` on your Android phone. Allow installation from that source if Android asks.

GitHub-hosted runner quotas and policy apply. The generated debug APK is for testing, not a Play Store release. A signed release APK/AAB needs a signing key and secure GitHub secrets.

## Engine input examples

- `yt-script`: prompt `How to start a YouTube channel`
- `yt-package`: prompt title; context `{"title":"...","thumbnail":"..."}`
- `yt-chapters`: prompt or context transcript with `00:00 Intro` lines
- `yt-edit`: context `{"transcript":"1\\n00:00:00,000 --> 00:00:02,000\\nHello\\n..."}`
- `yt-retention`: context `{"csv":"0,100\\n10,82\\n20,70"}`
- `yt-viral`: context `{"videos_json":"[{...}]"}`
- `yt-comment`: paste one comment per line
- `yt-seo`: enter the actual topic
- `yt-plan`: enter niche, capacity and existing work
- `yt-audit`: enter channel context (starter returns checklist)
- `yt-shorts`: enter timestamped transcript (candidate starts only)

## Configuration (environment variables)

| Variable | Default | Purpose |
|---|---|---|
| `GEMINI_API_KEY` | unset | Enables AI answers. Without it the app uses offline rules. |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Gemini model code (stable, per Google's model docs). |
| `AUTO_LOOP_ENABLED` | `1` | Set to `0` to stop the timed agent check-ins, which spend Gemini quota. |
| `AUTO_LOOP_MINUTES` | `10` | Interval between timed check-ins (minimum 1). |
| `MASTER_CHECK_MINUTES` | `15` | How often the Master AI self-checks and repairs. Makes no Gemini calls. |

Android APK: the app runs inside a WebView and cannot reach the backend by default. Open 鈿欙笍 Setup and paste your deployed backend URL.

## Master AI (self-check, repair, learn, explain)

The Master AI is a built-in agent (`master_agent.py`). Talk to it from the meeting chat, or use the 馃 唳唳膏唳熰唳� 唳氞唳� and 馃搵 唳班唳唳班唳� buttons.

What it does:

- **Checks itself:** runs every engine on fixed test inputs, and checks the saved state, the data folder, stuck agents and recent errors.
- **Repairs itself, safely:** only whitelisted, reversible fixes. It resets stuck agents, moves a corrupt state file aside (keeping a backup) and recreates the data folder. It never rewrites code on the running server.
- **Learns from you:** type `唳多唳栢: <instruction>` to save a standing rule. 馃憤 and 馃憥 feedback also teaches it; a 馃憥 with a note becomes a rule. The most relevant rules are added to every agent's prompt. This is retrieval-based memory, not retraining the model.
- **Explains step by step:** for any problem it cannot fix itself, it gives numbered, beginner-level steps.
- **Reports:** one status view across all engines.

Endpoints: `GET /api/master/diagnose`, `POST /api/master/heal`, `POST /api/master/ask`, `GET /api/master/report`, `POST /api/master/teach`, `GET /api/master/lessons`, `POST /api/master/feedback`.

Limits to know:

- Code bugs still need a human to commit the fix. The Master explains the fix; it does not push code.
- Lessons and feedback live in `data/`. On Render's free plan, the disk is reset when the service restarts, so lessons can be lost. Keep a backup of `data/master_kb.json` if you need them long term.

## Security before public launch

Restrict CORS to your app/site origins, add authentication and rate limiting, protect YouTube OAuth tokens, and never commit `.env`, API keys, refresh tokens or signing keys. The starter's permissive CORS is development-only.


## Video Studio (image-motion MP4)
The Android UI includes a Video Studio tab. The backend accepts a Bengali/English script and up to 20 user-provided JPG/PNG/WEBP images, creates gentle motion clips with FFmpeg, generates narration with gTTS, burns subtitles, and returns an MP4 download.
- Requires FFmpeg on the backend host.
- gTTS requires outbound internet access and is a free web service, not an offline voice model or an uptime guarantee.
- Render free instances may not have FFmpeg installed, may sleep, and may run out of memory/time for longer videos. This feature is best tested on a host with FFmpeg and sufficient temporary disk.
- Uploaded images and rendered files are stored under `data/video_studio`; on ephemeral hosts they may be lost after restart/redeploy.
- No generative-video model is bundled; motion is applied to still images.
