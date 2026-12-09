# Desktop AI Agent (Windows starter project)

A visible, user-controlled desktop agent with OpenRouter task/vision models, local speech recognition, and approval-gated desktop tools. Features:
- Agent Mode combines turn-based local speech recognition with camera context after you explicitly start it.
- OpenRouter task and vision models are configurable in `.env`.
- An opt-in camera coach with live self-view; camera images are sent to OpenRouter only while a camera feature is active.
- Selectable Windows microphone and speaker devices in Assistant settings.
- Adjustable microphone sensitivity for quiet speech and noisy rooms.
- Desktop screenshots and a visible activity log.
- An opt-in, read-only web search mode for explicit normal-chat and voice-chat search requests.
- Camera-coaching vision requests run without prior chat turns; text conversation history is bounded to prevent context overflow.
- Image/video uploads analyzed by OpenRouter, a deletable local media gallery, optional sampled camera-frame saving, and editable local memory.
- A bounded desktop toolset; opening apps/sites and creating files requires user approval.
- Editable assistant instructions, male TTS voice, camera interval, and reply length in settings.

## Important design limits
1. The app does not capture typed characters or passwords. Voice chat and camera coaching are off at startup and require you to press their start buttons.
2. The camera is off until you start Agent Mode, camera coaching, or request a snapshot. Agent Mode sends one current frame with each voice turn; it is not continuous video streaming. Camera coaching analyzes periodic frames. Optional saved frames go to the local gallery.
3. Uploaded media is copied into `media_library` and remains there until deleted in the gallery. Images and sampled video frames are sent to the configured OpenRouter vision model. Videos are analyzed as a contact sheet of at most 12 sampled frames; the original video is not sent as a video stream.
4. Memory is stored as plain text in a local SQLite database. Review, edit, or delete memories in the Memory panel. Credentials are rejected and saved memory is not sent to OpenRouter.
5. Never use the assistant to enter passwords, payment details, or private messages. Do not give it unrestricted shell access.
6. Desktop actions are restricted to allowlisted apps/sites and a designated workspace. App/site opening and document creation require approval. The agent cannot submit web forms, post messages, enter credentials, or perform arbitrary keyboard/mouse control.
7. Agent Mode listens only while explicitly active. Speech recognition runs locally and transcripts are sent to OpenRouter. The camera is opened only while Agent Mode or camera coaching is active.

## 1. Install prerequisites
- Windows 10/11 64-bit.
- Python 3.10 or 3.11 64-bit (3.11 recommended).
- An OpenRouter API key with available credits.
- A working webcam and microphone.

Open PowerShell in this folder:

```powershell
py -3.10 -m venv .venv  # or use py -3.11 if installed
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Read-only web search uses Python's standard library. Optional visible Chrome automation uses Playwright.

## 2. Configure
Copy `.env.example` to `.env`, add your own `OPENROUTER_API_KEY`, and choose
available task and vision model IDs. Never put real keys in
`.env.example` or commit them.

## 3. Run
```powershell
python app.py
```

## 4. First test
- Click **Test OpenRouter API**. The account must have available credits.
- Click **Camera snapshot** and ask “Describe what is visible.”
- Click **Capture screen** and ask “Summarize my desktop.”
- Click **Start Agent Mode · voice + camera**, then speak. This requires microphone/camera permissions and OpenRouter credits.
- Start **Camera coach** when you want periodic exercise feedback; press **Stop camera coach** to end it.
- Use **Attach** to upload an image or video, then ask what the vision model should inspect. Videos are sampled into a labeled contact sheet before analysis.
- Open **Media gallery** to review/open videos or permanently delete saved uploads and sampled camera frames.
- Open **Memory** to add, edit, or delete facts. Automatic memory mode is configurable in Assistant settings.
- Try confirmed actions: “Open Notepad” or “Open https://www.wikipedia.org”.
- Turn on **Read-only web mode** and ask “Search the web for …” to retrieve public search snippets. Turn the mode off to return to regular chat; search queries are sent to Bing.
- In voice chat, with **Read-only web mode** enabled, say “Open Chrome and search for [query] on [domain]” or “Check if [item] is available on [domain]”. This searches public snippets and does not interact with logged-in pages or submit content.

## 6. Customization
Edit the System prompt, spoken voice, microphone sensitivity, reply length, camera interval, camera-frame saving, automatic memory mode, microphone, and speaker in Assistant settings. Preferences are saved for the current Windows user. API model names are configured in `.env`. Choose the USB camera microphone or the Realtek microphone array as appropriate.
“You are my direct, candid personal assistant. For exercise observations, describe visible posture neutrally, distinguish observations from guesses, and give conservative form suggestions. Do not diagnose injuries or claim certainty from one camera angle.”

## PC action limits
The assistant can open Notepad, Calculator, Paint, File Explorer, or a website URL only after a confirmation dialog. With read-only web mode enabled, it can search public web snippets from an explicit voice/chat request. It cannot click through pages, upload to websites, submit content, run arbitrary commands, or type into other applications.

## Troubleshooting
- API errors: check the OpenRouter key, available credits, and model availability.
- Camera: change CAMERA_INDEX=1 in `.env`.
- Slow vision: use a smaller vision model, reduce webcam resolution, and capture less frequently.
- Microphone: in Assistant settings, select **Microphone (USB 2.0 Camera)** to use a webcam's built-in mic, or **Microphone Array (Realtek Audio)** for the laptop's built-in mic. You can also keep **System default**.
- If antivirus flags automation, inspect the source; this project uses ordinary visible UI automation.

## Project layout
- `app.py`: PySide6 chatbot interface and orchestration
- `hybrid_agent.py`: OpenRouter task, tool, companion, and vision requests
- `desktop.py`: screenshots, webcam snapshots, safe desktop/browser actions
- `media_library.py`: bounded media imports, local gallery, and video frame sampling
- `memory_store.py`: local editable memory and explicit-fact extraction
- `voice.py`: microphone recording, local transcription, speech output
- `voice.py`: local speech recognition and speech output
- `settings.py`: configuration and prompt defaults


## 7. Visible browser automation (new)
This adds a separate, visible Chrome controller. It reuses a dedicated local
browser profile in `.browser_profile/` and does not silently interact with a
logged-in site. Start it with:

```powershell
python -m playwright install chromium
python browser_agent.py
```

If Chrome is installed, Playwright attempts to use its Chrome channel. If that
is unavailable, change `channel="chrome"` in `browser_agent.py` to remove the
channel argument and use the bundled Chromium browser.

Commands:
- `open https://example.com` — opens a site after domain approval.
- `search your query` — opens Google results after domain approval.
- `read` — extracts visible page text.
- `click Sign in` — clicks matching visible text after confirmation.
- `fill Search` — asks for text and fills a labelled field after confirmation.
- `upload Choose file` — asks for a local file and requires explicit upload approval.
- `screenshot` — captures the visible browser tab.
- `quit` — closes the browser.

The upload command only selects the file in the page. You must review the page
and submit it yourself. This starter intentionally does not automate account
logins, passwords, payment fields, purchases, message sending, or final form
submission. Browser automation is currently a standalone controller; it is
not yet wired into the chat model's tool planner.


## 8. OpenRouter model configuration
All cloud model requests use the OpenRouter API, including task chat, tools,
companion chat, and image analysis. `OPENROUTER_MODELS`,
`OPENROUTER_VISION_MODELS`, and `OPENROUTER_COMPANION_MODEL` select model IDs
available through OpenRouter. The app does not call OpenAI endpoints. Requests
are capped at 8,192 output tokens.

## 9. Business workspace and Office file tools (new)
Create `Documents\JARVIS_Workspace` on Windows and place only the business
files you want the assistant to read there. It can list files and read
UTF-8 TXT, MD, CSV, TSV and LOG files in that workspace. It can create new
DOCX and XLSX files in `Documents\JARVIS_Workspace\JARVIS_Output`.
Existing output files are never overwritten. Excel workbooks get a header
row, filters, frozen header and adjusted column widths.

The cloud agent currently has a deliberately bounded tool set: open a
small allowlist of Windows apps, open public websites, inspect workspace
text/CSV files, and create new Word/Excel files. It does not yet have
unrestricted mouse/keyboard control, arbitrary application access, browser
DOM automation connected to the model, or automatic website form submission.
Do not place passwords, API keys, payment details, or confidential secrets
in the workspace.

## 10. Voice
Voice is turn-based: Faster-Whisper transcribes locally, the transcript and
optional active camera snapshot go to OpenRouter, and Edge TTS speaks the
reply. It is not full-duplex speech-to-speech. Voice is off until Agent Mode
is explicitly started.

## 11. Current safety boundary
The agent cannot delete files, overwrite files, run arbitrary shell
commands, enter credentials, make purchases, send messages, submit forms,
or transfer money. Those capabilities should only be added behind a visible
approval dialog, action allowlists, and an audit log. A model request alone
is never authorization for a sensitive action.


## Companion personality, Chrome and camera
JARVIS companion + Chrome + camera setup
=======================================

COMPANION CHAT
--------------
Type `/companion hello` in the chat box to use the separate companion model.
Type normal requests (without /companion) for the task-capable OpenRouter
agent. The companion model is deliberately separate because the current
Venice Uncensored endpoint does not support function/tool calling.
Set OPENROUTER_COMPANION_MODEL in .env to a current model ID from
https://openrouter.ai/models. A :free variant can be rate-limited or removed.
If the default free model is unavailable, choose a paid roleplay model from
https://openrouter.ai/collections/roleplay and set its exact model ID.

CHROME
------
The project includes a visible Playwright Chrome controller:
    python -m playwright install chromium
    python browser_agent.py
It launches Chrome (channel=chrome) with a persistent local profile.
Commands: open URL, search QUERY, read, click TEXT, fill LABEL,
upload LABEL, screenshot, quit.
New domains and uploads require approval. The browser controller is currently
a separate visible utility; it is not yet exposed as a general autonomous
browser tool to the cloud agent.

CAMERA
------
Start "Start agent mode · voice + camera" to send a current camera snapshot
with each voice turn. "Start camera coach" separately sends periodic snapshots
to the configured OpenRouter vision model. The camera is user-controlled;
neither mode streams continuous video.

VOICE
-----
Agent Mode records a local speech turn, transcribes it with Faster-Whisper,
sends the transcript and active camera frame to OpenRouter, then speaks the
reply using Edge TTS. This is turn-based voice, not Realtime speech-to-speech.
Bounded desktop tools still require explicit approval for sensitive actions.

PRIVACY
-------
Camera use is explicit and visible. Do not point the camera at other people
without their knowledge/consent. Keep API keys in .env, never in prompts,
documents, or source files.


Camera Mode is an explicit action. The webcam is not opened at application
startup. Agent Mode sends one current frame with each completed voice turn;
camera coaching sends periodic frames while active. Frames are sent to the
configured OpenRouter vision model. Stop the active mode to release the webcam.
Camera frames are not saved to the gallery by default.
