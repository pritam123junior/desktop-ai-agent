import html
import os
import re
import time
import urllib.parse
import urllib.request
import webbrowser
import xml.etree.ElementTree as ET
from pathlib import Path
import cv2
import mss
import pyautogui
from settings import CAMERA_INDEX

ARTIFACTS = Path("captures")
ARTIFACTS.mkdir(exist_ok=True)

def webcam_snapshot():
    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    try:
        if not cap.isOpened():
            raise RuntimeError("Could not open webcam. Check CAMERA_INDEX and Windows camera permissions.")
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError("Webcam opened but no frame was returned.")
        frame = cv2.resize(frame, (640, 480))
        path = ARTIFACTS / f"webcam_{int(time.time())}.jpg"
        if not cv2.imwrite(str(path), frame):
            raise RuntimeError("Could not save webcam snapshot.")
        return str(path)
    finally:
        cap.release()

def desktop_screenshot():
    path = ARTIFACTS / f"desktop_{int(time.time())}.png"
    with mss.mss() as sct:
        sct.shot(output=str(path))
    return str(path)

def open_website(url):
    url = url.strip()
    if not url.startswith(("https://", "http://")):
        url = "https://" + url
    webbrowser.open(url)
    return f"Opened website: {url}"


def search_public_web(query, limit=5):
    query = query.strip()
    if not query:
        raise ValueError("Enter a search query.")
    if len(query) > 300:
        raise ValueError("Search queries are limited to 300 characters.")
    if not 1 <= limit <= 5:
        raise ValueError("Search result limit must be between 1 and 5.")

    url = "https://www.bing.com/search?format=rss&q=" + urllib.parse.quote_plus(query)
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "AstraDesktopAgent/1.0"}
    )
    with urllib.request.urlopen(request, timeout=12) as response:
        content = response.read(1_000_001)
    if len(content) > 1_000_000:
        raise RuntimeError("Search response exceeded the 1 MB safety limit.")

    root = ET.fromstring(content)
    results = []
    for item in root.findall(".//item"):
        title = html.unescape(item.findtext("title", "")).strip()
        link = item.findtext("link", "").strip()
        description = html.unescape(item.findtext("description", "")).strip()
        description = re.sub(r"<[^>]*>", " ", description)
        description = re.sub(r"\s+", " ", description).strip()
        if title and link.startswith("https://"):
            results.append({
                "title": title[:250],
                "url": link[:2000],
                "summary": description[:800]
            })
        if len(results) >= limit:
            break
    return url, results


def open_app(app):
    allowed = {
        "notepad": "notepad.exe",
        "calculator": "calc.exe",
        "paint": "mspaint.exe",
        "file explorer": "explorer.exe",
    }
    key = app.strip().lower()
    if key not in allowed:
        raise ValueError("Allowed apps: Notepad, Calculator, Paint, File Explorer.")
    os.startfile(allowed[key])
    return f"Opened {key}."

def move_mouse(x, y):
    screen_w, screen_h = pyautogui.size()
    x = max(0, min(int(x), screen_w - 1))
    y = max(0, min(int(y), screen_h - 1))
    pyautogui.moveTo(x, y, duration=0.2)
    return f"Moved mouse to {x}, {y}."

def type_text(text):
    # Explicitly limited to non-sensitive, user-approved text. No password handling.
    if len(text) > 500:
        raise ValueError("Text entry is limited to 500 characters.")
    pyautogui.write(text, interval=0.02)
    return "Typed the supplied text into the currently focused window."

def press_key(key):
    allowed = {"enter", "tab", "esc", "escape", "up", "down", "left", "right",
               "home", "end", "pageup", "pagedown", "backspace"}
    key = key.lower()
    if key not in allowed:
        raise ValueError(f"Key not allowed. Choose from: {', '.join(sorted(allowed))}")
    pyautogui.press("esc" if key == "escape" else key)
    return f"Pressed {key}."
