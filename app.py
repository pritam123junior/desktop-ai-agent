import sys
import os
import re
import json
import sqlite3
import tempfile
import threading
from pathlib import Path

os.environ["QT_LOGGING_RULES"] = "qt.qpa.window.warning=false"
import traceback
import cv2

from PySide6.QtCore import QSettings, QThread, QTimer, Signal, Qt, QUrl, QSize
from PySide6.QtGui import QDesktopServices, QImage, QImageReader, QPixmap
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLineEdit, QLabel, QMessageBox, QCheckBox, QComboBox,
    QFrame, QScrollArea, QDialog, QDialogButtonBox, QPlainTextEdit,
    QFileDialog, QListWidget, QListWidgetItem, QFormLayout
)

from hybrid_agent import HybridAgent
from desktop import (
    webcam_snapshot,
    desktop_screenshot,
    open_website,
    open_app,
    search_public_web
)
from media_library import IMAGE_EXTENSIONS, VIDEO_EXTENSIONS, MediaLibrary
from memory_store import MemoryStore, extract_memory_candidates

from settings import (
    CAMERA_INDEX,
    DEFAULT_SYSTEM_PROMPT
)
from voice import (
    audio_input_devices,
    audio_output_devices,
    listen_until_silence,
    speak
)
STYLESHEET = """
QMainWindow, QWidget { background: #0b1020; color: #e8edf7; font-family: 'Segoe UI'; font-size: 10pt; }
QFrame#Sidebar { background: #101827; border-right: 1px solid #202c40; }
QFrame#TopBar { background: #0f1726; border-bottom: 1px solid #202c40; }
QFrame#Composer { background: #111a2a; border: 1px solid #2b3a52; border-radius: 16px; }
QFrame#UserBubble { background: #1b3455; border: 1px solid #2c4d77; border-radius: 14px; }
QFrame#AssistantBubble { background: #141e2e; border: 1px solid #27364b; border-radius: 14px; }
QPushButton { background: #1a2638; color: #edf3fb; border: 1px solid #30415a; border-radius: 9px; padding: 9px 12px; }
QPushButton:hover { background: #243650; border-color: #56749d; }
QPushButton:pressed { background: #172235; }
QPushButton#Primary { background: #496fe3; border: 1px solid #6688f1; font-weight: 650; }
QPushButton#Primary:hover { background: #5b7df0; }
QPushButton#Quiet { background: transparent; border: 1px solid transparent; text-align: left; }
QPushButton#Quiet:hover { background: #1b293d; border-color: #2b3b53; }
QLineEdit, QPlainTextEdit, QTextEdit, QComboBox { background: #0d1523; color: #eef3fb; border: 1px solid #2b3a50; border-radius: 9px; padding: 10px; selection-background-color: #496fe3; }
QLineEdit:focus, QPlainTextEdit:focus { border: 1px solid #7895f7; }
QLabel#Muted { color: #9baac0; }
QLabel#Brand { color: #f5f8ff; font-size: 16pt; font-weight: 700; }
QLabel#Section { color: #a7b6cc; font-size: 8pt; font-weight: 700; letter-spacing: 1px; }
QScrollArea { border: none; background: transparent; }
QCheckBox { color: #b7c0ce; spacing: 8px; }
QDialog { background: #171b24; }
"""

class SpeechWorker(QThread):
    failed = Signal(str)

    def __init__(self, text, voice, output_device):
        super().__init__()
        self.text = text
        self.voice = voice
        self.output_device = output_device

    def run(self):
        try:
            speak(
                self.text,
                voice=self.voice,
                output_device=self.output_device
            )
        except Exception as error:
            self.failed.emit(str(error))


class VoiceChatWorker(QThread):
    transcript_ready = Signal(str)
    failed = Signal(str)

    def __init__(self, microphone_device, voice_sensitivity):
        super().__init__()
        self.microphone_device = microphone_device
        self.voice_sensitivity = voice_sensitivity
        self.stop_requested = threading.Event()

    def stop(self):
        self.stop_requested.set()

    def run(self):
        try:
            text = listen_until_silence(
                max_seconds=30,
                device=self.microphone_device,
                sensitivity=self.voice_sensitivity,
                stop_event=self.stop_requested,
            )
            if not self.stop_requested.is_set():
                self.transcript_ready.emit(text)
        except Exception as error:
            if not self.stop_requested.is_set():
                self.failed.emit(str(error))


class CameraPreviewWorker(QThread):
    frame_ready = Signal(object, bytes)
    failed = Signal(str)

    def __init__(self):
        super().__init__()
        self.stop_requested = threading.Event()
        self.error = None

    def stop(self):
        self.stop_requested.set()

    def run(self):
        capture = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
        try:
            if not capture.isOpened():
                raise RuntimeError(
                    "Could not open webcam. Check CAMERA_INDEX and Windows camera permissions."
                )
            while not self.stop_requested.is_set():
                ok, frame = capture.read()
                if not ok:
                    raise RuntimeError("Webcam stopped returning frames.")
                height, width = frame.shape[:2]
                if width > 640:
                    frame = cv2.resize(
                        frame,
                        (640, max(1, round(height * 640 / width)))
                    )
                encoded, jpeg = cv2.imencode(
                    ".jpg",
                    frame,
                    [cv2.IMWRITE_JPEG_QUALITY, 75]
                )
                if not encoded:
                    raise RuntimeError("Could not encode webcam preview frame.")
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                height, width, _ = rgb.shape
                image = QImage(
                    rgb.data,
                    width,
                    height,
                    rgb.strides[0],
                    QImage.Format.Format_RGB888
                ).copy()
                self.frame_ready.emit(image, jpeg.tobytes())
                self.msleep(100)
        except Exception as error:
            if not self.stop_requested.is_set():
                self.error = str(error)
                self.failed.emit(str(error))
        finally:
            capture.release()


class Worker(QThread):
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def run(self):
        try:
            self.done.emit(self.fn())
        except Exception:
            self.failed.emit(traceback.format_exc())


class MemoryDialog(QDialog):
    def __init__(self, memory_store, parent=None):
        super().__init__(parent)
        self.memory_store = memory_store
        self.setWindowTitle("Assistant memory")
        self.resize(640, 560)
        layout = QVBoxLayout(self)
        title = QLabel("Saved memories")
        title.setStyleSheet("font-size: 16pt; font-weight: 700;")
        layout.addWidget(title)
        note = QLabel(
            "Memories are stored locally in plain text and are not sent to "
            "OpenRouter. You can edit or delete them here. "
            "Credentials are never saved."
        )
        note.setObjectName("Muted")
        note.setWordWrap(True)
        layout.addWidget(note)
        self.items = QListWidget()
        self.items.currentItemChanged.connect(self.load_selected)
        layout.addWidget(self.items, 1)
        self.fact = QLineEdit()
        self.fact.setPlaceholderText("Add a personal preference or fact")
        layout.addWidget(self.fact)
        row = QHBoxLayout()
        self.category = QComboBox()
        for label, value in (
            ("Preference", "preference"),
            ("Profile", "profile"),
            ("Contact / location", "contact"),
            ("Goal", "goal"),
            ("Note", "note")
        ):
            self.category.addItem(label, value)
        row.addWidget(self.category, 1)
        new_btn = QPushButton("New")
        new_btn.clicked.connect(self.new_memory)
        row.addWidget(new_btn)
        self.save_btn = QPushButton("Add memory")
        self.save_btn.clicked.connect(self.save_memory)
        row.addWidget(self.save_btn)
        self.delete_btn = QPushButton("Delete selected")
        self.delete_btn.clicked.connect(self.delete_memory)
        row.addWidget(self.delete_btn)
        layout.addLayout(row)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.refresh()

    def refresh(self):
        self.items.clear()
        for memory in self.memory_store.list_memories():
            item = QListWidgetItem(
                f"[{memory['category']}] {memory['fact']}  ·  "
                f"{memory['updated_at'][:10]}"
            )
            item.setData(Qt.ItemDataRole.UserRole, memory["id"])
            self.items.addItem(item)
        self.fact.clear()
        self.save_btn.setText("Add memory")

    def new_memory(self):
        self.items.clearSelection()
        self.fact.clear()
        self.save_btn.setText("Add memory")

    def load_selected(self, current, previous):
        if current is None:
            return
        memory_id = current.data(Qt.ItemDataRole.UserRole)
        memory = next(
            (
                entry for entry in self.memory_store.list_memories()
                if entry["id"] == memory_id
            ),
            None
        )
        if memory is None:
            return
        self.fact.setText(memory["fact"])
        index = self.category.findData(memory["category"])
        if index >= 0:
            self.category.setCurrentIndex(index)
        self.save_btn.setText("Save changes")

    def save_memory(self):
        current = self.items.currentItem()
        fact = self.fact.text()
        try:
            if current is None:
                added = self.memory_store.add(
                    fact,
                    self.category.currentData()
                )
                if not added:
                    QMessageBox.information(
                        self,
                        "Already saved",
                        "That memory already exists."
                    )
                    return
            else:
                self.memory_store.update(
                    current.data(Qt.ItemDataRole.UserRole),
                    fact,
                    self.category.currentData()
                )
        except (ValueError, sqlite3.Error) as error:
            QMessageBox.warning(self, "Memory not saved", str(error))
            return
        self.refresh()

    def delete_memory(self):
        current = self.items.currentItem()
        if current is None:
            return
        answer = QMessageBox.question(
            self,
            "Delete memory",
            f"Delete this saved memory?\n{current.text()}",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No
        )
        if answer == QMessageBox.StandardButton.Yes:
            self.memory_store.delete(
                current.data(Qt.ItemDataRole.UserRole)
            )
            self.refresh()


class GalleryDialog(QDialog):
    def __init__(self, media_library, parent=None):
        super().__init__(parent)
        self.media_library = media_library
        self.setWindowTitle("Media gallery")
        self.resize(900, 600)
        layout = QVBoxLayout(self)
        title = QLabel("Local media gallery")
        title.setStyleSheet("font-size: 16pt; font-weight: 700;")
        layout.addWidget(title)
        body = QHBoxLayout()
        self.items = QListWidget()
        self.items.currentItemChanged.connect(self.preview_selected)
        body.addWidget(self.items, 1)
        self.preview = QLabel("Select an image or video")
        self.preview.setObjectName("Muted")
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setMinimumSize(420, 300)
        self.preview.setWordWrap(True)
        self.preview.setStyleSheet(
            "background: #090c11; border: 1px solid #343e4e; border-radius: 8px;"
        )
        body.addWidget(self.preview, 2)
        layout.addLayout(body, 1)
        buttons_row = QHBoxLayout()
        self.open_btn = QPushButton("Open selected video")
        self.open_btn.clicked.connect(self.open_selected)
        buttons_row.addWidget(self.open_btn)
        self.delete_btn = QPushButton("Delete selected")
        self.delete_btn.clicked.connect(self.delete_selected)
        buttons_row.addWidget(self.delete_btn)
        folder_btn = QPushButton("Open gallery folder")
        folder_btn.clicked.connect(self.open_gallery_folder)
        buttons_row.addWidget(folder_btn)
        layout.addLayout(buttons_row)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.refresh()

    def refresh(self):
        self.items.clear()
        for path in self.media_library.list_media():
            size_mb = path.stat().st_size / (1024 * 1024)
            item = QListWidgetItem(f"{path.name}  ·  {size_mb:.1f} MB")
            item.setData(Qt.ItemDataRole.UserRole, str(path))
            self.items.addItem(item)
        if self.items.count() == 0:
            self.preview.setText("Your gallery is empty.")
            self.preview.setPixmap(QPixmap())

    def preview_selected(self, current, previous):
        if current is None:
            return
        path = Path(current.data(Qt.ItemDataRole.UserRole))
        if path.suffix.lower() in VIDEO_EXTENSIONS:
            self.preview.setPixmap(QPixmap())
            self.preview.setText(
                f"Video saved locally:\n{path.name}\n\n"
                "Open it with your default video player."
            )
            return
        reader = QImageReader(str(path))
        reader.setScaledSize(QSize(900, 700))
        image = reader.read()
        if image.isNull():
            self.preview.setPixmap(QPixmap())
            self.preview.setText("This image could not be previewed.")
            return
        pixmap = QPixmap.fromImage(image).scaled(
            self.preview.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation
        )
        self.preview.setText("")
        self.preview.setPixmap(pixmap)

    def open_selected(self):
        current = self.items.currentItem()
        if current is None:
            return
        path = Path(current.data(Qt.ItemDataRole.UserRole))
        if path.suffix.lower() not in VIDEO_EXTENSIONS:
            QMessageBox.information(
                self,
                "Select a video",
                "Choose a video to open."
            )
            return
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(path))):
            QMessageBox.warning(
                self,
                "Could not open video",
                "Windows could not open this video with the default application."
            )

    def open_gallery_folder(self):
        if not QDesktopServices.openUrl(
            QUrl.fromLocalFile(str(self.media_library.root))
        ):
            QMessageBox.warning(
                self,
                "Could not open gallery",
                "Windows could not open the media library folder."
            )

    def delete_selected(self):
        current = self.items.currentItem()
        if current is None:
            return
        answer = QMessageBox.question(
            self,
            "Delete media",
            f"Permanently delete this file?\n{current.text()}",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        try:
            self.media_library.delete_media(
                current.data(Qt.ItemDataRole.UserRole)
            )
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, "Could not delete media", str(error))
            return
        self.refresh()


class SettingsDialog(QDialog):
    def __init__(
        self,
        system_prompt,
        speech_voice,
        voice_sensitivity,
        camera_interval,
        response_length,
        microphone_device,
        speaker_device,
        save_camera_frames,
        memory_mode,
        parent=None
    ):
        super().__init__(parent)
        self.setWindowTitle("Assistant settings")
        self.setMinimumSize(640, 520)
        self.resize(760, 700)
        dialog_layout = QVBoxLayout(self)
        self.scroll_area = QScrollArea()
        self.scroll_area.setObjectName("settingsScrollArea")
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        content = QWidget()
        layout = QVBoxLayout(content)
        title = QLabel("Assistant behaviour")
        title.setStyleSheet("font-size: 16pt; font-weight: 700;")
        layout.addWidget(title)
        layout.addWidget(QLabel("Edit the system instructions that shape the assistant's responses."))
        self.prompt = QPlainTextEdit()
        self.prompt.setPlainText(system_prompt)
        self.prompt.setMinimumHeight(140)
        layout.addWidget(self.prompt, 1)
        form = QFormLayout()
        form.setFieldGrowthPolicy(
            QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow
        )
        self.voice = QComboBox()
        self.voice.addItem("Guy · US male", "en-US-GuyNeural")
        self.voice.addItem("Christopher · US male", "en-US-ChristopherNeural")
        voice_index = self.voice.findData(speech_voice)
        self.voice.setCurrentIndex(max(0, voice_index))
        form.addRow("Spoken voice", self.voice)

        self.voice_sensitivity = QComboBox()
        self.voice_sensitivity.addItem("High · quiet speech", "high")
        self.voice_sensitivity.addItem("Normal", "normal")
        self.voice_sensitivity.addItem("Low · noisy room", "low")
        sensitivity_index = self.voice_sensitivity.findData(voice_sensitivity)
        self.voice_sensitivity.setCurrentIndex(max(0, sensitivity_index))
        form.addRow("Microphone sensitivity", self.voice_sensitivity)

        self.camera_interval = QComboBox()
        for seconds in (15, 30, 60):
            self.camera_interval.addItem(f"Every {seconds} seconds", seconds)
        interval_index = self.camera_interval.findData(camera_interval)
        self.camera_interval.setCurrentIndex(max(0, interval_index))
        form.addRow("Camera coaching interval", self.camera_interval)

        self.save_camera_frames = QCheckBox(
            "Save sampled camera frames to the local gallery"
        )
        self.save_camera_frames.setToolTip(
            "Saves one camera frame per coaching interval. Frames accumulate "
            "until you remove them from Media gallery."
        )
        self.save_camera_frames.setChecked(save_camera_frames)
        form.addRow("", self.save_camera_frames)

        self.response_length = QComboBox()
        self.response_length.addItem("Short", "short")
        self.response_length.addItem("Medium", "medium")
        self.response_length.addItem("Long", "long")
        length_index = self.response_length.findData(response_length)
        self.response_length.setCurrentIndex(max(0, length_index))
        form.addRow("Default reply length", self.response_length)

        self.memory_mode = QComboBox()
        self.memory_mode.addItem("Off", "off")
        self.memory_mode.addItem("Ask before saving each fact", "ask")
        self.memory_mode.addItem(
            "Save preferences; ask before contact/location details",
            "auto_non_sensitive"
        )
        memory_index = self.memory_mode.findData(memory_mode)
        self.memory_mode.setCurrentIndex(max(0, memory_index))
        form.addRow("Automatic memory", self.memory_mode)

        self.microphone = QComboBox()
        self.microphone.addItem("System default", -1)
        audio_warnings = []
        try:
            for index, name in audio_input_devices():
                self.microphone.addItem(f"{name} · device {index}", index)
        except Exception as error:
            audio_warnings.append(f"Could not list microphones: {error}")
        mic_index = self.microphone.findData(
            microphone_device if microphone_device is not None else -1
        )
        if mic_index < 0:
            mic_index = self.microphone.count()
            self.microphone.addItem(
                f"Saved microphone unavailable · device {microphone_device}",
                microphone_device
            )
        self.microphone.setCurrentIndex(mic_index)
        form.addRow("Microphone", self.microphone)

        self.speaker = QComboBox()
        self.speaker.addItem("System default", "")
        try:
            for name in audio_output_devices():
                self.speaker.addItem(name, name)
        except Exception as error:
            audio_warnings.append(f"Could not list speakers: {error}")
        speaker_index = self.speaker.findData(speaker_device or "")
        if speaker_index < 0:
            speaker_index = self.speaker.count()
            self.speaker.addItem(
                f"Saved speaker unavailable · {speaker_device}",
                speaker_device
            )
        self.speaker.setCurrentIndex(speaker_index)
        form.addRow("Speaker", self.speaker)
        layout.addLayout(form)

        memory_note = QLabel(
            "Automatic memory extracts explicit statements such as "
            "'I like…', 'I prefer…', and 'My name is…'. Other facts can be "
            "added manually in Memory. Contact and location details need approval."
        )
        memory_note.setObjectName("Muted")
        memory_note.setWordWrap(True)
        layout.addWidget(memory_note)
        note = QLabel(
            "Voice and camera start only when you press their buttons. Desktop "
            "tools work in normal chat and Agent Mode, but opening apps/sites "
            "and creating files still require confirmation. Uploads and final "
            "website submissions remain manual."
        )
        if audio_warnings:
            note.setText(note.text() + "\n" + "\n".join(audio_warnings))
        note.setObjectName("Muted")
        note.setWordWrap(True)
        layout.addWidget(note)
        models = QLabel(
            "Task and image analysis use OpenRouter models from .env.\n"
            "Speech recognition runs locally. Camera frames are sent only "
            "while a camera feature is explicitly active."
        )
        models.setObjectName("Muted")
        layout.addWidget(models)
        layout.addStretch(1)
        self.scroll_area.setWidget(content)
        dialog_layout.addWidget(self.scroll_area, 1)

        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save
            | QDialogButtonBox.StandardButton.Cancel
        )
        self.buttons.setObjectName("settingsButtons")
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        dialog_layout.addWidget(self.buttons)


class MainWindow(QMainWindow):
    tool_approval_requested = Signal(str, object, object, object)

    def __init__(self):
        super().__init__()
        self.setWindowTitle("JARVIS | AI Agent Workspace")
        self.resize(1280, 850)
        self.setMinimumSize(900, 620)
        self.settings_store = QSettings("Astra", "DesktopAIAgent")
        self.agent = HybridAgent()
        self.media_library = MediaLibrary()
        self.memory_store = MemoryStore()
        self.last_image = None
        self.last_image_is_temporary = False
        self.last_attachment_is_video = False
        self.pending_memory_text = ""
        self.worker = None
        self.system_prompt = self.settings_store.value(
            "system_prompt", DEFAULT_SYSTEM_PROMPT, type=str
        )
        self.speech_voice = self.settings_store.value(
            "speech_voice", "en-US-GuyNeural", type=str
        )
        self.voice_sensitivity = self.settings_store.value(
            "voice_sensitivity", "high", type=str
        )
        self.camera_interval = self.settings_store.value(
            "camera_interval", 15, type=int
        )
        self.save_camera_frames = self.settings_store.value(
            "save_camera_frames", False, type=bool
        )
        self.memory_mode = self.settings_store.value(
            "memory_mode", "auto_non_sensitive", type=str
        )
        self.response_length = self.settings_store.value(
            "response_length", "short", type=str
        )
        microphone_index = self.settings_store.value(
            "microphone_device", -1, type=int
        )
        self.microphone_device = (
            microphone_index if microphone_index >= 0 else None
        )
        self.speaker_device = self.settings_store.value(
            "speaker_device", "", type=str
        )
        self.busy = False
        self.speech_worker = None
        self.speech_queue = []
        self.voice_chat_active = False
        self.voice_chat_worker = None  # legacy turn-based worker
        self.camera_coach_active = False
        self.agent_mode_active = False
        self.agent_mode_owns_camera = False
        self.camera_worker = None
        self.latest_camera_jpeg = None
        self.shutdown_requested = False
        self.camera_timer = QTimer(self)
        self.camera_timer.setSingleShot(True)
        self.camera_timer.timeout.connect(self.run_camera_coach_cycle)
        self.camera_frame_timer = QTimer(self)
        self.camera_frame_timer.timeout.connect(self.save_camera_frame)
        shell = QWidget()
        root = QHBoxLayout(shell)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # Sidebar
        sidebar = QFrame()
        sidebar.setObjectName("Sidebar")
        sidebar.setFixedWidth(245)
        sidebar_scroll = QScrollArea()
        sidebar_scroll.setFrameShape(QFrame.Shape.NoFrame)
        sidebar_scroll.setWidgetResizable(True)
        sidebar_scroll.setFixedWidth(245)
        sidebar_scroll.setWidget(sidebar)
        side = QVBoxLayout(sidebar)
        side.setContentsMargins(16, 22, 16, 18)
        side.setSpacing(12)
        brand = QLabel("✦  JARVIS")
        brand.setObjectName("Brand")
        side.addWidget(brand)
        tagline = QLabel("OPENROUTER AGENT WORKSPACE")
        tagline.setObjectName("Muted")
        tagline.setStyleSheet("font-size: 8pt; letter-spacing: 1px;")
        side.addWidget(tagline)
        self.new_chat_btn = QPushButton("＋   New conversation")
        self.new_chat_btn.setObjectName("Primary")
        side.addWidget(self.new_chat_btn)
        self.memory_btn = QPushButton("▤   Memory")
        self.memory_btn.setObjectName("Quiet")
        self.gallery_btn = QPushButton("▧   Media gallery")
        self.gallery_btn.setObjectName("Quiet")
        side.addWidget(self.memory_btn)
        side.addWidget(self.gallery_btn)
        self.memory_status = QLabel()
        self.memory_status.setObjectName("Muted")
        side.addWidget(self.memory_status)
        side.addSpacing(14)
        section = QLabel("AGENT CONTROLS")
        section.setObjectName("Section")
        side.addWidget(section)
        self.browser_mode = QCheckBox("Read-only web mode")
        self.browser_mode.setToolTip(
            "When enabled, explicit search requests in normal or voice chat "
            "send the query to Bing, open its results in your default browser, "
            "and summarize public search snippets. No page clicks, uploads, "
            "form submissions, or arbitrary PC control."
        )
        self.browser_mode_status = QLabel("Web mode off")
        self.browser_mode_status.setObjectName("Muted")
        side.addWidget(self.browser_mode)
        side.addWidget(self.browser_mode_status)
        self.webcam_btn = QPushButton("◉   Camera snapshot")
        self.webcam_btn.setObjectName("Quiet")
        self.screen_btn = QPushButton("▣   Capture screen")
        self.screen_btn.setObjectName("Quiet")
        self.listen_btn = QPushButton("🎙   Voice dictation")
        self.listen_btn.setObjectName("Quiet")
        self.voice_chat_btn = QPushButton("Start Agent Mode · voice + camera")
        self.voice_chat_btn.setObjectName("Primary")
        self.voice_status = QLabel("Voice chat off")
        self.voice_status.setObjectName("Muted")
        self.camera_coach_btn = QPushButton("Start camera coach")
        self.camera_coach_btn.setObjectName("Quiet")
        self.camera_status = QLabel("Camera coach off")
        self.camera_status.setObjectName("Muted")
        self.camera_preview = QLabel("Preview off")
        self.camera_preview.setObjectName("CameraPreview")
        self.camera_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.camera_preview.setWordWrap(True)
        self.camera_preview.setFixedSize(210, 158)
        self.camera_preview.setStyleSheet(
            "background: #090c11; border: 1px solid #343e4e; border-radius: 8px;"
        )
        self.test_btn = QPushButton("⌁   Test OpenRouter API")
        self.test_btn.setObjectName("Quiet")
        for b in (
            self.webcam_btn, self.screen_btn, self.listen_btn, self.voice_chat_btn,
            self.voice_status, self.camera_coach_btn, self.camera_status,
            self.camera_preview, self.test_btn
        ):
            side.addWidget(b)
        side.addSpacing(14)
        section2 = QLabel("QUICK ACTIONS")
        section2.setObjectName("Section")
        side.addWidget(section2)
        self.app_name = QLineEdit()
        self.app_name.setPlaceholderText("Notepad, Calculator…")
        side.addWidget(self.app_name)
        self.open_app_btn = QPushButton("Open desktop app")
        self.open_app_btn.setObjectName("Quiet")
        side.addWidget(self.open_app_btn)
        self.url = QLineEdit()
        self.url.setPlaceholderText("https://website.com")
        side.addWidget(self.url)
        self.open_url_btn = QPushButton("Open website")
        self.open_url_btn.setObjectName("Quiet")
        side.addWidget(self.open_url_btn)
        side.addStretch(1)
        self.settings_btn = QPushButton("⚙   Assistant settings")
        self.settings_btn.setObjectName("Quiet")
        side.addWidget(self.settings_btn)
        self.speak_check = QCheckBox("Read responses aloud")
        self.speak_check.setChecked(
            self.settings_store.value("read_aloud", False, type=bool)
        )
        side.addWidget(self.speak_check)
        provider_badge = QLabel("●  OPENROUTER · APPROVAL-GATED TOOLS")
        provider_badge.setObjectName("Muted")
        provider_badge.setStyleSheet("font-size: 8pt; color: #7bd6a5;")
        side.addWidget(provider_badge)
        root.addWidget(sidebar_scroll)

        # Main chat area
        main = QWidget()
        main_layout = QVBoxLayout(main)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)
        top = QFrame()
        top.setObjectName("TopBar")
        top_layout = QHBoxLayout(top)
        top_layout.setContentsMargins(26, 16, 26, 16)
        heading_col = QVBoxLayout()
        heading = QLabel("JARVIS Agent")
        heading.setStyleSheet("font-size: 14pt; font-weight: 700;")
        subheading = QLabel(
            "OpenRouter models · Local voice · Approval-gated desktop tools"
        )
        subheading.setObjectName("Muted")
        subheading.setStyleSheet("font-size: 9pt;")
        heading_col.addWidget(heading)
        heading_col.addWidget(subheading)
        top_layout.addLayout(heading_col)
        top_layout.addStretch(1)
        self.status = QLabel("● Ready")
        self.status.setStyleSheet("color: #7bd6a5; font-weight: 600;")
        top_layout.addWidget(self.status)
        main_layout.addWidget(top)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.chat_content = QWidget()
        self.chat_layout = QVBoxLayout(self.chat_content)
        self.chat_layout.setContentsMargins(34, 26, 34, 26)
        self.chat_layout.setSpacing(18)
        self.chat_layout.addStretch(1)
        self.scroll.setWidget(self.chat_content)
        main_layout.addWidget(self.scroll, 1)

        # Composer
        composer_wrap = QWidget()
        composer_layout = QVBoxLayout(composer_wrap)
        composer_layout.setContentsMargins(28, 10, 28, 20)
        self.attachment_label = QLabel(
            "No media attached · camera and screen captures are on-demand"
        )
        self.attachment_label.setObjectName("Muted")
        self.attachment_label.setStyleSheet("font-size: 8pt;")
        composer_layout.addWidget(self.attachment_label)
        composer = QFrame()
        composer.setObjectName("Composer")
        composer_row = QHBoxLayout(composer)
        composer_row.setContentsMargins(12, 8, 10, 8)
        self.prompt = QLineEdit()
        self.prompt.setFrame(False)
        self.prompt.setPlaceholderText("Message JARVIS…  Ask a question or tell it what to do")
        self.prompt.setMinimumHeight(42)
        self.dictate_btn = QPushButton("🎙")
        self.dictate_btn.setToolTip(
            "Dictate in English. Recording ends after a pause or at 30 seconds."
        )
        self.dictate_btn.setAccessibleName("Dictate message")
        self.dictate_btn.setFixedSize(48, 42)
        self.send_btn = QPushButton("Send  ↑")
        self.send_btn.setObjectName("Primary")
        self.send_btn.setMinimumWidth(92)
        self.upload_btn = QPushButton("Attach")
        self.upload_btn.setToolTip(
            "Upload one image or video. It is copied to the local gallery and "
            "sent to your configured OpenRouter vision model for analysis. Images: max 50 MB; "
            "videos: max 500 MB and 10 minutes."
        )
        composer_row.addWidget(self.prompt, 1)
        composer_row.addWidget(self.upload_btn)
        composer_row.addWidget(self.dictate_btn)
        composer_row.addWidget(self.send_btn)
        composer_layout.addWidget(composer)
        hint = QLabel(
            "Enter to send  ·  OpenRouter task + vision models  ·  Agent Mode activates camera and microphone only when started"
        )
        hint.setObjectName("Muted")
        hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hint.setStyleSheet("font-size: 8pt; padding-top: 5px;")
        composer_layout.addWidget(hint)
        main_layout.addWidget(composer_wrap)
        root.addWidget(main, 1)
        self.setCentralWidget(shell)

        self.new_chat_btn.clicked.connect(self.new_chat)
        self.memory_btn.clicked.connect(self.open_memory)
        self.gallery_btn.clicked.connect(self.open_gallery)
        self.webcam_btn.clicked.connect(self.capture_webcam)
        self.screen_btn.clicked.connect(self.capture_screen)
        self.listen_btn.clicked.connect(self.listen)
        self.voice_chat_btn.clicked.connect(self.toggle_agent_mode)
        self.camera_coach_btn.clicked.connect(self.toggle_camera_coach)
        self.test_btn.clicked.connect(self.test_openrouter_api)
        self.send_btn.clicked.connect(self.ask)
        self.dictate_btn.clicked.connect(self.listen)
        self.upload_btn.clicked.connect(self.upload_media)
        self.browser_mode.toggled.connect(self.update_browser_mode_status)
        self.prompt.returnPressed.connect(self.ask)
        self.open_app_btn.clicked.connect(self.launch_app)
        self.open_url_btn.clicked.connect(self.launch_url)
        self.settings_btn.clicked.connect(self.open_settings)
        self.tool_approval_requested.connect(self.confirm_tool_action)
        self.agent.set_tool_approval_callback(self.request_tool_approval)
        self.speak_check.stateChanged.connect(
            lambda checked: self.settings_store.setValue("read_aloud", bool(checked))
        )

        self.update_memory_status()
        self.add_welcome()

    def add_welcome(self):
        wrap = QWidget()
        lay = QVBoxLayout(wrap)
        lay.setContentsMargins(0, 35, 0, 0)
        lay.setSpacing(10)
        icon = QLabel("✦")
        icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        icon.setStyleSheet("font-size: 34pt; color: #9386ff;")
        title = QLabel("How can I help you today?")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setStyleSheet("font-size: 21pt; font-weight: 700; color: #f4f5fb;")
        desc = QLabel("Chat, ask questions, inspect a snapshot, or launch a desktop task.")
        desc.setAlignment(Qt.AlignmentFlag.AlignCenter)
        desc.setObjectName("Muted")
        lay.addWidget(icon)
        lay.addWidget(title)
        lay.addWidget(desc)
        self.chat_layout.insertWidget(self.chat_layout.count() - 1, wrap)

    def add_message(self, role, text):
        outer = QWidget()
        row = QHBoxLayout(outer)
        row.setContentsMargins(0, 0, 0, 0)
        bubble = QFrame()
        bubble.setObjectName("UserBubble" if role == "You" else "AssistantBubble")
        bubble.setMaximumWidth(790)
        box = QVBoxLayout(bubble)
        box.setContentsMargins(16, 12, 16, 12)
        name = QLabel("YOU" if role == "You" else "✦  JARVIS")
        name.setStyleSheet("font-size: 8pt; font-weight: 700; color: #a9b6cb;")
        body = QLabel(text)
        body.setWordWrap(True)
        body.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        body.setStyleSheet("font-size: 10pt; line-height: 1.4; color: #edf1f8;")
        box.addWidget(name)
        box.addWidget(body)
        if role != "You":
            play_audio = QPushButton("▶  Read aloud")
            play_audio.setObjectName("Quiet")
            play_audio.setToolTip("Play this assistant response")
            play_audio.clicked.connect(
                lambda checked=False, message=text: self.start_speech(message)
            )
            box.addWidget(play_audio, 0, Qt.AlignmentFlag.AlignLeft)
        if role == "You":
            row.addStretch(1)
            row.addWidget(bubble)
        else:
            row.addWidget(bubble)
            row.addStretch(1)
        self.chat_layout.insertWidget(self.chat_layout.count() - 1, outer)
        self.scroll.verticalScrollBar().setValue(self.scroll.verticalScrollBar().maximum())

    def run_worker(self, fn, callback):
        if self.busy or self.shutdown_requested:
            return
        self.busy = True
        self.set_busy(True)
        self.worker = Worker(fn)
        self.worker.done.connect(lambda result: self.finish_worker(result, callback))
        self.worker.failed.connect(self.fail_worker)
        self.worker.finished.connect(self.finish_close_if_idle)
        self.worker.start()

    def finish_worker(self, result, callback):
        self.busy = False
        self.set_busy(False)
        if self.shutdown_requested:
            return
        callback(result)

    def fail_worker(self, error):
        self.busy = False
        self.set_busy(False)
        self.pending_memory_text = ""
        self.status.setText("● Error")
        self.status.setStyleSheet("color: #ff8c8c; font-weight: 600;")
        self.add_message("Astra", error.splitlines()[-1] if error else "Something went wrong.")
        if self.voice_chat_active:
            self.stop_voice_chat()
        if self.camera_coach_active:
            self.camera_timer.start(self.camera_interval * 1000)

    def set_busy(self, busy):
        input_enabled = not busy and not self.voice_chat_active
        self.send_btn.setEnabled(input_enabled)
        self.prompt.setEnabled(input_enabled)
        self.dictate_btn.setEnabled(input_enabled)
        self.listen_btn.setEnabled(input_enabled)
        self.upload_btn.setEnabled(input_enabled)
        self.browser_mode.setEnabled(not busy)
        self.status.setText("● Thinking…" if busy else "● Ready")
        self.status.setStyleSheet("color: #e8c879; font-weight: 600;" if busy else "color: #7bd6a5; font-weight: 600;")

    def request_tool_approval(self, name, arguments):
        if self.shutdown_requested:
            return False
        if threading.current_thread() is threading.main_thread():
            return self.confirm_tool_action_now(name, arguments)
        completed = threading.Event()
        result = {}
        self.tool_approval_requested.emit(name, arguments, completed, result)
        if not completed.wait(timeout=120):
            return False
        return bool(result.get("approved", False))

    def confirm_tool_action(self, name, arguments, completed, result):
        try:
            result["approved"] = self.confirm_tool_action_now(name, arguments)
        finally:
            completed.set()

    def confirm_tool_action_now(self, name, arguments):
        descriptions = {
            "open_app": f"Open the desktop app: {arguments.get('app', '')}",
            "open_website": f"Open this website: {arguments.get('url', '')}",
            "create_word_document": "Create a new Word document in the JARVIS output folder.",
            "create_excel_workbook": "Create a new Excel workbook in the JARVIS output folder.",
        }
        action = descriptions.get(name, "Allow this desktop action?")
        details = json.dumps(arguments, ensure_ascii=False)[:700]
        return QMessageBox.question(
            self,
            "Approve agent action",
            f"{action}\n\nParameters:\n{details}\n\nProceed?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        ) == QMessageBox.StandardButton.Yes

    def build_system_prompt(self):
        length_guidance = {
            "short": "Keep replies concise and brief.",
            "medium": "Use a moderate amount of detail.",
            "long": "Provide detailed, thorough replies.",
        }.get(self.response_length, "Keep replies concise and brief.")
        return f"{self.system_prompt}\n\n{length_guidance}"

    def ask(self):
        text = self.prompt.text().strip()
        if not text:
            text = "Describe the attached media." if self.last_image else ""
        if not text:
            return
        if self.busy or self.shutdown_requested:
            return

        self.prompt.clear()
        self.add_message("You", text)
        self.process_memory_candidates(text)

        if self.browser_mode.isChecked() and not self.last_image:
            match = re.search(
                r"(?i)\b(?:search(?:\s+the\s+web)?\s+for|search\s+for|look\s+up)\s+(.+)",
                text,
            )
            if match:
                query = match.group(1).strip(" .")
                if query:
                    def run_search():
                        search_url, results = search_public_web(query)
                        QDesktopServices.openUrl(QUrl(search_url))
                        lines = [f'Search results for "{query}":']
                        for index, result in enumerate(results, 1):
                            lines.append(
                                f"{index}. {result['title']} - {result['url']}\n"
                                f"   {result['summary']}"
                            )
                        if not results:
                            lines.append("No public search results were found.")
                        return "\n".join(lines)

                    self.run_worker(run_search, lambda answer: self.respond(answer))
                    return

        image_path = self.last_image
        is_temporary = self.last_image_is_temporary

        def run_chat():
            try:
                return self.agent.chat(
                    text,
                    self.build_system_prompt(),
                    image_path=image_path,
                    remember=image_path is None,
                )
            finally:
                if is_temporary and image_path:
                    Path(image_path).unlink(missing_ok=True)

        self.run_worker(run_chat, lambda answer: self.respond(answer))

    def respond(self, answer):
        self.clear_pending_attachment()
        self.add_message("Astra", answer)
        if self.voice_chat_active or self.speak_check.isChecked():
            self.start_speech(answer)

    def start_speech(self, text):
        if not text or self.shutdown_requested:
            return
        self.speech_queue.append(text)
        self.drain_speech_queue()

    def drain_speech_queue(self):
        if (
            self.shutdown_requested
            or self.speech_worker is not None
            or not self.speech_queue
        ):
            return
        text = self.speech_queue.pop(0)
        worker = SpeechWorker(
            text,
            self.speech_voice,
            self.speaker_device or None,
        )
        self.speech_worker = worker
        worker.failed.connect(
            lambda error: self.add_message("Astra", f"Speech playback failed: {error}")
        )
        worker.finished.connect(
            lambda worker=worker: self.speech_finished(worker)
        )
        worker.start()

    def speech_finished(self, worker):
        if self.speech_worker is worker:
            self.speech_worker = None
        if self.speech_queue:
            self.drain_speech_queue()
        elif self.voice_chat_active:
            QTimer.singleShot(300, self.listen_voice_turn)

    def capture_webcam(self):
        self.run_worker(
            lambda: self.prepare_captured_image(
                webcam_snapshot,
                "Camera snapshot attached",
                save_to_gallery=True
            ),
            self.media_prepared
        )

    def capture_screen(self):
        self.run_worker(
            lambda: self.prepare_captured_image(
                desktop_screenshot,
                "Screen capture attached",
                save_to_gallery=True
            ),
            self.media_prepared
        )

    def prepare_captured_image(self, capture, description, save_to_gallery):
        source = Path(capture())
        if save_to_gallery:
            saved_source = self.media_library.import_image(source)
            source.unlink()
            source = saved_source
        analysis_image = self.media_library.create_image_analysis_copy(source)
        return str(analysis_image), f"{description}: {source.name}", False

    def toggle_camera_coach(self):
        self.camera_coach_active = not self.camera_coach_active
        if self.camera_coach_active:
            self.camera_coach_btn.setText("Stop camera coach")
            self.camera_status.setText(
                f"Camera active · every {self.camera_interval}s"
            )
            welcome = (
                "Camera coaching is on. I’ll offer brief, supportive, "
                "non-sexual observations and safe suggestions based on the "
                "camera frames. You can stop coaching at any time."
            )
            self.add_message("Astra", welcome)
            self.start_speech(welcome)
            self.start_camera_preview()
            self.update_camera_frame_timer()
            self.run_camera_coach_cycle()
        else:
            self.camera_timer.stop()
            self.camera_frame_timer.stop()
            self.camera_coach_btn.setText("Start camera coach")
            self.camera_status.setText("Camera coach off")
            self.stop_camera_preview()
            self.add_message("Astra", "Camera coaching stopped.")

    def start_camera_preview(self):
        if self.camera_worker is not None and self.camera_worker.isRunning():
            return
        self.latest_camera_jpeg = None
        self.camera_preview.setPixmap(QPixmap())
        self.camera_preview.setText("Starting camera…")
        self.webcam_btn.setEnabled(False)
        worker = CameraPreviewWorker()
        self.camera_worker = worker
        worker.frame_ready.connect(self.update_camera_preview)
        worker.failed.connect(self.camera_preview_failed)
        worker.finished.connect(
            lambda worker=worker: self.camera_preview_finished(worker)
        )
        worker.start()

    def stop_camera_preview(self):
        self.latest_camera_jpeg = None
        self.camera_preview.setPixmap(QPixmap())
        self.camera_preview.setText("Preview off")
        if self.camera_worker is not None:
            self.camera_worker.stop()
            if not self.camera_worker.isRunning():
                self.webcam_btn.setEnabled(True)
        else:
            self.webcam_btn.setEnabled(True)

    def update_camera_preview(self, image, jpeg):
        if not self.camera_coach_active and not self.agent_mode_active:
            return
        self.latest_camera_jpeg = jpeg
        pixmap = QPixmap.fromImage(image).scaled(
            self.camera_preview.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation
        )
        self.camera_preview.setText("")
        self.camera_preview.setPixmap(pixmap)

    def camera_preview_failed(self, error):
        if not self.camera_coach_active and not self.agent_mode_active:
            return
        self.camera_coach_active = False
        self.camera_timer.stop()
        self.camera_frame_timer.stop()
        self.camera_coach_btn.setText("Start camera coach")
        self.camera_status.setText(
            "Video unavailable · voice remains active"
            if self.agent_mode_active
            else "Camera unavailable"
        )
        self.latest_camera_jpeg = None
        self.camera_preview.setPixmap(QPixmap())
        self.camera_preview.setText("Camera unavailable")
        if self.camera_worker is not None:
            self.camera_worker.stop()
        self.add_message("Astra", f"Camera preview failed: {error}")

    def camera_preview_finished(self, worker):
        if self.camera_worker is worker:
            self.camera_worker = None
        if self.camera_coach_active or self.agent_mode_active:
            if worker.error:
                if self.camera_preview.text() != "Camera unavailable":
                    self.camera_preview_failed(worker.error)
            else:
                self.start_camera_preview()
        else:
            self.webcam_btn.setEnabled(True)
        self.finish_close_if_idle()

    def run_camera_coach_cycle(self):
        if not self.camera_coach_active:
            return
        if self.busy or self.speech_worker is not None:
            self.camera_timer.start(1000)
            return
        if self.latest_camera_jpeg is None:
            self.camera_timer.start(250)
            return
        self.run_worker(self.camera_coach_observation, self.camera_coach_ready)

    def update_camera_frame_timer(self):
        self.camera_frame_timer.stop()
        if self.camera_coach_active and self.save_camera_frames:
            self.camera_frame_timer.start(self.camera_interval * 1000)

    def save_camera_frame(self):
        if not self.camera_coach_active or not self.save_camera_frames:
            return
        frame = self.latest_camera_jpeg
        if frame is None:
            return
        try:
            self.media_library.save_camera_frame(frame)
        except (OSError, ValueError) as error:
            self.camera_frame_timer.stop()
            self.add_message("Astra", f"Could not save camera frame: {error}")

    def camera_coach_observation(self):
        frame = self.latest_camera_jpeg
        if frame is None:
            raise RuntimeError("The camera preview has not produced a frame yet.")
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as image:
            image.write(frame)
            image_path = image.name
        coaching_prompt = (
            "You are JARVIS, a supportive visual companion and practical coach. "
            "Describe only visible, task-relevant details such as the user's "
            "workspace, visible posture in a non-medical way, or objects relevant "
            "to the activity. Offer brief, optional suggestions about what the "
            "user could do next. Do not identify the user, infer sensitive traits, "
            "guess emotions or private facts, make medical diagnoses, or give "
            "sexualized commentary about the camera image. If the goal is unclear, "
            "ask what kind of help they want. The user explicitly enabled the "
            "camera coach and can stop it at any time."
        )
        try:
            return self.agent.chat(
                coaching_prompt,
                self.build_system_prompt(),
                image_path,
                remember=False,
                allow_tools=False,
            )
        finally:
            Path(image_path).unlink(missing_ok=True)

    def camera_coach_ready(self, response):
        self.add_message("Astra", response)
        if self.camera_coach_active:
            if not self.voice_chat_active:
                self.start_speech(response)
            self.camera_timer.start(self.camera_interval * 1000)

    def media_prepared(self, result):
        analysis_path, description, is_video = result
        self.set_media_attachment(
            analysis_path,
            description,
            temporary=True,
            is_video=is_video
        )
        self.add_message(
            "Astra",
            "Media is attached. Ask what you would like me to inspect."
        )

    def set_media_attachment(self, path, description, temporary, is_video=False):
        self.clear_pending_attachment()
        self.last_image = str(path)
        self.last_image_is_temporary = temporary
        self.last_attachment_is_video = is_video
        self.attachment_label.setText(
            f"📎 {description} · attached for the next message"
        )

    def clear_pending_attachment(self):
        if self.last_image_is_temporary and self.last_image:
            Path(self.last_image).unlink(missing_ok=True)
        self.last_image = None
        self.last_image_is_temporary = False
        self.last_attachment_is_video = False

    def upload_media(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Upload image or video",
            "",
            "Media files (*.jpg *.jpeg *.png *.webp *.bmp *.mp4 *.mov *.avi *.mkv *.webm)"
        )
        if not path:
            return
        source = Path(path)
        self.run_worker(
            lambda: self.prepare_uploaded_media(source),
            self.media_prepared
        )

    def prepare_uploaded_media(self, source):
        source = Path(source)
        if source.suffix.lower() in IMAGE_EXTENSIONS:
            stored_path = self.media_library.import_image(source)
            analysis_path = self.media_library.create_image_analysis_copy(
                stored_path
            )
            description = f"Image saved to gallery: {stored_path.name}"
            is_video = False
        elif source.suffix.lower() in VIDEO_EXTENSIONS:
            stored_path = self.media_library.import_video(source)
            analysis_path = self.media_library.create_video_contact_sheet(
                stored_path
            )
            description = f"Video saved to gallery: {stored_path.name}"
            is_video = True
        else:
            raise ValueError(
                "Choose a JPG, PNG, WEBP, BMP, MP4, MOV, AVI, MKV, or WEBM file."
            )
        return str(analysis_path), description, is_video

    def open_gallery(self):
        GalleryDialog(self.media_library, self).exec()

    def open_memory(self):
        MemoryDialog(self.memory_store, self).exec()

    def update_browser_mode_status(self, checked):
        self.browser_mode_status.setText(
            "Web mode on · explicit searches only"
            if checked
            else "Web mode off"
        )

    def update_memory_status(self):
        labels = {
            "off": "Memory off",
            "ask": "Memory: ask before saving",
            "auto_non_sensitive": "Memory: save preferences"
        }
        if self.memory_mode == "off":
            self.memory_status.setText("Memory off")
        else:
            self.memory_status.setText("Memory local only; not sent to OpenRouter")

    def process_memory_candidates(self, user_text):
        if self.memory_mode == "off":
            return
        for candidate in extract_memory_candidates(user_text):
            if (
                self.memory_mode == "ask"
                or candidate["requires_confirmation"]
            ):
                answer = QMessageBox.question(
                    self,
                    "Save this memory?",
                    f"Save this fact in local memory?\n\n{candidate['fact']}\n\n"
                    "It stays in local memory and is not sent to OpenRouter.",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No
                )
                if answer != QMessageBox.StandardButton.Yes:
                    continue
            try:
                self.memory_store.add(
                    candidate["fact"],
                    candidate["category"]
                )
            except (ValueError, sqlite3.Error) as error:
                self.add_message("Astra", f"Memory was not saved: {error}")

    def listen(self):
        if self.voice_chat_active or self.busy:
            return
        self.run_worker(
            lambda: listen_until_silence(
                max_seconds=30,
                device=self.microphone_device,
                sensitivity=self.voice_sensitivity,
            ),
            self.voice_ready
        )
        if self.busy:
            self.status.setText("● Listening…")

    def voice_ready(self, text):
        if text:
            existing = self.prompt.text().rstrip()
            separator = " " if existing else ""
            updated = f"{existing}{separator}{text}"
            self.prompt.setText(updated)
            self.prompt.setFocus()
            self.prompt.setCursorPosition(len(updated))
        else:
            self.add_message(
                "Astra",
                "No speech was recognised. Check your microphone and try again."
            )

    def listen_voice_turn(self):
        if (
            not self.voice_chat_active
            or self.shutdown_requested
            or self.busy
            or self.speech_worker is not None
            or (
                self.voice_chat_worker is not None
                and self.voice_chat_worker.isRunning()
            )
        ):
            return
        worker = VoiceChatWorker(
            self.microphone_device,
            self.voice_sensitivity,
        )
        self.voice_chat_worker = worker
        worker.transcript_ready.connect(self.agent_voice_ready)
        worker.failed.connect(self.voice_chat_failed)
        worker.finished.connect(
            lambda worker=worker: self.voice_worker_finished(worker)
        )
        self.voice_status.setText("Listening · local speech recognition")
        self.status.setText("● Listening…")
        worker.start()

    def agent_voice_ready(self, text):
        if not self.voice_chat_active:
            return
        if not text:
            self.add_message(
                "JARVIS",
                "I didn’t catch that. I’ll keep listening; try speaking clearly."
            )
            return

        self.add_message("You", text)
        self.process_memory_candidates(text)
        image_path = None
        if self.agent_mode_active and self.latest_camera_jpeg:
            with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as image:
                image.write(self.latest_camera_jpeg)
                image_path = image.name

        def run_voice_request():
            try:
                return self.agent.chat(
                    text,
                    self.build_system_prompt(),
                    image_path=image_path,
                    remember=True,
                    allow_tools=True,
                )
            finally:
                if image_path:
                    Path(image_path).unlink(missing_ok=True)

        self.run_worker(run_voice_request, self.respond)

    def voice_worker_finished(self, worker):
        if self.voice_chat_worker is worker:
            self.voice_chat_worker = None
        if self.voice_chat_active and not self.busy and self.speech_worker is None:
            QTimer.singleShot(300, self.listen_voice_turn)
        self.finish_close_if_idle()

    def toggle_voice_chat(self):
        if self.voice_chat_active:
            self.stop_voice_chat()
            return

        self.voice_chat_active = True
        self.voice_chat_btn.setText("Stop agent mode")
        self.voice_status.setText("Starting local voice loop…")
        self.listen_btn.setEnabled(False)
        self.dictate_btn.setEnabled(False)
        self.prompt.setEnabled(False)
        self.send_btn.setEnabled(False)
        self.add_message(
            "JARVIS",
            "Voice is active. Speech is transcribed locally; your words and, "
            "in Agent Mode, a camera snapshot are sent to OpenRouter. "
            "Press Stop Agent Mode to end listening."
        )
        self.listen_voice_turn()

    def toggle_agent_mode(self):
        if self.agent_mode_active:
            self.agent_mode_active = False
            self.stop_voice_chat()
            if self.agent_mode_owns_camera:
                self.stop_camera_preview()
            self.agent_mode_owns_camera = False
            self.voice_chat_btn.setText("Start Agent Mode · voice + camera")
            self.camera_status.setText(
                "Camera coach off" if not self.camera_coach_active else
                f"Camera active · every {self.camera_interval}s"
            )
            self.add_message(
                "JARVIS",
                "Agent Mode stopped. Camera and microphone are off."
            )
            return

        self.agent_mode_active = True
        self.agent_mode_owns_camera = not self.camera_coach_active
        self.voice_chat_btn.setText("Stop agent mode")
        self.camera_status.setText("Camera on · frame sent with voice requests")
        self.add_message(
            "JARVIS",
            "Agent Mode is starting. Local speech recognition and camera context are active; "
            "desktop actions remain bounded and require approval when they open "
            "apps/sites or create files."
        )
        self.start_camera_preview()
        if self.camera_coach_active:
            self.latest_camera_jpeg = None
        self.toggle_voice_chat()
        self.voice_chat_btn.setText("Stop Agent Mode")

    def stop_voice_chat(self):
        self.voice_chat_active = False
        self.voice_chat_btn.setText(
            "Stop Agent Mode" if self.agent_mode_active
            else "Start Agent Mode · voice + camera"
        )
        self.voice_status.setText("Voice chat off")
        if self.voice_chat_worker is not None:
            self.voice_chat_worker.stop()
        self.speech_queue.clear()
        input_enabled = not self.busy
        self.listen_btn.setEnabled(input_enabled)
        self.dictate_btn.setEnabled(input_enabled)
        self.prompt.setEnabled(input_enabled)
        self.send_btn.setEnabled(input_enabled)

    def voice_chat_failed(self, error):
        self.add_message("JARVIS", f"Local voice issue: {error}")
        self.voice_status.setText("Voice chat unavailable")
        if self.agent_mode_active:
            self.agent_mode_active = False
            if self.agent_mode_owns_camera:
                self.stop_camera_preview()
            self.agent_mode_owns_camera = False
        self.stop_voice_chat()
        self.voice_chat_btn.setText("Start Agent Mode · voice + camera")

    def test_openrouter_api(self):
        self.run_worker(
            self.agent.test,
            lambda result: self.add_message("JARVIS", result),
        )

    def launch_app(self):
        name = self.app_name.text().strip()
        if not name:
            return
        if QMessageBox.question(self, "Confirm action", f"Open {name}?") == QMessageBox.StandardButton.Yes:
            try:
                self.add_message("Astra", open_app(name))
            except Exception as exc:
                self.add_message("Astra", str(exc))

    def launch_url(self):
        url = self.url.text().strip()
        if not url:
            return
        if QMessageBox.question(self, "Confirm action", f"Open this website?\n{url}") == QMessageBox.StandardButton.Yes:
            try:
                self.add_message("Astra", open_website(url))
            except Exception as exc:
                self.add_message("Astra", str(exc))

    def open_settings(self):
        dialog = SettingsDialog(
            self.system_prompt,
            self.speech_voice,
            self.voice_sensitivity,
            self.camera_interval,
            self.response_length,
            self.microphone_device,
            self.speaker_device,
            self.save_camera_frames,
            self.memory_mode,
            self
        )
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.system_prompt = dialog.prompt.toPlainText()
            self.speech_voice = dialog.voice.currentData()
            self.voice_sensitivity = dialog.voice_sensitivity.currentData()
            self.camera_interval = dialog.camera_interval.currentData()
            self.response_length = dialog.response_length.currentData()
            self.save_camera_frames = dialog.save_camera_frames.isChecked()
            self.memory_mode = dialog.memory_mode.currentData()
            microphone_index = dialog.microphone.currentData()
            self.microphone_device = (
                microphone_index if microphone_index is not None and microphone_index >= 0 else None
            )
            self.speaker_device = dialog.speaker.currentData() or ""
            self.settings_store.setValue("system_prompt", self.system_prompt)
            self.settings_store.setValue("speech_voice", self.speech_voice)
            self.settings_store.setValue(
                "voice_sensitivity",
                self.voice_sensitivity,
            )
            self.settings_store.setValue("camera_interval", self.camera_interval)
            self.settings_store.setValue(
                "save_camera_frames",
                self.save_camera_frames
            )
            self.settings_store.setValue("memory_mode", self.memory_mode)
            self.settings_store.setValue("response_length", self.response_length)
            self.settings_store.setValue(
                "microphone_device",
                self.microphone_device if self.microphone_device is not None else -1
            )
            self.settings_store.setValue("speaker_device", self.speaker_device)
            self.update_memory_status()
            if self.camera_coach_active:
                self.camera_timer.stop()
                self.camera_timer.start(self.camera_interval * 1000)
                self.update_camera_frame_timer()
                self.camera_status.setText(
                    f"Camera active · every {self.camera_interval}s"
                )
            self.add_message("Astra", "Assistant instructions and preferences saved.")

    def closeEvent(self, event):
        self.shutdown_requested = True
        self.camera_coach_active = False
        self.voice_chat_active = False
        if self.voice_chat_worker is not None:
            self.voice_chat_worker.stop()
        self.camera_timer.stop()
        self.camera_frame_timer.stop()
        self.speech_queue.clear()
        if self.camera_worker is not None:
            self.camera_worker.stop()
        if self.has_active_workers():
            self.status.setText("● Waiting for active tasks to finish…")
            event.ignore()
            return
        self.clear_pending_attachment()
        event.accept()

    def has_active_workers(self):
        workers = (
            self.worker,
            self.camera_worker,
            self.voice_chat_worker,
            self.speech_worker
        )
        return any(worker is not None and worker.isRunning() for worker in workers)

    def finish_close_if_idle(self):
        if self.shutdown_requested and not self.has_active_workers():
            self.close()

    def new_chat(self):
        self.agent.history.clear()
        self.clear_pending_attachment()
        while self.chat_layout.count() > 1:
            item = self.chat_layout.takeAt(0)
            widget = item.widget()
            if widget:
                widget.deleteLater()
        self.attachment_label.setText(
            "No media attached · camera and screen captures are on-demand"
        )
        self.add_welcome()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(STYLESHEET)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
