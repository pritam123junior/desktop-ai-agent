import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

from media_library import MediaLibrary
from memory_store import MemoryStore, extract_memory_candidates


class FakeVideoCapture:
    def __init__(self, path):
        self.read_count = 0

    def isOpened(self):
        return True

    def get(self, property_id):
        if property_id == cv2.CAP_PROP_FRAME_COUNT:
            return 900
        if property_id == cv2.CAP_PROP_FPS:
            return 30
        return 0

    def set(self, property_id, value):
        return True

    def read(self):
        self.read_count += 1
        return True, np.full((120, 200, 3), 40 * self.read_count, dtype=np.uint8)

    def release(self):
        return None


class MediaLibraryTests(unittest.TestCase):
    def test_import_image_create_preview_and_delete(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.png"
            Image.new("RGB", (1800, 900), "blue").save(source)
            library = MediaLibrary(root / "media")

            stored = library.import_image(source)
            preview = library.create_image_analysis_copy(stored)
            try:
                self.assertTrue(stored.is_file())
                with Image.open(preview) as image:
                    self.assertLessEqual(max(image.size), 1280)
                self.assertIn(stored, library.list_media())
            finally:
                preview.unlink(missing_ok=True)

            library.delete_media(stored)
            self.assertNotIn(stored, library.list_media())
            with self.assertRaises(ValueError):
                library.delete_media(source)

    def test_sample_video_into_bounded_contact_sheet(self):
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "sample.mp4"
            video.write_bytes(b"synthetic video")
            with patch(
                "media_library.cv2.VideoCapture",
                FakeVideoCapture
            ):
                sheet = MediaLibrary.create_video_contact_sheet(video)
            try:
                self.assertTrue(sheet.is_file())
                with Image.open(sheet) as image:
                    self.assertGreater(image.width, 320)
                    self.assertGreater(image.height, 180)
            finally:
                sheet.unlink(missing_ok=True)

    def test_camera_frames_are_listed_and_deletable(self):
        with tempfile.TemporaryDirectory() as directory:
            library = MediaLibrary(Path(directory) / "media")
            frame = library.save_camera_frame(b"jpeg-frame")
            self.assertIn(frame, library.list_media())
            library.delete_media(frame)
            self.assertNotIn(frame, library.list_media())


class MemoryStoreTests(unittest.TestCase):
    def test_extract_preferences_and_review_required_location(self):
        candidates = extract_memory_candidates(
            "My name is Alex. I like hiking and cooking. I live in Riverton."
        )
        self.assertEqual(
            [(item["category"], item["requires_confirmation"]) for item in candidates],
            [
                ("contact", True),
                ("preference", False),
                ("profile", False)
            ]
        )
        self.assertEqual(
            extract_memory_candidates("I like hiking; my password is secret"),
            []
        )

    def test_memory_crud_and_credential_rejection(self):
        with tempfile.TemporaryDirectory() as directory:
            store = MemoryStore(Path(directory) / "memory.sqlite3")
            self.assertTrue(store.add("I enjoy hiking", "preference"))
            self.assertFalse(store.add("I enjoy hiking", "preference"))
            self.assertIn("I enjoy hiking", store.context())
            entry = store.list_memories()[0]
            self.assertTrue(
                store.update(entry["id"], "I enjoy cycling", "preference")
            )
            self.assertIn("I enjoy cycling", store.context())
            with self.assertRaises(ValueError):
                store.add("My password is secret", "note")
            self.assertTrue(store.delete(entry["id"]))
            self.assertEqual(store.list_memories(), [])


if __name__ == "__main__":
    unittest.main()
