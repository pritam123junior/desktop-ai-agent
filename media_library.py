import re
import shutil
import tempfile
import uuid
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps


APP_FOLDER = Path(__file__).resolve().parent
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
MAX_IMAGE_BYTES = 50 * 1024 * 1024
MAX_VIDEO_BYTES = 500 * 1024 * 1024
MAX_VIDEO_SECONDS = 600
MAX_VIDEO_FRAMES = 12


class MediaLibrary:
    def __init__(self, root=None):
        self.root = Path(root) if root else APP_FOLDER / "media_library"
        self.images_dir = self.root / "images"
        self.videos_dir = self.root / "videos"
        self.camera_dir = self.root / "camera"
        for directory in (self.images_dir, self.videos_dir, self.camera_dir):
            directory.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _safe_stem(path):
        stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(path).stem).strip("._")
        return (stem or "media")[:80]

    def _destination(self, source, directory):
        source = Path(source)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        unique = uuid.uuid4().hex[:8]
        return directory / (
            f"{stamp}_{self._safe_stem(source)}_{unique}{source.suffix.lower()}"
        )

    def import_image(self, source):
        source = Path(source)
        if source.suffix.lower() not in IMAGE_EXTENSIONS:
            raise ValueError("Supported images: JPG, PNG, WEBP, and BMP.")
        if not source.is_file():
            raise FileNotFoundError(f"Image does not exist: {source}")
        if source.stat().st_size > MAX_IMAGE_BYTES:
            raise ValueError("Images must be 50 MB or smaller.")
        destination = self._destination(source, self.images_dir)
        shutil.copy2(source, destination)
        return destination

    def import_video(self, source):
        source = Path(source)
        if source.suffix.lower() not in VIDEO_EXTENSIONS:
            raise ValueError("Supported videos: MP4, MOV, AVI, MKV, and WEBM.")
        if not source.is_file():
            raise FileNotFoundError(f"Video does not exist: {source}")
        if source.stat().st_size > MAX_VIDEO_BYTES:
            raise ValueError("Videos must be 500 MB or smaller.")
        destination = self._destination(source, self.videos_dir)
        shutil.copy2(source, destination)
        return destination

    def save_camera_frame(self, frame_bytes):
        if not frame_bytes:
            raise ValueError("Cannot save an empty camera frame.")
        filename = datetime.now().strftime("camera_%Y%m%d_%H%M%S_%f.jpg")
        destination = self.camera_dir / filename
        destination.write_bytes(frame_bytes)
        return destination

    @staticmethod
    def create_image_analysis_copy(source):
        source = Path(source)
        with Image.open(source) as image:
            if image.width * image.height > 40_000_000:
                raise ValueError("Images larger than 40 megapixels are not supported.")
            image = ImageOps.exif_transpose(image)
            image.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
            image = image.convert("RGB")
            with tempfile.NamedTemporaryFile(
                suffix=".jpg",
                prefix="astra_image_",
                delete=False
            ) as output:
                output_path = Path(output.name)
            succeeded = False
            try:
                image.save(output_path, format="JPEG", quality=85, optimize=True)
                succeeded = True
            finally:
                if not succeeded:
                    output_path.unlink(missing_ok=True)
        return output_path

    @staticmethod
    def create_video_contact_sheet(video_path):
        capture = cv2.VideoCapture(str(video_path))
        try:
            if not capture.isOpened():
                raise RuntimeError(
                    "Could not read this video. Check that it uses a supported codec."
                )
            frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = capture.get(cv2.CAP_PROP_FPS)
            if frame_count <= 0 or not np.isfinite(fps) or fps <= 0:
                raise RuntimeError("The video duration could not be determined.")
            duration = frame_count / fps
            if duration > MAX_VIDEO_SECONDS:
                raise ValueError("Video analysis is limited to 10 minutes.")

            sample_count = min(MAX_VIDEO_FRAMES, max(1, int(np.ceil(duration / 15))))
            if sample_count == 1:
                timestamps = [duration / 2]
            else:
                timestamps = np.linspace(0, max(0, duration - 0.1), sample_count)

            cell_width = 320
            image_height = 180
            label_height = 30
            columns = 3
            rows = int(np.ceil(len(timestamps) / columns))
            sheet = np.full(
                (rows * (image_height + label_height), columns * cell_width, 3),
                24,
                dtype=np.uint8
            )
            frame_index = 0
            for timestamp in timestamps:
                capture.set(cv2.CAP_PROP_POS_MSEC, float(timestamp) * 1000)
                ok, frame = capture.read()
                if not ok:
                    continue
                height, width = frame.shape[:2]
                scale = min(cell_width / width, image_height / height)
                resized = cv2.resize(
                    frame,
                    (max(1, round(width * scale)), max(1, round(height * scale)))
                )
                row, column = divmod(frame_index, columns)
                x = column * cell_width
                y = row * (image_height + label_height)
                offset_x = (cell_width - resized.shape[1]) // 2
                offset_y = (image_height - resized.shape[0]) // 2
                sheet[
                    y + offset_y:y + offset_y + resized.shape[0],
                    x + offset_x:x + offset_x + resized.shape[1]
                ] = resized
                minutes, seconds = divmod(int(timestamp), 60)
                cv2.putText(
                    sheet,
                    f"Frame {frame_index + 1} - {minutes:02d}:{seconds:02d}",
                    (x + 8, y + image_height + 21),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (235, 235, 235),
                    1,
                    cv2.LINE_AA
                )
                frame_index += 1
            if frame_index == 0:
                raise RuntimeError("No readable frames were found in this video.")

            if frame_index < len(timestamps):
                sheet = sheet[:int(np.ceil(frame_index / columns)) * (image_height + label_height)]
            encoded, data = cv2.imencode(
                ".jpg",
                sheet,
                [cv2.IMWRITE_JPEG_QUALITY, 82]
            )
            if not encoded:
                raise RuntimeError("Could not prepare sampled video frames.")
            with tempfile.NamedTemporaryFile(
                suffix=".jpg",
                prefix="astra_video_",
                delete=False
            ) as output:
                output.write(data.tobytes())
                return Path(output.name)
        finally:
            capture.release()

    def list_media(self):
        media = [
            path
            for directory in (self.images_dir, self.videos_dir, self.camera_dir)
            for path in directory.iterdir()
            if path.is_file()
            and path.suffix.lower() in IMAGE_EXTENSIONS | VIDEO_EXTENSIONS
        ]
        return sorted(media, key=lambda path: path.stat().st_mtime, reverse=True)

    def delete_media(self, path):
        path = Path(path).resolve()
        try:
            path.relative_to(self.root.resolve())
        except ValueError as error:
            raise ValueError("The selected file is outside the media library.") from error
        if not path.is_file():
            raise FileNotFoundError(f"Media file does not exist: {path}")
        if path.suffix.lower() not in IMAGE_EXTENSIONS | VIDEO_EXTENSIONS:
            raise ValueError("This file type is not managed by the media library.")
        path.unlink()
