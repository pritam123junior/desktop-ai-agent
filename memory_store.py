import re
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path


APP_FOLDER = Path(__file__).resolve().parent
DATABASE_PATH = APP_FOLDER / "assistant_memory.sqlite3"
MAX_MEMORY_LENGTH = 500
SECRET_PATTERN = re.compile(
    r"\b(password|passcode|pin|one[- ]time code|verification code|"
    r"api key|access token|private key|credit card|cvv|"
    r"social security number|ssn|passport number|bank account number)\b",
    re.IGNORECASE
)
SENSITIVE_PATTERNS = (
    re.compile(
        r"\b(?:my\s+(?:home\s+)?address\s+is|I\s+live\s+(?:at|in))"
        r"\s+([^.!?\n]{2,200})",
        re.IGNORECASE
    ),
    re.compile(
        r"\bmy\s+(?:phone|mobile|email)\s+(?:number|address)?\s*is"
        r"\s+([^.!?\n]{2,160})",
        re.IGNORECASE
    ),
)
PREFERENCE_PATTERN = re.compile(
    r"\bI\s+(like|love|enjoy|prefer|am interested in|am a fan of|"
    r"work as|study|am learning|want to learn)\s+([^.!?\n]{2,180})",
    re.IGNORECASE
)
NAME_PATTERN = re.compile(
    r"\bmy name is\s+([A-Za-z][A-Za-z'-]*(?:\s+[A-Za-z][A-Za-z'-]*){0,2})"
    r"(?=\s*(?:[,!.?]|$))",
    re.IGNORECASE
)


def extract_memory_candidates(text):
    if not text or SECRET_PATTERN.search(text):
        return []

    candidates = []
    seen = set()

    for pattern in SENSITIVE_PATTERNS:
        for match in pattern.finditer(text):
            fact = match.group(0).strip()
            key = fact.casefold()
            if key not in seen:
                candidates.append({
                    "fact": fact[:MAX_MEMORY_LENGTH],
                    "category": "contact",
                    "requires_confirmation": True
                })
                seen.add(key)

    for match in PREFERENCE_PATTERN.finditer(text):
        fact = f"I {match.group(1).lower()} {match.group(2).strip()}".strip()
        key = fact.casefold()
        if key not in seen:
            candidates.append({
                "fact": fact[:MAX_MEMORY_LENGTH],
                "category": "preference",
                "requires_confirmation": False
            })
            seen.add(key)

    for match in NAME_PATTERN.finditer(text):
        fact = f"My name is {match.group(1).strip()}"
        key = fact.casefold()
        if key not in seen:
            candidates.append({
                "fact": fact[:MAX_MEMORY_LENGTH],
                "category": "profile",
                "requires_confirmation": False
            })
            seen.add(key)

    return candidates


class MemoryStore:
    def __init__(self, path=None):
        self.path = Path(path) if path else DATABASE_PATH
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    fact TEXT NOT NULL UNIQUE COLLATE NOCASE,
                    category TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )

    @contextmanager
    def _connect(self):
        connection = sqlite3.connect(self.path, timeout=5)
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    @staticmethod
    def _validate(fact, category):
        fact = fact.strip()
        category = category.strip().lower()
        if not fact:
            raise ValueError("Memory cannot be empty.")
        if len(fact) > MAX_MEMORY_LENGTH:
            raise ValueError(
                f"Memory must be {MAX_MEMORY_LENGTH} characters or fewer."
            )
        if not re.fullmatch(r"[a-z_-]{1,24}", category):
            raise ValueError("Memory category contains unsupported characters.")
        if SECRET_PATTERN.search(fact):
            raise ValueError(
                "Passwords, authentication tokens, and payment credentials "
                "must not be saved."
            )
        return fact, category

    def add(self, fact, category="note"):
        fact, category = self._validate(fact, category)
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._connect() as connection:
            cursor = connection.execute(
                """
                INSERT OR IGNORE INTO memories
                    (fact, category, created_at, updated_at)
                VALUES (?, ?, ?, ?)
                """,
                (fact, category, now, now)
            )
            return cursor.rowcount == 1

    def update(self, memory_id, fact, category):
        fact, category = self._validate(fact, category)
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._connect() as connection:
            try:
                cursor = connection.execute(
                    """
                    UPDATE memories
                    SET fact = ?, category = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (fact, category, now, memory_id)
                )
            except sqlite3.IntegrityError as error:
                raise ValueError("That memory already exists.") from error
            return cursor.rowcount == 1

    def delete(self, memory_id):
        with self._connect() as connection:
            cursor = connection.execute(
                "DELETE FROM memories WHERE id = ?",
                (memory_id,)
            )
            return cursor.rowcount == 1

    def list_memories(self):
        with self._connect() as connection:
            connection.row_factory = sqlite3.Row
            rows = connection.execute(
                """
                SELECT id, fact, category, created_at, updated_at
                FROM memories
                ORDER BY updated_at DESC, id DESC
                """
            ).fetchall()
            return [dict(row) for row in rows]

    def context(self, max_characters=1200):
        memories = self.list_memories()
        lines = []
        used = 0
        for memory in memories:
            line = f"- [{memory['category']}] {memory['fact']}"
            remaining = max_characters - used
            if remaining <= 0:
                break
            if len(line) > remaining:
                line = line[:remaining]
            lines.append(line)
            used += len(line) + 1
        return "\n".join(lines)
