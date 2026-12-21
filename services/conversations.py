"""Transactional conversation checkpoints shared by the HTTP API and replacement workers."""

from __future__ import annotations

import json
import re
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

from services.conversation_sources import Citation, Snapshot, analysis_job_snapshot, cited_source, fixture_snapshot
from services.conversation_tools import assemble_draft, read_passages, search_chunks

__all__ = ["ConversationStore", "ConflictError", "CapacityError", "analysis_job_snapshot", "fixture_snapshot"]
STEPS = 3
MAX_TURNS = 12
PUBLIC_CLIENT_LIMIT = 8
RESERVATION_SECONDS = 10 * 60
MAX_AGE_SECONDS = 7 * 24 * 60 * 60


class ConflictError(ValueError):
    """The requested state transition conflicts with the saved conversation."""


class CapacityError(ValueError):
    """The bounded conversation store or a conversation has reached capacity."""


def _identifier(key: str) -> None:
    if not isinstance(key, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", key):
        raise ValueError("Use 1 to 128 letters, digits, underscores or hyphens for the ID.")


class ConversationStore:
    """Each transition locks one row and commits the result and checkpoint together."""

    def __init__(self, database: str | Path, *, max_sessions: int = 256):
        self.database = str(database)
        self.postgres = self.database.startswith(("postgres://", "postgresql://"))
        self.max_sessions = max_sessions
        if not self.postgres:
            Path(self.database).parent.mkdir(parents=True, exist_ok=True)
        with self._transaction(write=True) as conn:
            self._creation_lock(conn)
            conn.execute("""CREATE TABLE IF NOT EXISTS bigdoc_conversations (
                session_id TEXT PRIMARY KEY, expires_at BIGINT NOT NULL,
                snapshot TEXT NOT NULL, turns TEXT NOT NULL)""")
            conn.execute("""CREATE TABLE IF NOT EXISTS bigdoc_public_slots (
                session_id TEXT PRIMARY KEY, client TEXT NOT NULL)""")

    @contextmanager
    def _transaction(self, *, write=False):
        if self.postgres:
            import psycopg

            conn = psycopg.connect(self.database, connect_timeout=8)
        else:
            conn = sqlite3.connect(self.database, timeout=12)
        try:
            if write and not self.postgres:
                conn.execute("BEGIN IMMEDIATE")
            yield conn
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _creation_lock(self, conn):
        if self.postgres:
            # Serialize table initialization and the global live-session limit across instances.
            conn.execute("SELECT pg_advisory_xact_lock(641938246991)")

    def _execute(self, conn, sql, params):
        return conn.execute(sql.replace("?", "%s") if self.postgres else sql, params)

    def _load(self, conn, session_id, *, lock=False):
        _identifier(session_id)
        sql = "SELECT snapshot, turns FROM bigdoc_conversations WHERE session_id=? AND expires_at>?"
        if lock and self.postgres:
            sql += " FOR UPDATE"
        row = self._execute(conn, sql, (session_id, int(time.time()))).fetchone()
        if row is None:
            raise KeyError("Unknown or expired conversation.")
        return json.loads(row[0]), json.loads(row[1])

    @staticmethod
    def _view(session_id, snapshot, turns):
        return {"session_id": session_id, "revision": snapshot["revision"],
                "repository": snapshot["repository"], "path_prefix": snapshot["path_prefix"],
                "job_id": snapshot["job_id"], "turns": turns}

    def _save(self, conn, session_id, turns):
        self._execute(conn, "UPDATE bigdoc_conversations SET turns=?,expires_at=? WHERE session_id=?",
                      (json.dumps(turns, ensure_ascii=False), int(time.time()) + MAX_AGE_SECONDS, session_id))

    def create(self, session_id: str, snapshot: Snapshot, *, public_client: str | None = None) -> dict:
        _identifier(session_id)
        with self._transaction(write=True) as conn:
            self._creation_lock(conn)
            now = int(time.time())
            self._execute(conn, "DELETE FROM bigdoc_conversations WHERE expires_at<=?", (now,))
            conn.execute("""DELETE FROM bigdoc_public_slots
                            WHERE session_id NOT IN (SELECT session_id FROM bigdoc_conversations)""")
            try:
                existing, turns = self._load(conn, session_id)
            except KeyError:
                count = conn.execute("SELECT count(*) FROM bigdoc_conversations").fetchone()[0]
                if count >= self.max_sessions:
                    raise CapacityError("Conversation capacity reached. Retry after an inactive session expires.")
                ttl = MAX_AGE_SECONDS
                if public_client is not None:
                    # Keep one eighth of the store available for operator analyses.
                    public_count = conn.execute("SELECT count(*) FROM bigdoc_public_slots").fetchone()[0]
                    client_count = self._execute(
                        conn, "SELECT count(*) FROM bigdoc_public_slots WHERE client=?", (public_client,)
                    ).fetchone()[0]
                    if public_count >= self.max_sessions - self.max_sessions // 8 or client_count >= PUBLIC_CLIENT_LIMIT:
                        raise CapacityError("Public conversation limit reached. Reopen a saved conversation or retry later.")
                    ttl = RESERVATION_SECONDS
                    self._execute(conn, "INSERT INTO bigdoc_public_slots VALUES (?,?)", (session_id, public_client))
                self._execute(conn, "INSERT INTO bigdoc_conversations VALUES (?,?,?,?)",
                              (session_id, now + ttl, json.dumps(snapshot, ensure_ascii=False), "[]"))
                return self._view(session_id, snapshot, [])
            if any(snapshot[key] != existing[key] for key in ("fingerprint", "revision", "repository", "path_prefix", "job_id")):
                raise ConflictError("This conversation already belongs to another source snapshot.")
            return self._view(session_id, existing, turns)

    def get(self, session_id: str) -> dict:
        with self._transaction() as conn:
            snapshot, turns = self._load(conn, session_id)
        return self._view(session_id, snapshot, turns)

    def source(self, session_id: str, chunk_id: str) -> Citation:
        with self._transaction() as conn:
            snapshot, _ = self._load(conn, session_id)
        return cited_source(snapshot, chunk_id)

    def submit(self, session_id: str, request_key: str, question: str) -> dict:
        _identifier(request_key)
        question = question.strip()
        if not 1 <= len(question) <= 800:
            raise ValueError("Use a question between 1 and 800 characters.")
        with self._transaction(write=True) as conn:
            snapshot, turns = self._load(conn, session_id, lock=True)
            for turn in turns:
                if turn["request_key"] == request_key:
                    if turn["question"] != question:
                        raise ConflictError("This request key already belongs to a different question.")
                    return self._view(session_id, snapshot, turns)
            if turns and turns[-1]["status"] != "completed":
                raise ConflictError("Finish the pending question before submitting a follow-up.")
            if len(turns) >= MAX_TURNS:
                raise CapacityError("This conversation has reached its 12-turn limit.")
            turns.append({"turn_id": str(uuid.uuid4()), "request_key": request_key, "question": question,
                          "status": "pending", "checkpoint": 0, "remaining_steps": STEPS,
                          "tool_results": [], "draft": None})
            self._save(conn, session_id, turns)
            return self._view(session_id, snapshot, turns)

    def step(self, session_id: str, turn_id: str, expected_checkpoint: int) -> dict:
        if type(expected_checkpoint) is not int or not 0 <= expected_checkpoint <= STEPS:
            raise ValueError("Invalid expected checkpoint.")
        with self._transaction(write=True) as conn:
            snapshot, turns = self._load(conn, session_id, lock=True)
            for position, turn in enumerate(turns):
                if turn["turn_id"] == turn_id:
                    break
            else:
                raise KeyError("Unknown turn in this conversation.")
            checkpoint = turn["checkpoint"]
            if expected_checkpoint > checkpoint:
                raise ConflictError("A prerequisite checkpoint has not been committed.")
            if expected_checkpoint < checkpoint or checkpoint == STEPS:
                return self._view(session_id, snapshot, turns)
            results = turn["tool_results"]
            if checkpoint == 0:
                previous = turns[position - 1] if position > 0 else None
                results.append(search_chunks(snapshot, turn["question"], previous))
            elif checkpoint == 1:
                results.append(read_passages(snapshot, results[0]))
            else:
                turn["draft"] = assemble_draft(turn["question"], results[1], results[0]["based_on_turn_id"])
                results.append({"tool": "assemble_draft", "citation_count": len(turn["draft"]["citations"])})
            turn["checkpoint"] += 1
            turn["remaining_steps"] -= 1
            turn["status"] = "completed" if turn["checkpoint"] == STEPS else "running"
            self._save(conn, session_id, turns)
            return self._view(session_id, snapshot, turns)
