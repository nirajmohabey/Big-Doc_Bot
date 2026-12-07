"""Exercise the same transactional store used by the HTTP service and worker."""

import json
import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from ingestion.scanner import ingest_local_path
from services.conversation_sources import save_analysis_snapshot, snapshot_from_ingestion
from services.conversation_tools import search_chunks
from services.conversations import (
    CapacityError, ConflictError, ConversationStore, analysis_job_snapshot, fixture_snapshot,
)


class ConversationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.store = ConversationStore(self.directory / "checkpoints.sqlite")
        self.snapshot = fixture_snapshot()
        self.store.create("test-session", self.snapshot)

    def turn(self, key, question):
        view = self.store.submit("test-session", key, question)
        turn_id = view["turns"][-1]["turn_id"]
        for checkpoint in range(3):
            view = self.store.step("test-session", turn_id, checkpoint)
        return view["turns"][-1]

    def test_concurrent_retries_commit_one_tool_and_one_final_draft(self):
        def submit(_):
            return self.store.submit("test-session", "same-request", "Document process_payload.")
        with ThreadPoolExecutor(4) as workers:
            submitted = list(workers.map(submit, range(8)))
            turn_ids = {view["turns"][0]["turn_id"] for view in submitted}
            self.assertEqual(len(turn_ids), 1)
            turn_id = turn_ids.pop()
            with self.assertRaises(ConflictError):
                self.store.step("test-session", turn_id, 1)
            with self.assertRaises(ConflictError):
                self.store.submit("test-session", "another", "Follow up before completion")
            for checkpoint in range(3):
                list(workers.map(lambda _: self.store.step("test-session", turn_id, checkpoint), range(6)))
        latest = self.store.get("test-session")
        self.assertEqual(len(latest["turns"]), 1)
        turn = latest["turns"][0]
        self.assertEqual([r["tool"] for r in turn["tool_results"]],
                         ["search_chunks", "read_passages", "assemble_draft"])
        self.assertEqual((turn["checkpoint"], turn["remaining_steps"], turn["status"]), (3, 0, "completed"))
        self.assertEqual(self.store.step("test-session", turn_id, 0), latest)
        self.assertIn("compute_checksum(raw) + 1", turn["draft"]["text"])
        with self.assertRaises(ConflictError):
            self.store.submit("test-session", "same-request", "Changed question")

    def test_restart_reopens_the_original_turn_and_followup_sources(self):
        first = self.turn("question-1", "How does process_payload work?")
        self.store = ConversationStore(self.directory / "checkpoints.sqlite")
        question = "Show me the sources for the previous answer."
        self.assertEqual(search_chunks(self.snapshot, question, None)["chunk_ids"], [])
        second = self.turn("question-2", question)
        self.assertEqual(second["draft"]["based_on_turn_id"], first["turn_id"])
        self.assertEqual(second["draft"]["citations"], first["draft"]["citations"])
        citation = second["draft"]["citations"][0]
        self.assertEqual(citation, self.store.source("test-session", citation["chunk_id"]))
        self.assertIn(self.snapshot["revision"], citation["source_url"])
        self.assertIn("evaluation/fixtures/golden_repo/module_b.py#L1-L7", citation["source_url"])
        self.assertIn(citation["excerpt"], second["draft"]["text"])
        with self.assertRaises(KeyError):
            self.store.source("another-session", citation["chunk_id"])
        unsupported = self.turn("question-3", "Does it integrate Kubernetes?")
        self.assertEqual(unsupported["draft"]["citations"], [])
        no_sources = self.turn("question-4", "Sources?")
        self.assertEqual(no_sources["draft"]["based_on_turn_id"], unsupported["turn_id"])
        self.assertEqual(no_sources["draft"]["citations"], [])

    def test_source_request_wordings_and_named_new_subject(self):
        previous = self.turn("first", "How does process_payload work?")
        citation_ids = [c["chunk_id"] for c in previous["draft"]["citations"]]
        for wording in ("Show the source for that answer.", "List the references.", "Reference?",
                        "Open the passage.", "Show those passages.", "Give me a quote.", "Quotes?"):
            with self.subTest(wording=wording):
                result = search_chunks(self.snapshot, wording, previous)
                self.assertEqual(result["based_on_turn_id"], previous["turn_id"])
                self.assertEqual(result["chunk_ids"], citation_ids)
        new_subject = search_chunks(self.snapshot, "Show sources for compute_checksum.", previous)
        self.assertIsNone(new_subject["based_on_turn_id"])

    def test_atomic_failure_rolls_back_step_and_draft(self):
        turn_id = self.store.submit("test-session", "id", "checksum")["turns"][0]["turn_id"]
        self.store.step("test-session", turn_id, 0)
        self.store.step("test-session", turn_id, 1)
        with patch("services.conversations.assemble_draft", side_effect=ValueError("interrupted")):
            with self.assertRaises(ValueError):
                self.store.step("test-session", turn_id, 2)
        pending = self.store.get("test-session")["turns"][0]
        self.assertEqual(pending["checkpoint"], 2)
        self.assertIsNone(pending["draft"])
        self.assertEqual(self.store.step("test-session", turn_id, 2)["turns"][0]["status"], "completed")

    def test_job_snapshot_remains_pinned_after_same_length_edit_and_reanalysis(self):
        repo = self.directory / "repo"
        repo.mkdir()
        path = repo / "price.py"
        path.write_text("def price():\n    return 17\n")
        job = str(uuid4())
        artifacts = self.directory / "jobs" / job
        artifacts.mkdir(parents=True)
        analysis = ingest_local_path(repo)
        save_analysis_snapshot(analysis, url=None, artifact_dir=artifacts)
        (artifacts / "status.json").write_text(json.dumps({"status": "running"}))
        with self.assertRaises(ValueError):
            analysis_job_snapshot(job, self.directory)
        (artifacts / "status.json").write_text(json.dumps({"status": "completed"}))
        frozen = analysis_job_snapshot(job, self.directory)
        self.store.create("first", frozen)
        path.write_text("def price():\n    return 18\n")
        changed = ingest_local_path(repo)
        save_analysis_snapshot(changed, url=None, artifact_dir=artifacts)
        self.assertEqual(analysis_job_snapshot(job, self.directory), frozen)
        fresh = snapshot_from_ingestion(changed)
        self.assertNotEqual(frozen["revision"], fresh["revision"])
        with self.assertRaises(ConflictError):
            self.store.create("first", fresh)
        self.store.create("second", fresh)
        original_key = next(iter(frozen["passages"]))
        self.assertIn("17", self.store.source("first", original_key)["excerpt"])
        with self.assertRaises(KeyError):
            self.store.source("second", original_key)

    def test_bounds_expiry_and_capacity(self):
        db = ConversationStore(self.directory / "bounded.sqlite", max_sessions=1)
        with patch("services.conversations.time.time", return_value=100):
            db.create("first", self.snapshot)
            self.assertEqual(db.create("first", self.snapshot)["session_id"], "first")
            with self.assertRaises(CapacityError):
                db.create("second", self.snapshot)
            with self.assertRaises(ValueError):
                db.submit("first", "key", "x" * 801)
            with self.assertRaises(ValueError):
                db.submit("first", "bad/key", "hello")
        with self.assertRaises(KeyError):
            db.get("first")
        self.assertEqual(db.create("second", self.snapshot)["session_id"], "second")


@unittest.skipUnless(os.environ.get("BIGDOC_TEST_DATABASE_URL"), "dedicated PostgreSQL test database required")
class PostgresConcurrencyTest(unittest.TestCase):
    def test_independent_workers_share_one_checkpoint_and_artifact(self):
        database = os.environ["BIGDOC_TEST_DATABASE_URL"]
        store = ConversationStore(database)
        session = uuid4().hex
        store.create(session, fixture_snapshot())
        def deliver(_):
            worker = ConversationStore(database)
            view = worker.submit(session, "one", "Document the checksum")
            turn_id = view["turns"][0]["turn_id"]
            for checkpoint in range(3):
                worker.step(session, turn_id, checkpoint)
            return worker.get(session)
        with ThreadPoolExecutor(4) as pool:
            results = list(pool.map(deliver, range(4)))
        self.assertTrue(all(view == results[0] for view in results))
        self.assertEqual(len(results[0]["turns"]), 1)
        self.assertEqual(len(results[0]["turns"][0]["tool_results"]), 3)
