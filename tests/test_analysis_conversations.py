"""The original analysis worker hands its actual ingested sources to the new harness."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import PropertyMock, patch
from uuid import uuid4

import numpy as np

from configs.settings import get_settings
from retrieval.embedder import EmbedderCache
from services.conversations import ConversationStore, analysis_job_snapshot
from services.jobs import read_job_record, run_analyze_job_body


class FixtureEncoder:
    def encode(self, texts, **kwargs):
        # Keep the FAISS and job path real while avoiding a model download in CI.
        return np.asarray([[1.0, 0.0]] * len(texts), dtype=np.float32)


class AnalysisConversationTest(unittest.TestCase):
    def test_completed_job_feeds_the_same_versioned_code_to_a_conversation(self):
        repo = Path(__file__).resolve().parents[1] / "evaluation/fixtures/golden_repo"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.dict(os.environ, {
                "CODE_INTEL_OUTPUTS_DIR": str(root), "CODE_INTEL_CACHE_DIR": str(root / "cache"),
                "CODE_INTEL_GENERATOR_MODEL": "",
            }), patch.object(EmbedderCache, "model", new_callable=PropertyMock, return_value=FixtureEncoder()):
                get_settings.cache_clear()
                self.addCleanup(get_settings.cache_clear)
                job_id = str(uuid4())
                run_analyze_job_body(job_id, "local", str(repo), None, None, 1)
                job = read_job_record(job_id)
                self.assertEqual(job["status"], "completed", job.get("error"))
                self.assertEqual(job["result"]["files_analyzed"], 1)
                snapshot = analysis_job_snapshot(job_id, root)
                store = ConversationStore(root / "conversations.sqlite")
                session = store.create("saved-analysis", snapshot)
                self.assertEqual(session["job_id"], job_id)
                view = store.submit("saved-analysis", "document-checksum", "How does compute_checksum work?")
                turn_id = view["turns"][0]["turn_id"]
                for checkpoint in range(3):
                    view = store.step("saved-analysis", turn_id, checkpoint)
                draft = view["turns"][0]["draft"]
                self.assertIn("sum(data) % 256", draft["text"])
                self.assertTrue(all(c["revision"] == session["revision"] for c in draft["citations"]))
                self.assertIn("module_a.py", [c["relpath"] for c in draft["citations"]])
