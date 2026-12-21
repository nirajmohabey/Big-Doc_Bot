"""The original analysis worker hands its actual ingested sources to the new harness."""

import asyncio
import json
import os
import secrets
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import PropertyMock, patch
from uuid import uuid4

import numpy as np
import httpx

from api.conversation_app import app as public_app, store as http_store
from api.main import app as full_app
from api.operators import operator, operator_settings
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
        fixture = Path(__file__).resolve().parents[1] / "evaluation/fixtures/golden_repo"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            repo = shutil.copytree(fixture, root / "golden_repo")
            with patch.dict(os.environ, {
                "CODE_INTEL_OUTPUTS_DIR": str(root), "CODE_INTEL_CACHE_DIR": str(root / "cache"),
                "CODE_INTEL_GENERATOR_MODEL": "",
                "CODE_INTEL_ANALYSIS_KEYS": json.dumps({"one": "a" * 32, "two": "b" * 32}),
                "BIGDOC_DATABASE_URL": str(root / "http-checkpoints.sqlite"),
            }), patch.object(EmbedderCache, "model", new_callable=PropertyMock, return_value=FixtureEncoder()):
                get_settings.cache_clear()
                http_store.cache_clear()
                self.addCleanup(get_settings.cache_clear)
                self.addCleanup(http_store.cache_clear)
                job_id = str(uuid4())
                owner = operator("a" * 32)
                run_analyze_job_body(job_id, "local", str(repo), None, None, 1, owner)
                job = read_job_record(job_id, operator_settings(owner))
                self.assertEqual(job["status"], "completed", job.get("error"))
                self.assertEqual(job["result"]["files_analyzed"], 1)
                snapshot = analysis_job_snapshot(job_id, operator_settings(owner).outputs_dir)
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
                asyncio.run(self.check_http_import(job_id, repo, session["revision"]))

    async def check_http_import(self, job_id, repo, revision):
        body = {"session_id": str(uuid4()), "token": secrets.token_urlsafe(32)}
        auth = {"Authorization": "Bearer " + body["token"]}
        session_path = "/v1/conversations/" + body["session_id"]
        import_path = f"/v1/jobs/{job_id}/conversation"
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=public_app), base_url="http://public") as public:
            self.assertEqual((await public.post(import_path, json=body)).status_code, 404)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=full_app), base_url="http://full") as client:
            self.assertEqual((await client.post(import_path, json=body)).status_code, 401)
            client.headers["X-Analysis-Key"] = "b" * 32
            self.assertEqual((await client.post(import_path, json=body)).status_code, 404)
            self.assertEqual((await client.get(f"/v1/jobs/{job_id}")).status_code, 404)
            client.headers["X-Analysis-Key"] = "a" * 32
            job = await client.get(f"/v1/jobs/{job_id}")
            self.assertEqual(job.status_code, 200)
            fp = job.json()["result"]["repo_fingerprint"]
            query = {"content": "checksum", "use_repository_index": True, "repo_fingerprint": fp}
            other = await client.post("/v1/summarize", headers={"X-Analysis-Key": "b" * 32}, json=query)
            self.assertEqual(other.status_code, 400)
            result = await client.post("/v1/summarize", json=query)
            self.assertTrue(result.json()["retrieval_used"], result.text)
            created = await client.post(import_path, json=body)
            self.assertEqual(created.status_code, 200, created.text)
            self.assertEqual((created.json()["job_id"], created.json()["revision"]), (job_id, revision))
            asked = await client.post(session_path + "/turns", headers=auth, json={
                "request_key": "http-checksum", "question": "What does compute_checksum return?"})
            self.assertEqual(asked.status_code, 200, asked.text)
            turn_id = asked.json()["turns"][0]["turn_id"]
            for checkpoint in range(3):
                response = await client.post(f"{session_path}/turns/{turn_id}/step", headers=auth,
                                             json={"expected_checkpoint": checkpoint})
                self.assertEqual(response.status_code, 200, response.text)
            citations = response.json()["turns"][0]["draft"]["citations"]
            cited = next(c for c in citations if c["relpath"] == "module_a.py")
            source_path = session_path + "/source"
            params = {"chunk_id": cited["chunk_id"]}
            first = await client.get(source_path, headers=auth, params=params)
            self.assertEqual(first.status_code, 200, first.text)
            self.assertEqual(first.json(), cited)
            (repo / "module_a.py").write_text("def compute_checksum(data):\n    return 999\n")
            reopened = await client.get(source_path, headers=auth, params=params)
            self.assertEqual(reopened.json(), first.json())
            self.assertIn("sum(data) % 256", reopened.json()["excerpt"])
            self.assertEqual(reopened.json()["revision"], revision)
            self.assertEqual((await client.get(source_path, params=params)).status_code, 401)
            other = {"session_id": str(uuid4()), "token": secrets.token_urlsafe(32)}
            self.assertEqual((await client.post(import_path, json=other)).status_code, 200)
            other_auth = {"Authorization": "Bearer " + other["token"]}
            self.assertEqual((await client.get(source_path, headers=other_auth, params=params)).status_code, 404)
