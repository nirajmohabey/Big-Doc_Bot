"""Kill an HTTP worker between durable commit and acknowledgement, then redeliver."""
import argparse
import concurrent.futures
import hashlib
import http.client
import json
import os
import secrets
import signal
import socket
import subprocess
import sys
import tempfile
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
INTERRUPTED = "evaluation.interrupted_worker:app"
NORMAL = "api.conversation_app:app"


def wait_for(probe, description):
    for _ in range(150):
        try:
            result = probe()
            if result:
                return result
        except HTTPError:
            raise
        except (ConnectionError, URLError, TimeoutError):
            pass
        time.sleep(0.2)
    raise RuntimeError(f"Timed out waiting for {description}")


class Api:
    def __init__(self, port):
        self.origin = f"http://127.0.0.1:{port}"
        self.session = str(uuid.uuid4())
        self.path = "/v1/conversations/" + self.session
        self.token = secrets.token_urlsafe(32)

    def request(self, path, payload=None, *, token=None):
        headers = {"Authorization": f"Bearer {token or self.token}"}
        if payload is not None:
            headers["Content-Type"] = "application/json"
        data = json.dumps(payload).encode() if payload is not None else None
        request = Request(self.origin + path, data=data, headers=headers)
        with urlopen(request, timeout=40) as response:
            return json.load(response)

    def ready(self):
        with urlopen(self.origin + "/", timeout=2) as response:
            return response.status == 200

    def step(self, turn_id, checkpoint):
        return self.request(self.path + f"/turns/{turn_id}/step", {"expected_checkpoint": checkpoint})


@contextmanager
def workers(docker, port, database):
    """Start worker A, yield its replacement function, clean up only this drill's resources."""
    environment = {**os.environ, "BIGDOC_PORT": str(port), "BIGDOC_DATABASE_URL": database}
    if docker:
        compose = ["docker", "compose", "--project-name", "bigdoc-drill-" + uuid.uuid4().hex[:12]]
        def run(args):
            return subprocess.run(args, cwd=ROOT, env=environment, check=True, text=True,
                                  stdout=subprocess.PIPE).stdout.strip()
        first = None
        try:
            subprocess.run([*compose, "build", "api"], cwd=ROOT, env=environment, check=True)
            first = run([*compose, "run", "--detach", "--service-ports", "--no-deps", "api",
                         "python", "-m", "uvicorn", INTERRUPTED, "--host", "0.0.0.0", "--port", "8000"])
            def replace():
                run(["docker", "kill", "--signal", "KILL", first])
                assert run(["docker", "inspect", "-f", "{{.State.ExitCode}}", first]) == "137"
                run([*compose, "up", "--detach", "--wait", "--wait-timeout", "70", "api"])
                second = run([*compose, "ps", "-q", "api"])
                assert first != second and second
                return {"first": first[:12], "second": second[:12], "termination": "SIGKILL (137)"}
            yield replace
        except Exception:
            if first:
                subprocess.run(["docker", "logs", "--tail", "25", first], check=False)
            subprocess.run([*compose, "logs", "--tail", "25", "api"], cwd=ROOT, env=environment, check=False)
            raise
        finally:
            if first:
                subprocess.run(["docker", "rm", "-f", first], check=False)
            subprocess.run([*compose, "down", "--volumes", "--remove-orphans"], cwd=ROOT,
                           env=environment, check=True)
    else:
        processes = []
        pid_directory = tempfile.TemporaryDirectory()
        def start(app_name):
            pid_file = Path(pid_directory.name) / str(len(processes))
            process = subprocess.Popen([sys.executable, "-m", "evaluation.interrupted_worker", app_name,
                                        str(port), str(pid_file)], cwd=ROOT, env=environment)
            processes.append((process, pid_file))
            return process, pid_file
        def actual_pid(file):
            # Windows virtualenv executables can launch a separate interpreter process.
            return wait_for(lambda: int(file.read_text()) if file.is_file() and file.stat().st_size else None,
                            "worker PID")
        def terminate(process, pid_file):
            if process.poll() is None:
                pid = actual_pid(pid_file)
                os.kill(pid, signal.SIGTERM if os.name == "nt" else signal.SIGKILL)
            return process.wait(timeout=10)
        try:
            first, first_file = start(INTERRUPTED)
            def replace():
                first_pid = actual_pid(first_file)
                assert terminate(first, first_file) != 0
                _, second_file = start(NORMAL)
                second_pid = actual_pid(second_file)
                assert first_pid != second_pid
                return {"first": first_pid, "second": second_pid, "termination": "forced process exit"}
            yield replace
        finally:
            for process, pid_file in processes:
                terminate(process, pid_file)
            pid_directory.cleanup()


def exercise(api, replace):
    wait_for(api.ready, "first worker")
    api.request("/v1/conversations", {"session_id": api.session, "token": api.token})
    submission = {"request_key": "document-checksum", "question": "How does compute_checksum calculate the checksum?"}
    created = api.request(api.path + "/turns", submission)
    initial = created["turns"][0]
    turn_id = initial["turn_id"]
    assert initial["checkpoint"] == 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as thread:
        unanswered = thread.submit(api.step, turn_id, 0)
        def committed():
            turn = api.request(api.path)["turns"][0]
            return turn if turn["checkpoint"] == 1 else None
        saved = wait_for(committed, "committed checkpoint while step response is held")
        assert not unanswered.done() and len(saved["tool_results"]) == 1
        identities = replace()
        try:
            unanswered.result(timeout=15)
        except (ConnectionError, http.client.RemoteDisconnected, URLError) as exc:
            if isinstance(exc, HTTPError):
                raise
        else:
            raise AssertionError("The old worker acknowledged the held request")

    wait_for(api.ready, "replacement worker")
    retried = api.request(api.path + "/turns", submission)
    assert len(retried["turns"]) == 1 and retried["turns"][0]["turn_id"] == turn_id
    redelivered = api.step(turn_id, 0)["turns"][0]
    assert redelivered["checkpoint"] == 1 and redelivered["tool_results"] == saved["tool_results"]
    api.step(turn_id, 1)
    finished = api.step(turn_id, 2)
    first = finished["turns"][0]
    assert first["status"] == "completed" and first["checkpoint"] == 3 and first["remaining_steps"] == 0
    assert [row["tool"] for row in first["tool_results"]] == ["search_chunks", "read_passages", "assemble_draft"]
    assert first["draft"]["text"]
    assert api.step(turn_id, 2)["turns"][0] == first
    assert len(finished["turns"]) == 1
    revision = finished["revision"]
    citations = first["draft"]["citations"]
    assert citations and all(c["revision"] == revision and c["excerpt"] for c in citations)
    assert any("compute_checksum" in c["excerpt"] for c in citations)
    followup = {"request_key": "reopen-evidence", "question": "Show me the source for the previous answer."}
    next_turn = api.request(api.path + "/turns", followup)["turns"][-1]
    assert next_turn["turn_id"] != turn_id
    for checkpoint in range(3):
        final = api.step(next_turn["turn_id"], checkpoint)
    assert len(final["turns"]) == 2 and final["turns"][0] == first
    followup_draft = final["turns"][1]["draft"]
    assert followup_draft["based_on_turn_id"] == turn_id
    followup_citations = followup_draft["citations"]
    original_ids = {c["chunk_id"] for c in citations}
    assert followup_citations and all(c["revision"] == revision and c["chunk_id"] in original_ids
                                      for c in followup_citations)
    for citation in followup_citations:
        source = api.request(api.path + "/source?" + urlencode({"chunk_id": citation["chunk_id"]}))
        assert source == citation and f"/blob/{revision}/" in source["source_url"]
        lines = (ROOT / "evaluation/fixtures/golden_repo" / citation["relpath"]).read_text(encoding="utf-8").splitlines()
        assert "\n".join(lines[citation["start_line"] - 1:citation["end_line"]]).strip() == citation["excerpt"]
    return {
        "workers": identities, "session_id": api.session, "turn_id": turn_id, "source_revision": revision,
        "interrupted_after_checkpoint": saved["checkpoint"],
        "redelivered_checkpoint": 0, "tool_results_after_redelivery": len(redelivered["tool_results"]),
        "completed_checkpoint": first["checkpoint"], "drafts_after_recovery": len(finished["turns"]),
        "tool_sequence": [result["tool"] for result in first["tool_results"]],
        "first_draft_sha256": hashlib.sha256(first["draft"]["text"].encode()).hexdigest(),
        "followup_turn_id": next_turn["turn_id"], "durable_turns": len(final["turns"]),
        "followup_based_on_turn_id": followup_draft["based_on_turn_id"],
        "followup_citations": [{field: c[field] for field in ("relpath", "start_line", "end_line", "chunk_id",
                                                              "revision", "source_url")} for c in followup_citations],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docker", action="store_true", help="kill and replace containers on a named SQLite volume")
    parser.add_argument("--output", type=Path, help="write the verified, token-free JSON receipt here")
    parser.add_argument("--postgres", action="store_true", help="use BIGDOC_TEST_DATABASE_URL for the native process drill")
    args = parser.parse_args()
    if args.docker and args.postgres:
        parser.error("The container drill verifies the named SQLite volume")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    with tempfile.TemporaryDirectory() as directory:
        db = os.environ["BIGDOC_TEST_DATABASE_URL"] if args.postgres else str(Path(directory) / "conversations.sqlite3")
        with workers(args.docker, port, db) as replace:
            receipt = exercise(Api(port), replace)
    receipt.update({"runtime": "Docker" if args.docker else "native processes",
                    "storage": "PostgreSQL" if args.postgres else "SQLite",
                    "verified_at": datetime.now(timezone.utc).isoformat()})
    output = json.dumps(receipt, indent=2) + "\n"
    if args.output:
        args.output.write_text(output, encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
