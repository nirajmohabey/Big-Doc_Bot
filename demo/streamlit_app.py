"""
Optional UI: calls the FastAPI backend (start API first: uvicorn api.main:app --port 8000).
Install: pip install -r requirements-demo.txt
Run: streamlit run demo/streamlit_app.py
"""

import os
import time

import httpx
import streamlit as st

API = os.environ.get("CODE_INTEL_API", "http://127.0.0.1:8000")


st.set_page_config(page_title="Code Intelligence (demo client)", layout="wide")
st.link_button("Open resumable documentation conversations", API.rstrip("/") + "/conversations")
st.title("Code Intelligence — v1 API client")

try:
    r = httpx.get(f"{API}/v1/health", timeout=10.0)
except httpx.RequestError as e:
    st.error(f"API not reachable ({e}). Start: uvicorn api.main:app --port 8000")
    st.stop()

if r.status_code != 200:
    st.error("API not reachable. Start: uvicorn api.main:app --port 8000")
    st.stop()

st.subheader("Liveness (`GET /v1/health`)")
st.json(r.json())

key = st.text_input("Analysis key", type="password")
headers = {"X-Analysis-Key": key}

tab1, tab2 = st.tabs(["Analyze local repo (async job)", "Summarize snippet"])

with tab1:
    repository = st.text_input("Configured repository name")
    max_files = st.number_input("max_files", min_value=1, max_value=128, value=5)
    if st.button("POST /v1/jobs/analyze"):
        body = {
            "source": {"kind": "local", "repository": repository},
            "max_files": int(max_files),
        }
        pr = httpx.post(f"{API}/v1/jobs/analyze", json=body, headers=headers, timeout=60.0)
        st.write("HTTP", pr.status_code)
        if pr.status_code != 200:
            st.json(pr.json() if pr.content else {})
            st.stop()
        created = pr.json()
        job_id = created["job_id"]
        st.write("job_id:", job_id)
        status = "pending"
        last = {}
        for _ in range(600):
            jr = httpx.get(f"{API}/v1/jobs/{job_id}", headers=headers, timeout=60.0)
            if jr.status_code != 200:
                st.error("Job status unavailable.")
                st.stop()
            last = jr.json()
            status = last.get("status", "")
            if status in ("completed", "failed"):
                break
            time.sleep(1)
        st.write("final status:", status)
        st.json(last)
        if status == "completed":
            st.link_button("Ask about this analysis", f"{API.rstrip('/')}/conversations?job={job_id}")
        res = last.get("result") or {}
        fp = res.get("repo_fingerprint")
        if fp:
            st.info(f"Use this `repo_fingerprint` for RAG summarize: `{fp}`")

with tab2:
    code = st.text_area("Code", height=200)
    use_idx = st.checkbox("use_repository_index (disk FAISS by fingerprint)", value=False)
    fp = st.text_input("repo_fingerprint (required if index is on)", value="")
    if st.button("POST /v1/summarize"):
        body = {
            "content": code,
            "language": None,
            "path": "snippet.py",
            "use_repository_index": use_idx,
            "repo_fingerprint": fp or None,
        }
        sr = httpx.post(f"{API}/v1/summarize", json=body, headers=headers, timeout=120.0)
        st.write("HTTP", sr.status_code)
        st.json(sr.json())
