"""Streamlit test UI for the SVU & SVNU Admissions RAG API.

A one-to-one replacement for the old HTML/CSS/JS page in this folder:
- health check of the FastAPI server
- POST /ask and POST /retrieve with all optional filters
- formatted answer + sources, raw JSON, equivalent curl command, GET /stats

Run with:
    streamlit run test_ui/streamlit_app.py
"""

from __future__ import annotations

import html
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import requests
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_BASE_URL = "http://127.0.0.1:8000"
BACKENDS = ["auto", "api", "in-process"]
BACKEND_LABELS = {
    "auto": "تلقائي (API إن كان متاحاً وإلا مباشر)",
    "api": "API Server (FastAPI)",
    "in-process": "مباشر داخل التطبيق (in-process)",
}

SAMPLES = [
    ("طب الأهلية (وافد)", "ازاي اقدم في كلية الطب جامعة جنوب الوادي الأهلية كطالب وافد؟"),
    ("هندسة الحكومية (مصري)", "كيف يقدم الطالب المصري في كلية الهندسة؟"),
    ("SVU Engineering (EN)", "How do I apply to Faculty of Engineering (SVU) as a regular student?"),
    ("سؤال خارج النطاق", "ما هي عاصمة فرنسا؟"),
]

UNIVERSITY_TYPES = ["", "National", "Public", "Public / National"]
STUDENT_TYPES = ["", "Regular", "International"]

RTL_CSS = """
<style>
  .stApp { direction: rtl; text-align: right; }
  .stApp [data-testid="stMarkdownContainer"] { direction: rtl; }
  .stApp textarea, .stApp input[type="text"], .stApp input[type="password"] {
    unicode-bidi: plaintext; text-align: right;
  }
  .stApp pre, .stApp code, .stApp [data-testid="stCodeBlock"] { direction: ltr; text-align: left; }
  .stApp [data-testid="stSelectbox"] label, .stApp [data-testid="stRadio"] { text-align: right; }

  .ui-badge {
    display: inline-flex; align-items: center; gap: .5rem;
    padding: .45rem .9rem; border-radius: 999px; font-weight: 600; font-size: .95rem;
    border: 1px solid transparent;
  }
  .ui-badge .dot { width: .6rem; height: .6rem; border-radius: 50%; background: currentColor; }
  .ui-badge.ok   { color: #137333; background: #e6f4ea; border-color: #b7e1c3; }
  .ui-badge.pending { color: #b06000; background: #fef7e0; border-color: #f2dfa0; }
  .ui-badge.err  { color: #c5221f; background: #fce8e6; border-color: #f3b9b5; }
  @media (prefers-color-scheme: dark) {
    .ui-badge.ok   { color: #5bb974; background: #142c1d; border-color: #235034; }
    .ui-badge.pending { color: #fdd663; background: #2f2512; border-color: #5c4a1d; }
    .ui-badge.err  { color: #f28b82; background: #331919; border-color: #5c2a27; }
  }
  .ui-meta { color: rgba(128,128,128,.95); font-size: .9rem; margin-inline-start: .5rem; }

  .metric-pill {
    display: inline-block; margin: 0 .25rem .4rem 0; padding: .25rem .7rem;
    border-radius: 999px; font-size: .85rem; font-weight: 600; direction: ltr;
    background: rgba(128,128,128,.14); border: 1px solid rgba(128,128,128,.28);
  }
  .metric-pill.ok   { color: #137333; background: #e6f4ea; border-color: #b7e1c3; }
  .metric-pill.warn { color: #b06000; background: #fef7e0; border-color: #f2dfa0; }
  .metric-pill.err  { color: #c5221f; background: #fce8e6; border-color: #f3b9b5; }
  @media (prefers-color-scheme: dark) {
    .metric-pill.ok   { color: #5bb974; background: #142c1d; border-color: #235034; }
    .metric-pill.warn { color: #fdd663; background: #2f2512; border-color: #5c4a1d; }
    .metric-pill.err  { color: #f28b82; background: #331919; border-color: #5c2a27; }
  }

  .answer-box {
    border: 1px solid rgba(128,128,128,.3); border-inline-start: 5px solid #0b57d0;
    border-radius: 12px; padding: 1rem 1.1rem; margin-bottom: 1rem;
    background: rgba(11,87,208,.06);
  }
  .answer-box.not-grounded { border-inline-start-color: #b06000; background: rgba(176,96,0,.08); }
  .answer-box.error-box { border-inline-start-color: #c5221f; background: rgba(197,34,31,.08); }
  .answer-title { font-weight: 700; margin: 0 0 .5rem; font-size: .95rem; opacity: .85; }
  .answer-text { margin: 0; white-space: pre-wrap; line-height: 1.8; font-size: 1.02rem; }

  .stage-tag, .tag {
    display: inline-block; margin: 0 .25rem .35rem 0; padding: .2rem .6rem;
    border-radius: 6px; font-size: .8rem; direction: ltr;
    background: rgba(128,128,128,.14); border: 1px solid rgba(128,128,128,.25);
  }
  .source-card {
    border: 1px solid rgba(128,128,128,.28); border-radius: 10px;
    padding: .8rem .9rem; margin-bottom: .7rem; background: rgba(128,128,128,.06);
  }
  .source-head { display: flex; flex-wrap: wrap; gap: .4rem; justify-content: space-between; align-items: center; margin-bottom: .5rem; }
  .source-tags { display: flex; flex-wrap: wrap; }
  .similarity-badge {
    font-size: .8rem; font-weight: 700; direction: ltr; padding: .2rem .6rem;
    border-radius: 999px; background: rgba(11,87,208,.12); border: 1px solid rgba(11,87,208,.35); color: #0b57d0;
  }
  @media (prefers-color-scheme: dark) { .similarity-badge { color: #6ea8fe; } }
  .source-text { margin: 0; line-height: 1.7; white-space: pre-wrap; font-size: .93rem; }

  .stats-grid { display: flex; flex-wrap: wrap; gap: .6rem; margin-bottom: .8rem; }
  .stat-tile {
    flex: 1 1 130px; border: 1px solid rgba(128,128,128,.3); border-radius: 10px;
    padding: .7rem .8rem; text-align: center; background: rgba(128,128,128,.06);
  }
  .stat-value { font-size: 1.35rem; font-weight: 800; }
  .stat-name { font-size: .8rem; opacity: .75; }
</style>
"""


def init_state() -> None:
    defaults: dict[str, Any] = {
        "question": "",
        "result": None,
        "stats": None,
        "stats_error": None,
        "api_base_url": get_secret("API_BASE_URL", DEFAULT_BASE_URL),
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def base_url() -> str:
    raw = (st.session_state["api_base_url"] or "").strip()
    if not raw:
        return DEFAULT_BASE_URL
    if "://" not in raw:
        raw = f"http://{raw}"
    return raw.rstrip("/")


def clear_form() -> None:
    """Runs as a button callback, before widgets are instantiated."""
    st.session_state["question"] = ""
    st.session_state["result"] = None


def get_secret(name: str, default: str = "") -> str:
    """Read from Streamlit secrets (Cloud) first, then environment variables."""
    try:
        value = st.secrets.get(name)
    except Exception:
        value = None
    if value:
        return str(value).strip()
    return (os.getenv(name) or default).strip()


def apply_secrets_to_env() -> None:
    """Expose Streamlit secrets to the rag pipeline, which reads env vars."""
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GEMINI_MODEL"):
        value = get_secret(name)
        if value:
            os.environ.setdefault(name, value)


@st.cache_resource(show_spinner=False)
def get_pipeline():
    """Load the RAG pipeline once per server process (used on Streamlit Cloud)."""
    from rag.config import get_settings
    from rag.pipeline import SVURagPipeline

    return SVURagPipeline(settings=get_settings())


def get_in_process_health() -> dict[str, Any]:
    try:
        pipeline = get_pipeline()
        stats = pipeline.indexer.get_stats()
        return {
            "ok": True,
            "data": {
                "indexed_chunks": stats.get("total_chunks", 0),
                "gemini_model": pipeline.settings.gemini_model,
                "gemini_api_key_configured": pipeline.generator.is_api_key_configured(),
            },
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


@st.cache_data(ttl=5, show_spinner=False)
def fetch_health(url: str) -> dict[str, Any]:
    """Check the API, retrying briefly in case the server is still starting."""
    last_error = ""
    for attempt in range(3):
        try:
            resp = requests.get(f"{url}/health", timeout=(1.5, 5))
            if resp.status_code != 200:
                return {"ok": False, "error": f"HTTP {resp.status_code}"}
            return {"ok": True, "data": resp.json()}
        except requests.RequestException as exc:
            last_error = str(exc)
            if attempt < 2:
                time.sleep(0.5)
    return {"ok": False, "error": last_error}


def health_badge_html(health: dict[str, Any], url: str) -> str:
    if health["ok"]:
        data = health["data"]
        key_status = "مفتاح Gemini مُعد" if data.get("gemini_api_key_configured") else "بدون مفتاح Gemini في .env"
        meta = (
            f"Chunks: {data.get('indexed_chunks', '-')} • "
            f"Model: {data.get('gemini_model', '-')} • {key_status}"
        )
        return (
            '<span class="ui-badge ok"><span class="dot"></span>السيرفر متصل وجاهز</span>'
            f'<span class="ui-meta">{html.escape(meta)}</span>'
        )
    return (
        '<span class="ui-badge err"><span class="dot"></span>تعذر الاتصال بالسيرفر</span>'
        f'<span class="ui-meta">تأكد أن السيرفر يعمل على {html.escape(url)}</span>'
    )


def in_process_health_badge_html(health: dict[str, Any]) -> str:
    if health["ok"]:
        data = health["data"]
        key_status = (
            "مفتاح Gemini مُعد"
            if data.get("gemini_api_key_configured")
            else "بدون مفتاح Gemini (أضفه في Secrets)"
        )
        meta = (
            f"Chunks: {data.get('indexed_chunks', '-')} • "
            f"Model: {data.get('gemini_model', '-')} • {key_status}"
        )
        return (
            '<span class="ui-badge ok"><span class="dot"></span>الوضع المباشر جاهز (داخل التطبيق)</span>'
            f'<span class="ui-meta">{html.escape(meta)}</span>'
        )
    return (
        '<span class="ui-badge err"><span class="dot"></span>تعذر تحميل البايبلاين المباشر</span>'
        f'<span class="ui-meta">{html.escape(health.get("error", ""))}</span>'
    )


def build_curl(url: str, payload: dict[str, Any], custom_key: str) -> str:
    body = json.dumps(payload, ensure_ascii=False).replace("'", "'\\''")
    lines = [
        f'curl -X POST "{url}" \\',
        '  -H "Content-Type: application/json" \\',
    ]
    if custom_key:
        lines.append(f'  -H "X-Gemini-API-Key: {custom_key}" \\')
    lines.append(f"  -d '{body}'")
    return "\n".join(lines)


def chunk_to_dict(chunk: Any) -> dict[str, Any]:
    return {
        "chunk_id": chunk.chunk_id,
        "similarity": chunk.similarity,
        "metadata": chunk.metadata,
        "text": chunk.text,
    }


def run_in_process_request(
    mode: str,
    question: str,
    options: dict[str, Any],
    custom_key: str,
    payload: dict[str, Any],
    curl_cmd: str,
    url: str,
) -> None:
    """Execute the request through the local pipeline (no API server needed)."""
    started = time.perf_counter()
    try:
        pipeline = get_pipeline()
        if mode == "retrieve":
            chunks = pipeline.retrieve(
                query=question,
                top_k=options.get("top_k"),
                min_similarity=options.get("min_similarity"),
                university_type=options.get("university_type") or None,
                student_type=options.get("student_type") or None,
            )
            data: Any = {
                "question": question,
                "count": len(chunks),
                "chunks": [chunk_to_dict(c) for c in chunks],
            }
        else:
            data = pipeline.ask(
                query=question,
                top_k=options.get("top_k"),
                min_similarity=options.get("min_similarity"),
                university_type=options.get("university_type") or None,
                student_type=options.get("student_type") or None,
                api_key_override=custom_key or None,
            )
        status = 200
    except RuntimeError as exc:
        data, status = {"detail": str(exc)}, 400
    except Exception as exc:
        data, status = {"detail": f"Generation failed: {exc}"}, 500

    latency_ms = round((time.perf_counter() - started) * 1000)
    st.session_state["result"] = {
        "kind": "response",
        "mode": mode,
        "status": status,
        "latency_ms": latency_ms,
        "data": data,
        "raw_text": json.dumps(data, ensure_ascii=False, indent=2, default=str),
        "curl": curl_cmd,
        "payload": payload,
        "url": url,
        "backend": "in-process",
    }


def send_request(
    mode: str, question: str, options: dict[str, Any], custom_key: str, backend: str = "api"
) -> None:
    url = f"{base_url()}/{ 'retrieve' if mode == 'retrieve' else 'ask' }"
    payload: dict[str, Any] = {"question": question}
    for key, value in options.items():
        if value is not None and value != "":
            payload[key] = value

    headers = {"Content-Type": "application/json"}
    effective_key = custom_key if mode == "ask" else ""
    if effective_key:
        headers["X-Gemini-API-Key"] = effective_key

    curl_cmd = build_curl(url, payload, effective_key)
    if backend == "in-process":
        run_in_process_request(mode, question, options, effective_key, payload, curl_cmd, url)
        return
    timeout = 60 if mode == "retrieve" else 120
    started = time.perf_counter()

    try:
        resp = requests.post(url, json=payload, headers=headers, timeout=timeout)
        latency_ms = round((time.perf_counter() - started) * 1000)
        try:
            data: Any = resp.json()
            raw_text = json.dumps(data, ensure_ascii=False, indent=2)
        except ValueError:
            data = None
            raw_text = resp.text
        st.session_state["result"] = {
            "kind": "response",
            "mode": mode,
            "status": resp.status_code,
            "latency_ms": latency_ms,
            "data": data,
            "raw_text": raw_text,
            "curl": curl_cmd,
            "payload": payload,
            "url": url,
            "backend": "api",
        }
    except requests.RequestException as exc:
        latency_ms = round((time.perf_counter() - started) * 1000)
        st.session_state["result"] = {
            "kind": "network_error",
            "mode": mode,
            "latency_ms": latency_ms,
            "error": str(exc),
            "raw_text": json.dumps({"error": str(exc)}, ensure_ascii=False, indent=2),
            "curl": curl_cmd,
            "payload": payload,
            "url": url,
            "backend": "api",
        }


def load_stats(backend: str = "api") -> None:
    if backend == "in-process":
        try:
            data = get_pipeline().indexer.get_stats()
            if not isinstance(data, dict):
                raise ValueError("unexpected /stats response")
            st.session_state["stats"] = data
            st.session_state["stats_error"] = None
        except Exception as exc:
            st.session_state["stats"] = None
            st.session_state["stats_error"] = str(exc)
        return
    try:
        resp = requests.get(f"{base_url()}/stats", timeout=10)
        resp.raise_for_status()
        data = resp.json()
        if not isinstance(data, dict):
            raise ValueError("unexpected /stats response")
        st.session_state["stats"] = data
        st.session_state["stats_error"] = None
    except (requests.RequestException, ValueError) as exc:
        st.session_state["stats"] = None
        st.session_state["stats_error"] = str(exc)


def render_metrics(result: dict[str, Any]) -> None:
    pills: list[tuple[str, str]] = []
    if result["kind"] == "network_error":
        pills.append(("Network Error", "err"))
        pills.append((f"{result['latency_ms']} ms", ""))
    else:
        status = result["status"]
        pills.append((f"HTTP {status}", "ok" if 200 <= status < 300 else "err"))
        pills.append((f"{result['latency_ms']} ms", ""))
        data = result["data"]
        if isinstance(data, dict):
            if data.get("language"):
                pills.append((f"Lang: {data['language']}", ""))
            if result["mode"] == "ask" and isinstance(data.get("grounded"), bool):
                pills.append(
                    ("Grounded: true" if data["grounded"] else "Grounded: false",
                     "ok" if data["grounded"] else "warn")
                )
            count: int | None = None
            if isinstance(data.get("sources"), list):
                count = len(data["sources"])
            elif isinstance(data.get("chunks"), list):
                count = len(data["chunks"])
            if count is not None:
                pills.append((f"Chunks: {count}", ""))
    html_pills = "".join(
        f'<span class="metric-pill {tone}">{html.escape(text)}</span>' for text, tone in pills
    )
    st.markdown(html_pills, unsafe_allow_html=True)


def render_sources(items: list[Any], title: str) -> None:
    st.markdown(f'<p class="answer-title">{html.escape(title)}</p>', unsafe_allow_html=True)
    if not items:
        st.info("لا توجد مقاطع مطابقة فوق حد التشابه المحدد.")
        return

    cards: list[str] = []
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            continue
        meta_raw = item.get("metadata")
        meta = meta_raw if isinstance(meta_raw, dict) else item
        tags = [f"#{index + 1}"]
        for key in ("college", "university_type", "student_type", "source_file"):
            value = meta.get(key)
            if value:
                tags.append(str(value))
        tags_html = "".join(f'<span class="tag">{html.escape(tag)}</span>' for tag in tags)

        similarity = item.get("similarity")
        sim_text = f"{similarity:.4f}" if isinstance(similarity, (int, float)) else str(similarity)
        text = html.escape(str(item.get("text", "")))

        cards.append(
            '<article class="source-card">'
            '<div class="source-head">'
            f'<div class="source-tags">{tags_html}</div>'
            f'<span class="similarity-badge">Similarity: {html.escape(sim_text)}</span>'
            "</div>"
            f'<p class="source-text">{text}</p>'
            "</article>"
        )
    st.markdown("".join(cards), unsafe_allow_html=True)


def render_formatted(result: dict[str, Any]) -> None:
    if result["kind"] == "network_error":
        st.markdown(
            '<div class="answer-box error-box">'
            '<p class="answer-title">تعذر الوصول إلى السيرفر</p>'
            f'<p class="answer-text">{html.escape(result["error"])}</p>'
            "</div>",
            unsafe_allow_html=True,
        )
        return

    status = result["status"]
    data = result["data"]

    if not (200 <= status < 300):
        detail = ""
        if isinstance(data, dict) and data.get("detail"):
            detail = str(data["detail"])
        elif data is None:
            detail = result["raw_text"]
        st.markdown(
            '<div class="answer-box error-box">'
            f'<p class="answer-title">حدث خطأ أثناء تنفيذ الطلب (HTTP {status})</p>'
            f'<p class="answer-text">{html.escape(detail)}</p>'
            "</div>",
            unsafe_allow_html=True,
        )
        return

    if not isinstance(data, dict):
        st.markdown(
            '<div class="answer-box error-box">'
            '<p class="answer-title">الرد لم يكن بصيغة JSON صالحة</p>'
            f'<p class="answer-text">{html.escape(result["raw_text"])}</p>'
            "</div>",
            unsafe_allow_html=True,
        )
        return

    if result["mode"] == "ask":
        answer = html.escape(str(data.get("answer", "")))
        reason = html.escape(str(data.get("reason") or "ok"))
        box_class = "answer-box not-grounded" if data.get("grounded") is False else "answer-box"
        st.markdown(
            f'<div class="{box_class}">'
            f'<p class="answer-title">الإجابة ({reason})</p>'
            f'<p class="answer-text">{answer}</p>'
            "</div>",
            unsafe_allow_html=True,
        )
        stages = data.get("pipeline_stages")
        if isinstance(stages, list) and stages:
            tags = "".join(f'<span class="stage-tag">{html.escape(str(s))}</span>' for s in stages)
            st.markdown(
                '<p class="answer-title">مراحل البايبلاين المنفذة:</p>' + tags,
                unsafe_allow_html=True,
            )
        render_sources(
            data.get("sources") if isinstance(data.get("sources"), list) else [],
            f"المصادر المسترجعة ({len(data.get('sources') or [])}):",
        )
    else:
        chunks = data.get("chunks") if isinstance(data.get("chunks"), list) else []
        count = data.get("count", len(chunks))
        render_sources(chunks, f"الـ Chunks المسترجعة ({count}):")


def render_stats(backend: str = "api") -> None:
    top = st.columns([1, 3])
    with top[0]:
        if st.button("تحديث الإحصائيات", key="refresh_stats", use_container_width=True):
            load_stats(backend)

    if st.session_state.get("stats_error"):
        st.error(f"تعذر جلب الإحصائيات: {st.session_state['stats_error']}")
        return
    data = st.session_state.get("stats")
    if not data:
        st.caption("اضغط «تحديث الإحصائيات» لجلب إحصائيات ChromaDB.")
        return

    colleges = data.get("colleges") if isinstance(data.get("colleges"), list) else []
    entries = [
        ("إجمالي الـ Chunks", data.get("total_chunks", "-")),
        ("اسم الـ Collection", data.get("collection_name", "-")),
        ("عدد الكليات", data.get("unique_colleges", len(colleges) if colleges else "-")),
    ]
    tiles = "".join(
        f'<div class="stat-tile"><div class="stat-value">{html.escape(str(value))}</div>'
        f'<div class="stat-name">{html.escape(label)}</div></div>'
        for label, value in entries
    )
    st.markdown(f'<div class="stats-grid">{tiles}</div>', unsafe_allow_html=True)

    if colleges:
        chips = "".join(f'<span class="tag">{html.escape(str(c))}</span>' for c in colleges)
        st.markdown('<p class="answer-title">الكليات المفهرسة:</p>' + chips, unsafe_allow_html=True)

    st.code(json.dumps(data, ensure_ascii=False, indent=2), language="json")


def main() -> None:
    st.set_page_config(
        page_title="SVU & SVNU RAG — واجهة اختبار النظام",
        page_icon="🎓",
        layout="wide",
    )
    init_state()
    apply_secrets_to_env()
    st.markdown(RTL_CSS, unsafe_allow_html=True)

    st.title("واجهة اختبار نظام القبول (SVU & SVNU RAG)")
    st.caption("اختبار مباشر لـ Endpoints الـ API وعرض الإجابة والمصادر والـ JSON الخام بدل Curl")

    # --- Server connection ---
    with st.container(border=True):
        backend_choice = st.radio(
            "طريقة التشغيل (Backend)",
            options=BACKENDS,
            key="backend_mode",
            horizontal=True,
            format_func=lambda value: BACKEND_LABELS[value],
        )
        cols = st.columns([2.2, 1.3, 1])
        with cols[0]:
            st.text_input("عنوان السيرفر", key="api_base_url", placeholder=DEFAULT_BASE_URL)
        with cols[1]:
            st.write("")
            if st.button("فحص الاتصال", use_container_width=True):
                fetch_health.clear()
        with cols[2]:
            st.write("")
            st.caption(f"`:8000` افتراضي")

        health = fetch_health(base_url())
        if backend_choice == "api":
            backend = "api"
        elif backend_choice == "in-process":
            backend = "in-process"
        else:
            backend = "api" if health["ok"] else "in-process"

        if backend == "api":
            st.markdown(health_badge_html(health, base_url()), unsafe_allow_html=True)
        else:
            local_health = get_in_process_health()
            st.markdown(in_process_health_badge_html(local_health), unsafe_allow_html=True)
            if health["ok"]:
                st.caption("API متاح أيضاً على العنوان الحالي.")

    left, right = st.columns([1, 1.15], gap="large")

    # --- Query form ---
    with left:
        st.subheader("إرسال استعلام للاختبار")

        st.caption("أمثلة سريعة للتجربة:")
        sample_cols = st.columns(2)
        for index, (label, sample) in enumerate(SAMPLES):
            with sample_cols[index % 2]:
                if st.button(label, key=f"sample_{index}", use_container_width=True):
                    st.session_state["question"] = sample

        with st.form("rag_form"):
            mode = st.radio(
                "نوع الطلب (Endpoint)",
                key="endpoint_mode",
                options=["ask", "retrieve"],
                format_func=lambda value: (
                    "POST /ask — إجابة كاملة (استرجاع + توليد عبر Gemini)"
                    if value == "ask"
                    else "POST /retrieve — استرجاع فقط (بدون Gemini)"
                ),
            )
            question = st.text_area(
                "السؤال (عربي أو إنجليزي) *",
                key="question",
                height=120,
                placeholder="مثال: ازاي اقدم في كلية الطب جامعة جنوب الوادي الأهلية كطالب وافد؟",
            )

            with st.expander("خيارات متقدمة وفلاتر الاختبار (اختياري)"):
                adv_cols = st.columns(2)
                with adv_cols[0]:
                    university_type = st.selectbox(
                        "نوع الجامعة (university_type)", UNIVERSITY_TYPES, key="university_type"
                    )
                    top_k = st.number_input(
                        "عدد النتائج (top_k)", min_value=1, max_value=20, value=6, step=1, key="top_k"
                    )
                with adv_cols[1]:
                    student_type = st.selectbox(
                        "نوع الطالب (student_type)", STUDENT_TYPES, key="student_type"
                    )
                    min_similarity = st.number_input(
                        "حد التشابه (min_similarity)", min_value=0.0, max_value=1.0,
                        value=0.69, step=0.01, format="%.2f", key="min_similarity",
                    )
                gemini_key = st.text_input(
                    "مفتاح X-Gemini-API-Key مخصص (اختياري)",
                    key="gemini_key",
                    type="password",
                    help="يُرسل في الهيدر X-Gemini-API-Key فقط عند كتابته هنا.",
                )

            submitted = st.form_submit_button("إرسال الطلب", type="primary", use_container_width=True)

        st.button("مسح", on_click=clear_form, use_container_width=True)

        if submitted:
            if not question.strip():
                st.error("من فضلك اكتب سؤالاً أولاً قبل الإرسال.")
            else:
                with st.spinner("جاري إرسال الطلب..."):
                    send_request(
                        mode=mode,
                        question=question.strip(),
                        options={
                            "university_type": university_type,
                            "student_type": student_type,
                            "top_k": int(top_k),
                            "min_similarity": float(min_similarity),
                        },
                        custom_key=gemini_key.strip(),
                        backend=backend,
                    )

    # --- Response panel ---
    with right:
        st.subheader("نتيجة الاستجابة")
        result = st.session_state.get("result")
        if result:
            render_metrics(result)
        else:
            st.caption("أرسل سؤالاً لعرض الرد هنا")

        tab_formatted, tab_json, tab_curl, tab_stats = st.tabs(
            ["الإجابة والمصادر", "الـ JSON الخام", "أمر Curl", "إحصائيات الفهرس"]
        )

        with tab_formatted:
            if result:
                render_formatted(result)
            else:
                st.info("اكتب سؤالك في الجانب الأيسر واضغط «إرسال الطلب» لرؤية الإجابة والمصادر المسترجعة.")

        with tab_json:
            if result:
                st.code(result["raw_text"], language="json")
            else:
                st.code("// لم يتم إرسال طلب بعد", language="json")

        with tab_curl:
            if result:
                st.code(result["curl"], language="bash")
            else:
                st.code("# سيظهر أمر curl المكافئ هنا بعد إرسال الطلب", language="bash")

        with tab_stats:
            render_stats(backend)


if __name__ == "__main__":
    main()
