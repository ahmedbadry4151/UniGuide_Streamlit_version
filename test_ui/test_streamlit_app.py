"""Regression tests for the Streamlit test UI (test_ui/streamlit_app.py).

Run from the svu_rag directory:
    pytest test_ui/test_streamlit_app.py -v

Tests that call the live API are skipped when the server is not running:
    uvicorn api:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import requests
import pytest
from streamlit.testing.v1 import AppTest

APP = "test_ui/streamlit_app.py"
API_URL = "http://127.0.0.1:8000"


def api_available() -> bool:
    try:
        return requests.get(f"{API_URL}/health", timeout=1).status_code == 200
    except requests.RequestException:
        return False


requires_api = pytest.mark.skipif(not api_available(), reason="API server not running on 127.0.0.1:8000")


def run_app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    assert not at.exception, at.exception
    return at


def submit_btn(at: AppTest):
    return [b for b in at.button if b.key and b.key.startswith("FormSubmitter")][0]


def rendered_markdown(at: AppTest) -> str:
    return " ".join(m.value for m in at.markdown)


# --- Health / server URL ---------------------------------------------------


@requires_api
def test_url_without_scheme_is_normalized():
    """Typing '127.0.0.1:8000' must work, not crash with MissingSchema."""
    at = run_app()
    at.text_input(key="api_base_url").set_value("127.0.0.1:8000")
    at.run()
    assert not at.exception, at.exception
    assert "السيرفر متصل وجاهز" in rendered_markdown(at)


def test_unreachable_server_shows_error_badge_without_crashing():
    at = run_app()
    at.radio(key="backend_mode").set_value("api")
    at.text_input(key="api_base_url").set_value("http://127.0.0.1:9")
    at.run()
    assert not at.exception, at.exception
    assert "تعذر الاتصال بالسيرفر" in rendered_markdown(at)


def test_invalid_url_string_does_not_crash():
    at = run_app()
    at.radio(key="backend_mode").set_value("api")
    at.text_input(key="api_base_url").set_value("not a url")
    at.run()
    assert not at.exception, at.exception
    assert "تعذر الاتصال بالسيرفر" in rendered_markdown(at)


# --- Query form -----------------------------------------------------------


def test_empty_question_shows_error_and_sends_nothing():
    at = run_app()
    at.text_area(key="question").set_value("   ")
    submit_btn(at).click()
    at.run()
    assert not at.exception, at.exception
    assert at.session_state["result"] is None
    assert any("اكتب سؤالاً" in e.value for e in at.error)


def test_clear_button_resets_question_without_exception():
    at = run_app()
    at.text_area(key="question").set_value("سؤال تجريبي")
    at.run()
    clear = [b for b in at.button if b.label.strip() == "مسح"][0]
    clear.click()
    at.run()
    assert not at.exception, at.exception
    assert at.text_area(key="question").value == ""


@requires_api
def test_retrieve_returns_chunks_without_optional_filters():
    at = run_app()
    at.radio(key="endpoint_mode").set_value("retrieve")
    at.text_area(key="question").set_value("كيف يقدم الطالب المصري في كلية الهندسة؟")
    submit_btn(at).click()
    at.run()
    assert not at.exception, at.exception
    result = at.session_state["result"]
    assert result["status"] == 200
    assert result["data"]["chunks"]
    assert "university_type" not in result["payload"]
    assert "student_type" not in result["payload"]
    assert "Similarity:" in rendered_markdown(at)


@requires_api
def test_ask_out_of_scope_returns_fallback_answer():
    at = run_app()
    at.radio(key="backend_mode").set_value("in-process")
    at.text_area(key="question").set_value("ما هي عاصمة فرنسا؟")
    submit_btn(at).click()
    at.run()
    assert not at.exception, at.exception
    result = at.session_state["result"]
    assert result["status"] == 200
    assert result["data"]["grounded"] is False


def test_network_error_is_handled():
    at = run_app()
    at.radio(key="backend_mode").set_value("api")
    at.text_input(key="api_base_url").set_value("http://127.0.0.1:9")
    at.text_area(key="question").set_value("أي سؤال")
    submit_btn(at).click()
    at.run()
    assert not at.exception, at.exception
    assert at.session_state["result"]["kind"] == "network_error"


# --- Stats ----------------------------------------------------------------


@requires_api
def test_stats_loads():
    at = run_app()
    at.button(key="refresh_stats").click()
    at.run()
    assert not at.exception, at.exception
    assert at.session_state["stats"]["total_chunks"] > 0


def test_stats_error_when_server_unreachable():
    at = run_app()
    at.radio(key="backend_mode").set_value("api")
    at.text_input(key="api_base_url").set_value("http://127.0.0.1:9")
    at.button(key="refresh_stats").click()
    at.run()
    assert not at.exception, at.exception
    assert at.session_state["stats_error"]


# --- Backend selection: API server vs in-process pipeline -----------------

QUESTION = "كيف يقدم الطالب المصري في كلية الهندسة؟"


def submit_retrieve(at: AppTest, question: str = QUESTION) -> None:
    at.radio(key="endpoint_mode").set_value("retrieve")
    at.text_area(key="question").set_value(question)
    submit_btn(at).click()
    at.run()
    assert not at.exception, at.exception


def test_in_process_retrieve_works_without_api():
    """The deployed Streamlit Cloud app has no local FastAPI server."""
    at = run_app()
    at.text_input(key="api_base_url").set_value("http://127.0.0.1:9")
    at.radio(key="backend_mode").set_value("in-process")
    submit_retrieve(at)
    result = at.session_state["result"]
    assert result["backend"] == "in-process"
    assert result["status"] == 200
    assert result["data"]["chunks"]
    assert "Similarity:" in rendered_markdown(at)


def test_auto_falls_back_to_in_process_when_api_unreachable():
    at = run_app()
    at.text_input(key="api_base_url").set_value("http://127.0.0.1:9")
    at.radio(key="backend_mode").set_value("auto")
    submit_retrieve(at)
    assert at.session_state["result"]["backend"] == "in-process"


@requires_api
def test_auto_uses_api_when_available():
    at = run_app()
    at.radio(key="backend_mode").set_value("auto")
    submit_retrieve(at)
    assert at.session_state["result"]["backend"] == "api"


def test_in_process_stats():
    at = run_app()
    at.radio(key="backend_mode").set_value("in-process")
    at.button(key="refresh_stats").click()
    at.run()
    assert not at.exception, at.exception
    assert at.session_state["stats"]["total_chunks"] > 0


def test_in_process_ask_without_key_returns_error_box_not_crash():
    at = run_app()
    at.radio(key="backend_mode").set_value("in-process")
    at.text_area(key="question").set_value(QUESTION)
    submit_btn(at).click()
    at.run()
    assert not at.exception, at.exception
    result = at.session_state["result"]
    assert result["backend"] == "in-process"
    assert result["status"] == 400
    assert "حدث خطأ" in rendered_markdown(at)
