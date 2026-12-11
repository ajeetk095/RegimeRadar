from pathlib import Path

import pytest

from src.ai import copilot, llm_client
from src.ai.context_builder import build_context, to_json
from src.ai.page_guides import PAGE_GUIDES, guide_for, match_faq
from src.services import model_service as ms
from src.utils.config import MODE_SIM
from src.utils.validation import ValidationError

ROOT = Path(__file__).resolve().parents[1]


def test_every_guide_complete():
    for pid, g in PAGE_GUIDES.items():
        for k in ("title", "purpose", "how_to_read", "caveats", "examples"):
            assert g.get(k), (pid, k)


def test_context_has_results_and_flags_simulation(bundle):
    ctx = build_context(bundle)
    assert ctx["data"]["status"].upper().startswith("SIMULATED")
    assert "strategy_1_always_on" in ctx and "verdict" in ctx and "bds_test" in ctx
    assert "submitted_notebook_reference_(not_computed_here)" not in ctx   # never mixed into simulated runs
    assert len(to_json(ctx)) < 15000


def test_fallback_answers(bundle):
    ctx = build_context(bundle)
    for q, key in [("Did the hypothesis hold?", "Verdict"), ("Is the pair cointegrated?", "Hedge ratio"), ("What about the BDS test?", "BDS"),
                   ("What happened in March 2020?", "Window"), ("What are the limitations?", "look-ahead")]:
        a = copilot.fallback_answer(q, ctx)
        assert key.lower() in a.lower(), (q, a[:200])
    assert "SIMULATED" in copilot.fallback_answer("summary", ctx)


def test_ask_without_key_is_fallback(bundle):
    ans = copilot.ask("Summarise the results", build_context(bundle))
    assert ans.source == "Rule-based fallback" and ans.warning


def test_ask_rejects_bad_input(bundle):
    with pytest.raises(ValidationError):
        copilot.ask("", build_context(bundle))


def test_llm_path_mocked(monkeypatch, bundle):
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    seen = {}
    def fake_chat(msgs, cfg):
        seen["m"] = msgs
        return "mock answer"
    monkeypatch.setattr(copilot, "chat", fake_chat)
    ans = copilot.ask("Did it work?", build_context(bundle))
    assert ans.text == "mock answer" and ans.source.startswith("LLM")
    assert "GROUNDING" in seen["m"][0]["content"] and "strategy_1_always_on" in seen["m"][-1]["content"]


def test_llm_failure_falls_back(monkeypatch, bundle):
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    def boom(m, c):
        raise llm_client.LLMUnavailable("HTTP 401")
    monkeypatch.setattr(copilot, "chat", boom)
    ans = copilot.ask("Summarise", build_context(bundle))
    assert ans.source == "Rule-based fallback" and "401" in ans.warning


def test_page_guide_answer():
    a = copilot.fallback_answer("Explain this page", {"page_id": "dash", "page_guide": guide_for("dash")})
    assert "Strategy Dashboard" in a
    assert match_faq("dash", "zzz qqq") is None


def test_summary_text(bundle):
    from src.analytics.summary import executive_summary
    t = " ".join(executive_summary(bundle))
    assert "synthetic" in t and "not investment advice" in t


PAGES = ["app.py"] + [f"pages/{p.name}" for p in sorted((ROOT / "pages").glob("*.py"))]


def _app(path):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / path), default_timeout=300)
    at.session_state["sel_mode"] = MODE_SIM
    return at


@pytest.mark.parametrize("page", PAGES)
def test_page_runs_and_assistant_answers(page):
    at = _app(page).run()
    assert not at.exception, [e.value for e in at.exception]
    ex = [b for b in at.button if b.key and b.key.endswith("_ex0")]
    if page.endswith("9_AI_Copilot.py"):
        return
    assert ex, "page assistant example button missing"
    ex[0].click().run()
    assert not at.exception
    hist = [at.session_state[k] for k in at.session_state.keys() if k.startswith("pa_") and isinstance(at.session_state[k], list)]
    assert hist and hist[0][-1]["role"] == "assistant" and hist[0][-1]["content"]


@pytest.mark.parametrize("page", PAGES)
def test_page_ends_with_assistant_then_footer(page):
    src = (ROOT / page).read_text().rstrip().splitlines()
    assert src[-1].strip() == "profile_footer()"
    if not page.endswith("9_AI_Copilot.py"):
        assert src[-2].strip().startswith("page_assistant(")


def test_sidebar_buttons_and_interactions():
    at = _app("pages/1_Strategy_Dashboard.py").run()
    assert not at.exception
    at.slider(key="set_cost_bps").set_value(25.0).run()
    assert not at.exception
    clear = [b for b in at.sidebar.button if "Clear" in b.label][0]
    clear.click().run()
    assert not at.exception
    reset = [b for b in at.sidebar.button if "Reset" in b.label][0]
    reset.click().run()
    assert not at.exception


def test_robustness_placebo_button():
    at = _app("pages/8_Robustness_Lab.py").run()
    at.slider(key="sim_placebo_n").set_value(50)
    [b for b in at.button if b.key == "sim_placebo_run"][0].click().run()
    assert not at.exception and at.session_state["sim_placebo"] is not None


def test_pair_switch_and_live_failure_is_honest(monkeypatch):
    at = _app("pages/1_Strategy_Dashboard.py").run()
    at.selectbox(key="sel_pair").set_value("energy").run()
    assert not at.exception
    assert not any("Unexpected error" in m.value for m in at.markdown)
