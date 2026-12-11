from dataclasses import replace
from pathlib import Path

import pytest

from src.ai import copilot
from src.ai.context_builder import build_context
from src.analytics import narrative as nv
from src.services import forum_service as fs
from src.services import model_service as ms
from src.utils.config import DEFAULT_SETTINGS, MODE_SIM
from src.utils.figures import FIGURES, fig_caption, table_caption
from src.utils.validation import ValidationError

ROOT = Path(__file__).resolve().parents[1]
PAGE_IDS = {"0_Live_Simulation": "live", "1_Strategy_Dashboard": "dash", "2_Data_and_Pair_Selection": "data", "3_Cointegration_Arbitrageur": "coint",
            "4_Regime_Detective": "regime", "5_Strategy_Critic_BDS": "bds", "6_Backtest_Lab": "backtest", "7_COVID_Post_Mortem": "postmortem",
            "8_Robustness_Lab": "robust", "9_AI_Copilot": "copilot", "10_Report_and_Methodology": "method", "11_About": "about", "12_Developer": "developer"}


def test_every_page_has_discussion_panel():
    for stem, pid in PAGE_IDS.items():
        assert f'discussion_panel("{pid}"' in (ROOT / "pages" / f"{stem}.py").read_text(), stem
    assert 'discussion_panel("home"' in (ROOT / "app.py").read_text()


def test_discussion_renders_on_page():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "pages/1_Strategy_Dashboard.py"), default_timeout=300)
    at.session_state["sel_mode"] = MODE_SIM
    at.run()
    labels = [e.label for e in at.expander]
    assert any("Discussion of these results" in l for l in labels) and any("Discussion forum" in l for l in labels)


def test_all_pages_discussion_nonempty(bundle):
    for pid in ["dash", "data", "coint", "regime", "bds", "backtest", "postmortem", "method"]:
        assert nv.page_discussion(pid, bundle), pid
    assert nv.page_discussion("home", None) == []


def test_discussion_updates_with_results(bundle):
    a = "\n".join(nv.results_discussion(bundle))
    hi = ms.run_pipeline(MODE_SIM, "2017-01-01", "2021-12-31", replace(DEFAULT_SETTINGS, cost_bps=50.0))
    b = "\n".join(nv.results_discussion(hi))
    assert a != b
    assert "Figure 8" in a and "Table 1" in a and "Table 3" in a


def test_executive_summary_is_jargon_free_and_complete(bundle):
    t = " ".join(nv.executive_summary(bundle)).lower()
    for bad in ["cointegration", "bds", "markov", "adf", "ms-ar"]:
        assert bad not in t
    for need in ["strategic patience", "market stress", "course of action", "factors", "drawdown control", "not investment advice", "synthetic"]:
        assert need in t, need


def test_student_a_states_implication(bundle):
    t = " ".join(nv.student_a(bundle))
    assert "linear cointegration model" in t and "implies" in t


def test_interview_answers_shape(bundle):
    iv = nv.interview(bundle)
    assert len(iv) == 4
    for q, who, paras in iv:
        assert 1 <= len(paras) <= 2 and "|" not in " ".join(paras)      # one or two plain paragraphs, no tables


def test_figure_registry_consistent():
    nums = [n for n, _ in FIGURES.values()]
    assert nums == sorted(set(nums))
    assert fig_caption("equity").startswith("Figure 8.") and table_caption("perf").startswith("Table 1.")


def test_recommendation_changes_with_verdict(bundle):
    import copy
    b2 = copy.copy(bundle)
    cl = dict(bundle["claims"], sharpe_improved=False, drawdown_improved=False)
    b2["claims"] = cl
    assert "do not adopt" in " ".join(nv.recommendation(b2)).lower()
    assert "candidate risk overlay" in " ".join(nv.recommendation(bundle))


def test_copilot_recommendation_question(bundle):
    ans = copilot.ask("What do you recommend we do next?", build_context(bundle), bundle=bundle)
    assert "course of action" in ans.text.lower()
    ans2 = copilot.ask("Draft my interview answers", build_context(bundle), bundle=bundle)
    assert "Student A" in ans2.text


def test_context_has_auto_findings(bundle):
    assert "auto_findings" in build_context(bundle)


# ---------------------------------------------------------------- forum
@pytest.fixture
def forum(tmp_path, monkeypatch):
    monkeypatch.setattr(fs, "CACHE_DIR", tmp_path)
    return fs


def test_forum_post_and_read(forum):
    forum.add_post("dash", "Ann", "Why is the Sharpe higher?", "Question")
    forum.add_post("coint", "Bob", "Nice half-life chart", "Comment")
    assert [p["text"] for p in forum.list_posts("dash")] == ["Why is the Sharpe higher?"]
    assert forum.list_posts("method") == []


@pytest.mark.parametrize("text,name,trap", [("see http://spam.example", "A", ""), ("buy at spam.com now", "A", ""), ("hi", "A", ""),
                                            ("a fine message here", "me@mail.com", ""), ("a fine message here", "A", "bot")])
def test_forum_rejects_bad_input(forum, text, name, trap):
    with pytest.raises(ValidationError):
        forum.add_post("dash", name, text, "Comment", trap)


def test_forum_cooldown_and_cap(forum):
    import time
    with pytest.raises(ValidationError):
        forum.add_post("dash", "A", "second quick post", "Comment", "", time.time())
    forum.path().parent.mkdir(parents=True, exist_ok=True)
    forum.path().write_text("\n".join('{"page":"dash","name":"x","kind":"Comment","text":"hello world","ts":"t"}' for _ in range(fs.MAX_POSTS)) + "\n")
    forum.add_post("dash", "A", "one more after the cap", "Comment")
    assert len(forum._read()) == fs.MAX_POSTS


def test_forum_corrupt_file_tolerated(forum):
    forum.path().parent.mkdir(parents=True, exist_ok=True)
    forum.path().write_text("not json\n{broken\n")
    assert forum.list_posts("dash") == []


def test_forum_html_is_not_interpreted(forum):
    forum.add_post("dash", "A", "<script>alert(1)</script> hello there", "Comment")
    assert forum.list_posts("dash")[0]["text"].startswith("<script>")      # stored verbatim, rendered with st.text (plain)
    assert "st.text(p[\"text\"])" in (ROOT / "src/visualization/discussion.py").read_text()


def test_forum_post_via_ui(forum):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "pages/2_Data_and_Pair_Selection.py"), default_timeout=300)
    at.session_state["sel_mode"] = MODE_SIM
    at.run()
    at.text_area(key="forum_data_text").set_value("Is the data adjusted for dividends?")
    [b for b in at.button if b.label == "Post"][0].click().run()
    assert not at.exception
    assert any("Posted" in s.value for s in at.success)
    assert forum.list_posts("data")[0]["text"].startswith("Is the data")
