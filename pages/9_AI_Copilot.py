import streamlit as st

from src.ai.context_builder import build_context, to_json
from src.ai.copilot import ask
from src.ai.llm_client import load_config, test_connection
from src.ai.prompts import STYLE_HINTS
from src.utils.config import get_secret
from src.utils.validation import ValidationError
from src.visualization.dashboards import start_page
from src.visualization.profile import profile_footer
from src.visualization.discussion import discussion_panel

sel, b = start_page("AI Copilot", "🤖", "copilot")
st.caption("An interpretation layer over the computed outputs. It receives a validated JSON snapshot and tags statements as [Data], [Model] or "
           "[Interpretation]. The quantitative engine works without it.")
cfg = load_config()
c = st.columns([1, 1, 1.3])
c[0].markdown(f"**LLM status:** {'🟢 configured' if cfg.configured else '⚪ not configured, rule-based fallback'}")
c[1].markdown(f"**Model:** `{cfg.model if cfg.configured else 'n/a'}`")
style = c[2].selectbox("Answer style", list(STYLE_HINTS))
if str(get_secret("SHOW_DIAGNOSTICS", "")).lower() in ("1", "true", "yes"):
    with st.expander("🔧 Owner diagnostics (enabled by SHOW_DIAGNOSTICS)"):
        st.write({"key found": cfg.configured, "base_url": cfg.base_url, "model": cfg.model})
        if st.button("Test LLM connection (tiny request)"):
            ok, msg = test_connection(cfg)
            (st.success if ok else st.error)(msg)

ctx = build_context(b)
with st.expander("Context sent to the AI (validated outputs)"):
    st.code(to_json(ctx), language="json")

examples = ["Did the hypothesis hold?", "Summarise the results", "Is the pair cointegrated?", "What do the two regimes look like?",
            "What did the BDS test find?", "What happened in March 2020?", "What are the limitations?",
            "What do you recommend we do next?", "What should a portfolio manager do with this result?", "Draft my interview answers"]
st.markdown("**Try a question:**")
ec = st.columns(3)
for i, q in enumerate(examples):
    if ec[i % 3].button(q, key=f"ex{i}", width="stretch"):
        st.session_state["pending_q"] = q
st.session_state.setdefault("chat", [])
for m in st.session_state["chat"]:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("meta"):
            st.caption(m["meta"])
q = st.chat_input("Ask about the results…") or st.session_state.pop("pending_q", None)
if q:
    st.session_state["chat"].append({"role": "user", "content": q})
    with st.chat_message("user"):
        st.markdown(q)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Thinking…"):
                ans = ask(q, ctx, style, st.session_state["chat"][:-1], b)
            if ans.warning:
                st.info(ans.warning)
            st.markdown(ans.text)
            meta = f"Source: {ans.source} · AI-generated interpretation; verify against the pages."
            st.caption(meta)
            st.session_state["chat"].append({"role": "assistant", "content": ans.text, "meta": meta})
        except ValidationError as exc:
            st.error(str(exc))
if st.session_state["chat"] and st.button("Clear conversation"):
    st.session_state["chat"] = []
    st.rerun()
st.caption("Not investment advice. The AI has not verified any market fact; all numbers come from the context above.")
discussion_panel("copilot", b)
profile_footer()
