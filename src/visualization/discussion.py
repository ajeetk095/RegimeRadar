"""Per-page discussion: an auto-updating written interpretation of the current results, and a small public forum."""
from __future__ import annotations

import time

import streamlit as st

from ..analytics.narrative import page_discussion
from ..services import forum_service as fs
from ..utils.validation import ValidationError


def figure(fig, key: str) -> None:
    """Plotly chart with its numbered caption from the shared registry."""
    from ..utils.figures import fig_caption
    st.plotly_chart(fig, width="stretch")
    st.caption(fig_caption(key))


def _forum(page_id: str) -> None:
    if not fs.enabled():
        st.info("The forum is switched off for this app.")
        return
    st.caption("Ask a question, share an observation or suggest an improvement. Posts are public to all visitors of this app, shown as plain text, "
               "and may be cleared when the app restarts. Please do not post personal data; links are not allowed.")
    with st.form(f"forum_{page_id}_form", clear_on_submit=True):
        c1, c2 = st.columns([2, 1])
        name = c1.text_input("Display name (optional)", max_chars=40, key=f"forum_{page_id}_name")
        kind = c2.selectbox("Type", fs.KINDS, key=f"forum_{page_id}_kind")
        text = st.text_area("Your message", max_chars=fs.MAX_LEN, key=f"forum_{page_id}_text", height=90)
        trap = st.text_input("Leave this empty", key=f"forum_{page_id}_trap", label_visibility="collapsed")   # honeypot for bots
        sent = st.form_submit_button("Post")
    if sent:
        try:
            fs.add_post(page_id, name, text, kind, trap, st.session_state.get("forum_last_post"))
            st.session_state["forum_last_post"] = time.time()
            st.success("Posted.")
        except ValidationError as exc:
            st.error(str(exc))
    posts = fs.list_posts(page_id)
    if not posts:
        st.caption("No posts on this page yet.")
    for p in posts:
        with st.container(border=True):
            st.caption(f"{p['kind']} · {p['name']} · {p['ts']}")
            st.text(p["text"])


def discussion_panel(page_id: str, bundle: dict | None = None, extra: dict | None = None) -> None:
    """Render before the page assistant. The written discussion is recomputed from `bundle` on every run, so it follows the data and settings."""
    st.divider()
    paras = page_discussion(page_id, bundle, extra)
    if paras:
        with st.expander("🧾 Discussion of these results (updates automatically)", expanded=True):
            for p in paras:
                st.markdown(p)
            st.caption("Generated from the current run and settings; it changes when the data, pair or rules change. Figure and table numbers match the captions on the pages.")
    with st.expander("🗣 Discussion forum for this page"):
        _forum(page_id)
