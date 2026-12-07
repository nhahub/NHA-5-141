"""Shared visual language for the Streamlit demo pages."""

from html import escape

import streamlit as st


def apply_app_theme():
    """Apply lightweight layout and component polish without changing workflow behavior."""
    st.markdown(
        """
        <style>
        .stApp { background: #f7f9f8; }
        [data-testid="stAppViewContainer"] > .main .block-container {
            max-width: 1380px; padding-top: 2rem; padding-bottom: 3rem;
        }
        [data-testid="stSidebar"] { background: #edf3f2; border-right: 1px solid #d5e1df; }
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color: #42575b; }
        h1, h2, h3 { color: #183c3d; letter-spacing: -0.025em; }
        h1 { font-size: 2.25rem; font-weight: 720; }
        h2, h3 { font-weight: 650; }
        .tutor-eyebrow {
            margin: 0 0 .35rem; color: #176b68; font-size: .74rem;
            font-weight: 700; letter-spacing: .12em; text-transform: uppercase;
        }
        .tutor-page-description { max-width: 850px; margin-top: -.55rem; color: #52676b; font-size: 1.02rem; }
        [data-testid="stMetric"] {
            border: 1px solid #d5e1df; border-radius: 12px; background: #ffffff;
            padding: .9rem 1rem;
        }
        [data-testid="stForm"], [data-testid="stVerticalBlockBorderWrapper"] {
            border-color: #d5e1df !important; border-radius: 12px;
        }
        [data-testid="stButton"] button, [data-testid="stFormSubmitButton"] button {
            border-radius: 8px; font-weight: 650; min-height: 2.65rem;
        }
        [data-testid="stTextArea"] textarea, [data-testid="stTextInput"] input,
        [data-testid="stSelectbox"] [role="combobox"] { border-radius: 8px; }
        [data-testid="stAlert"] { border-radius: 10px; }
        [data-testid="stDataFrame"] { border: 1px solid #d5e1df; border-radius: 10px; overflow: hidden; }
        @media (max-width: 760px) {
            [data-testid="stAppViewContainer"] > .main .block-container { padding: 1.15rem 1rem 2rem; }
            h1 { font-size: 1.8rem; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title: str, description: str, eyebrow: str):
    """Render the consistent title treatment used by the three top-level pages."""
    st.markdown(f'<p class="tutor-eyebrow">{escape(eyebrow)}</p>', unsafe_allow_html=True)
    st.title(title)
    st.markdown(
        f'<p class="tutor-page-description">{escape(description)}</p>',
        unsafe_allow_html=True,
    )
