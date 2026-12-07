import streamlit as st
from ui_theme import apply_app_theme

st.set_page_config(
    page_title="Adaptive Tutor AI",
    page_icon=":material/school:",
    layout="wide",
)

apply_app_theme()

page = st.navigation(
    [
        st.Page("app_pages/student.py", title="Student dashboard", icon=":material/school:", default=True),
        st.Page("app_pages/teacher.py", title="Teacher dashboard", icon=":material/rate_review:"),
        st.Page("app_pages/dataset_lab.py", title="Dataset lab", icon=":material/analytics:"),
    ],
    position="sidebar",
)
page.run()
