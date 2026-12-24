"""The web page. Run by Streamlit Cloud."""
import streamlit as st

from research_agent import run_research

st.set_page_config(page_title="AI Research Agent", page_icon="🔎")
st.title("🔎 AI Research Agent")
st.write("Type a topic. The agent searches the web and writes a report.")


def get_api_key() -> str:
    """Read the key from Streamlit secrets, else ask in the sidebar."""
    try:
        return st.secrets["GROQ_API_KEY"]
    except (KeyError, FileNotFoundError):
        return st.sidebar.text_input("Groq API key", type="password")


api_key = get_api_key()

with st.form("research_form"):
    topic = st.text_input("Research topic", placeholder="e.g. Solar energy in Pakistan")
    submitted = st.form_submit_button("Write report", type="primary")

if submitted:
    if not api_key:
        st.error("Add your Groq API key in the app's Secrets or in the sidebar.")
    elif not topic.strip():
        st.warning("Enter a topic first.")
    else:
        try:
            with st.spinner("Researching... this can take a minute or two."):
                report, sources = run_research(topic.strip(), api_key)
            # Save it, so the report stays after clicking Download
            st.session_state.result = (report, sources)
        except Exception as error:
            st.session_state.pop("result", None)
            if "rate" in str(error).lower() and "limit" in str(error).lower():
                st.error("Groq's free limit was reached. Wait a minute and try again.")
            else:
                st.error(f"Something went wrong: {error}")

if "result" in st.session_state:
    report, sources = st.session_state.result
    if sources:
        links = "\n".join(f"- [{title}]({url})" for url, title in sources)
        report = f"{report}\n\n## Sources searched\n{links}"
    else:
        st.warning("No web results were found, so treat this report with caution.")
    st.markdown(report)
    st.download_button("Download report", report, "report.md", "text/markdown")
