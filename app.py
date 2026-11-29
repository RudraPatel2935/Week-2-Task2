import tempfile
from pathlib import Path

import streamlit as st

from resume_ranker import (
    download_nltk_data,
    load_resume_text,
    rank_candidates,
    save_ranking_csv,
)

st.set_page_config(page_title="AI Resume Parser & Candidate Ranker", layout="wide")


@st.cache_resource
def init_nltk() -> None:
    # Download required NLTK resources once per session
    download_nltk_data()


init_nltk()

st.title("AI Resume Parser & Candidate Ranker")
st.caption("Rank resumes against a job description using TF-IDF cosine similarity and skill extraction.")

default_jd_path = Path(__file__).resolve().parent / "sample_jd.txt"
default_jd = default_jd_path.read_text(encoding="utf-8") if default_jd_path.exists() else ""

jd_text = st.text_area("Job Description", value=default_jd, height=180)

uploaded_files = st.file_uploader(
    "Upload Resumes (.pdf or .txt)",
    type=["pdf", "txt"],
    accept_multiple_files=True,
)

if st.button("Rank Candidates", type="primary"):
    if not jd_text.strip():
        st.warning("Please enter or paste a job description first.")
    elif not uploaded_files:
        st.warning("Please upload at least one .pdf or .txt resume.")
    else:
        resumes: list[tuple[str, str]] = []

        for uploaded in uploaded_files:
            suffix = Path(uploaded.name).suffix.lower()
            # Write to a temp file so load_resume_text works reliably for PDFs and text files
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(uploaded.getvalue())
                tmp_path = Path(tmp.name)

            try:
                extracted_text = load_resume_text(str(tmp_path))
            finally:
                if tmp_path.exists():
                    tmp_path.unlink()

            if not extracted_text.strip():
                st.warning(f"No readable text extracted from '{uploaded.name}'.")

            resumes.append((uploaded.name, extracted_text))

        ranked_df = rank_candidates(jd_text, resumes)

        st.subheader("Ranked Candidates")
        display_cols = [
            col
            for col in ["Rank", "Candidate", "Match Score (%)", "Matched Skills"]
            if col in ranked_df.columns
        ]
        st.dataframe(ranked_df[display_cols], use_container_width=True, hide_index=True)

        csv_bytes = ranked_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Rankings CSV",
            data=csv_bytes,
            file_name="candidate_rankings.csv",
            mime="text/csv",
        )

        # Also save alongside app.py for project deliverables
        save_ranking_csv(ranked_df, str(Path(__file__).resolve().parent / "candidate_rankings.csv"))

        st.subheader("Candidate Summary Report")
        for _, row in ranked_df.iterrows():
            title = f"Rank #{row.get('Rank', '')} — {row.get('Candidate', 'Candidate')} ({row.get('Match Score (%)', 0)}%)"
            with st.expander(title, expanded=True):
                report_text = row.get("Summary Report")
                if report_text:
                    st.write(report_text)
                else:
                    st.write(f"**Matched Skills:** {row.get('Matched Skills', 'None detected')}")