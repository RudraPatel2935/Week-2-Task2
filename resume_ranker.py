import os
import re
from typing import Dict, List, Optional, Tuple

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
import pandas as pd
import pdfplumber
from PyPDF2 import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DEFAULT_SKILL_KEYWORDS: List[str] = [
    "python",
    "java",
    "c++",
    "sql",
    "postgresql",
    "sqlite",
    "mysql",
    "machine learning",
    "deep learning",
    "nlp",
    "rag",
    "llm",
    "scikit-learn",
    "tensorflow",
    "keras",
    "pytorch",
    "langchain",
    "langgraph",
    "pandas",
    "numpy",
    "streamlit",
    "flask",
    "fastapi",
    "git",
    "docker",
    "aws",
    "excel",
    "data entry",
]

HEADING_MAP: Dict[str, str] = {
    "skills": "skills",
    "technical skills": "skills",
    "core skills": "skills",
    "education": "education",
    "academic background": "education",
    "experience": "experience",
    "work experience": "experience",
    "internship": "experience",
    "internships": "experience",
    "projects": "experience",
}


def download_nltk_data() -> None:
    # Download required NLTK resources quietly if missing
    for pkg in ["punkt", "punkt_tab", "stopwords", "wordnet", "omw-1.4"]:
        nltk.download(pkg, quiet=True)


def extract_text_from_pdf(file_path: str) -> str:
    # Extract text with pdfplumber first, then fall back to PyPDF2
    plumber_parts: List[str] = []
    try:
        with pdfplumber.open(file_path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    plumber_parts.append(page_text)
    except Exception:
        pass

    combined = "\n".join(plumber_parts).strip()
    if combined:
        return combined

    pypdf_parts: List[str] = []
    try:
        reader = PdfReader(file_path)
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                pypdf_parts.append(page_text)
    except Exception:
        pass

    return "\n".join(pypdf_parts).strip()


def load_resume_text(file_path: str, raw_text: Optional[str] = None) -> str:
    # Return provided text directly or read from a .pdf / text file
    if raw_text is not None:
        return raw_text.strip()

    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".pdf":
        return extract_text_from_pdf(file_path)

    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read().strip()


def preprocess_text(text: str) -> str:
    # Lowercase, tokenize, strip noise, remove stop words, and lemmatize tokens
    stop_words = set(stopwords.words("english"))
    lemmatizer = WordNetLemmatizer()

    tokens = word_tokenize(text.lower())
    cleaned_tokens: List[str] = []

    for tok in tokens:
        # Preserve characters used in technical names such as c++, c#, or node.js
        norm = re.sub(r"[^a-z0-9+#.]", "", tok).strip(".")
        if len(norm) > 1 and norm not in stop_words:
            cleaned_tokens.append(lemmatizer.lemmatize(norm))

    return " ".join(cleaned_tokens)


def extract_candidate_name(raw_text: str, fallback_name: str) -> str:
    # Use the first short non-numeric line as a simple name fallback
    for line in raw_text.splitlines():
        clean = line.strip()
        if clean and len(clean.split()) <= 5 and not any(ch.isdigit() for ch in clean):
            return clean
    return fallback_name


def extract_sections(raw_text: str) -> Dict[str, str]:
    # Group resume lines under common section buckets
    sections: Dict[str, str] = {
        "header": "",
        "skills": "",
        "education": "",
        "experience": "",
        "other": "",
    }
    current_section = "header"

    for line in raw_text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue

        normalized_heading = re.sub(r"[:\-]+$", "", stripped.lower()).strip()
        if normalized_heading in HEADING_MAP:
            current_section = HEADING_MAP[normalized_heading]
            continue

        sections[current_section] += stripped + "\n"

    return {section: content.strip() for section, content in sections.items()}


def extract_skills(text: str, skill_keywords: Optional[List[str]] = None) -> List[str]:
    # Match multi-word and single-word skill keywords using word boundaries
    keywords = skill_keywords if skill_keywords is not None else DEFAULT_SKILL_KEYWORDS
    padded_text = f" {text.lower()} "
    matched: List[str] = []

    for skill in keywords:
        clean_skill = skill.strip().lower()
        if not clean_skill:
            continue
        pattern = r"(?<!\w)" + re.escape(clean_skill) + r"(?!\w)"
        if re.search(pattern, padded_text):
            matched.append(clean_skill)

    return sorted(set(matched))


def rank_candidates(
    job_description: str,
    resumes: List[Tuple[str, str]],
    skill_keywords: Optional[List[str]] = None,
) -> pd.DataFrame:
    # Rank resumes against the job description using TF-IDF unigrams/bigrams and cosine similarity
    columns = [
        "Rank",
        "Candidate",
        "Source",
        "Match Score (%)",
        "Matched Skills",
        "Summary Report",
    ]
    if not resumes:
        return pd.DataFrame(columns=columns)

    processed_jd = preprocess_text(job_description)
    candidate_records = []

    for source_name, raw_text in resumes:
        name = extract_candidate_name(raw_text, source_name)
        sections = extract_sections(raw_text)
        skills_search_pool = "\n".join(
            [sections["skills"], sections["experience"], raw_text]
        )
        matched_skills = extract_skills(skills_search_pool, skill_keywords)
        processed_resume = preprocess_text(raw_text)

        candidate_records.append(
            {
                "name": name,
                "source": source_name,
                "processed_text": processed_resume,
                "skills": matched_skills,
                "education": sections["education"] or "Not explicitly specified",
                "experience": sections["experience"] or "Not explicitly specified",
            }
        )

    corpus = [processed_jd] + [rec["processed_text"] for rec in candidate_records]
    vectorizer = TfidfVectorizer(ngram_range=(1, 2))
    tfidf_matrix = vectorizer.fit_transform(corpus)

    jd_vector = tfidf_matrix[0:1]
    resume_vectors = tfidf_matrix[1:]
    similarity_scores = cosine_similarity(jd_vector, resume_vectors).flatten()

    rows = []
    for idx, rec in enumerate(candidate_records):
        score_pct = round(float(similarity_scores[idx]) * 100, 2)
        skills_display = ", ".join(rec["skills"]) if rec["skills"] else "None detected"
        edu_summary = " ".join(rec["education"].split())[:120]
        exp_summary = " ".join(rec["experience"].split())[:150]

        summary_report = (
            f"{rec['name']} achieved a {score_pct}% match score. "
            f"Matched skills: {skills_display}. "
            f"Education: {edu_summary}. "
            f"Experience: {exp_summary}."
        )

        rows.append(
            {
                "Candidate": rec["name"],
                "Source": rec["source"],
                "Match Score (%)": score_pct,
                "Matched Skills": skills_display,
                "Summary Report": summary_report,
            }
        )

    ranked_df = (
        pd.DataFrame(rows)
        .sort_values(by="Match Score (%)", ascending=False)
        .reset_index(drop=True)
    )
    ranked_df.insert(0, "Rank", ranked_df.index + 1)
    return ranked_df


def save_ranking_csv(df: pd.DataFrame, output_path: str = "candidate_rankings.csv") -> str:
    # Export candidate rankings and summary reports to CSV
    df.to_csv(output_path, index=False)
    return output_path