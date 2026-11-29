from pathlib import Path
from resume_ranker import (
    download_nltk_data,
    load_resume_text,
    rank_candidates,
    save_ranking_csv,
)

BASE_DIR = Path(__file__).resolve().parent
SEARCH_ROOTS = [BASE_DIR, BASE_DIR.parent, BASE_DIR.parent.parent]
download_nltk_data()

# Find sample_jd.txt across nearby folders
jd_path = None
for root in SEARCH_ROOTS:
    candidate = root / "sample_jd.txt"
    if candidate.exists():
        jd_path = candidate
        break

if jd_path is None:
    raise FileNotFoundError("Could not find sample_jd.txt. Create it next to demo.py or resume_ranker.py.")

jd_text = jd_path.read_text(encoding="utf-8")

# Add your exact resume folder name(s) here
folder_names = ["Resumes to check", "Resume", "resumes", "sample_resumes", "sample_resume"]
resume_folder = None
for root in SEARCH_ROOTS:
    for name in folder_names:
        candidate = root / name
        if candidate.is_dir():
            resume_folder = candidate
            break
    if resume_folder is not None:
        break

if resume_folder is None:
    raise FileNotFoundError(
        f"No resume folder found in {[str(r) for r in SEARCH_ROOTS]}. "
        f"Create one of {folder_names} and put your PDF/TXT resumes inside."
    )

allowed_exts = {".pdf", ".txt"}
resume_files = sorted(
    [p for p in resume_folder.iterdir() if p.is_file() and p.suffix.lower() in allowed_exts]
)

resumes = []
for path in resume_files:
    extracted_text = load_resume_text(str(path))
    print(f"Loaded {path.name} ({len(extracted_text)} chars)")
    resumes.append((path.name, extracted_text))

ranked_df = rank_candidates(jd_text, resumes)
print("\nRanking Output:")
print(ranked_df[["Rank", "Candidate", "Match Score (%)", "Matched Skills"]].to_string(index=False))

save_ranking_csv(ranked_df, str(BASE_DIR / "candidate_rankings.csv"))
print("\nSaved candidate_rankings.csv successfully.")