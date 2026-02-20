import datetime as dt
import os
import re
from collections import Counter
from typing import Any, Dict, List, Tuple
from urllib.parse import urlparse

from rag.ingest import ingest_files as ingest_uploaded_files

try:
    import requests
except ImportError:
    requests = None


SKILL_KEYWORDS: Dict[str, List[str]] = {
    "python": ["python", "pandas", "numpy", "flask", "django", "fastapi", "streamlit"],
    "sql": ["sql", "mysql", "postgresql", "sqlite", "mongodb"],
    "javascript": ["javascript", "typescript", "node", "express", "react", "next.js", "nextjs"],
    "java": ["java", "spring", "spring boot", "hibernate"],
    "ml_ai": ["machine learning", "deep learning", "nlp", "llm", "rag", "tensorflow", "pytorch"],
    "cloud_devops": ["aws", "azure", "gcp", "docker", "kubernetes", "ci/cd", "jenkins", "github actions"],
    "dsa": ["data structures", "algorithms", "complexity", "dynamic programming", "graphs", "trees"],
    "testing": ["pytest", "unit test", "integration test", "jest", "testing"],
    "system_design": ["system design", "scalability", "load balancer", "caching", "microservices"],
}

CANONICAL_SKILL_NAMES: Dict[str, str] = {
    "python": "Python",
    "sql": "SQL",
    "javascript": "JavaScript/TypeScript",
    "java": "Java",
    "ml_ai": "ML/AI",
    "cloud_devops": "Cloud/DevOps",
    "dsa": "DSA",
    "testing": "Testing",
    "system_design": "System Design",
}

DEFAULT_GAP_TARGETS = {"Python", "SQL", "Testing", "System Design", "DSA"}


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def extract_skills(text: str) -> List[str]:
    normalized = _normalize_text(text)
    found: List[str] = []
    for family, keywords in SKILL_KEYWORDS.items():
        if any(k in normalized for k in keywords):
            found.append(CANONICAL_SKILL_NAMES[family])
    return sorted(found)


def _structure_score(text: str) -> float:
    headings = ["summary", "experience", "project", "education", "skills", "certification"]
    normalized = _normalize_text(text)
    hits = sum(1 for h in headings if h in normalized)
    return min(15.0, round((hits / len(headings)) * 15, 2))


def _impact_score(text: str) -> float:
    normalized = _normalize_text(text)
    quantified_hits = len(re.findall(r"\b\d+%|\b\d+\+|\bincreased\b|\breduced\b|\bimproved\b", normalized))
    return min(20.0, float(quantified_hits * 2.5))


def _keyword_score(skills: List[str]) -> float:
    return min(30.0, float(len(skills) * 4.5))


def _relevance_score(text: str) -> float:
    normalized = _normalize_text(text)
    role_terms = [
        "developer",
        "software engineer",
        "backend",
        "frontend",
        "full stack",
        "data engineer",
        "machine learning",
    ]
    hits = sum(1 for term in role_terms if term in normalized)
    return min(20.0, float(hits * 4.0))


def _clarity_score(text: str) -> float:
    words = len((text or "").split())
    if words < 100:
        return 6.0
    if words < 250:
        return 10.0
    if words < 900:
        return 15.0
    return 11.0


def compute_ats_score(resume_text: str, extracted_skills: List[str]) -> Dict[str, Any]:
    components = {
        "keyword_match": round(_keyword_score(extracted_skills), 2),
        "structure": round(_structure_score(resume_text), 2),
        "impact": round(_impact_score(resume_text), 2),
        "relevance": round(_relevance_score(resume_text), 2),
        "clarity": round(_clarity_score(resume_text), 2),
    }
    total = round(sum(components.values()), 2)
    return {
        "score": min(100.0, total),
        "components": components,
        "grade": "Strong" if total >= 75 else "Moderate" if total >= 55 else "Needs Work",
    }


def extract_resume_text(uploaded_file) -> str:
    chunks, _, _ = ingest_uploaded_files([uploaded_file])
    text = "\n".join([c.text for c in chunks if c.text]).strip()
    return text


def analyze_resume(uploaded_file) -> Dict[str, Any]:
    resume_text = extract_resume_text(uploaded_file)
    skills = extract_skills(resume_text)
    ats = compute_ats_score(resume_text, skills)
    missing_core = sorted(DEFAULT_GAP_TARGETS - set(skills))
    return {
        "resume_text": resume_text,
        "skills": skills,
        "ats_score": ats["score"],
        "ats_grade": ats["grade"],
        "ats_components": ats["components"],
        "skill_gaps": missing_core,
        "word_count": len(resume_text.split()),
    }


def parse_github_username(github_url: str) -> str:
    raw = (github_url or "").strip()
    if not raw:
        return ""
    if raw.startswith("@"):
        return raw[1:]
    if "/" not in raw and "github.com" not in raw:
        return raw

    if "://" not in raw:
        raw = f"https://{raw}"
    parsed = urlparse(raw)
    if "github.com" not in parsed.netloc.lower():
        return ""
    parts = [p for p in parsed.path.split("/") if p]
    if not parts:
        return ""
    return parts[0]


def _safe_iso_days_ago(iso_ts: str) -> int:
    if not iso_ts:
        return 9999
    try:
        stamp = dt.datetime.fromisoformat(iso_ts.replace("Z", "+00:00"))
        now = dt.datetime.now(dt.timezone.utc)
        return max(0, (now - stamp).days)
    except Exception:
        return 9999


def _github_score_from_repos(repos: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not repos:
        return {
            "score": 20.0,
            "components": {"activity": 5.0, "quality": 5.0, "impact": 5.0, "readability": 5.0},
        }

    activity = 0.0
    quality = 0.0
    impact = 0.0
    readability = 0.0
    for repo in repos:
        days = _safe_iso_days_ago(repo.get("updated_at", ""))
        if days <= 90:
            activity += 2.5
        elif days <= 365:
            activity += 1.2

        stars = float(repo.get("stargazers_count", 0) or 0)
        forks = float(repo.get("forks_count", 0) or 0)
        impact += min(2.5, (stars * 0.12) + (forks * 0.18))

        has_desc = 1.0 if (repo.get("description") or "").strip() else 0.0
        has_homepage = 1.0 if (repo.get("homepage") or "").strip() else 0.0
        readability += has_desc + has_homepage

        has_topics = 1.0 if repo.get("topics") else 0.0
        size = float(repo.get("size", 0) or 0)
        non_toy = 1.0 if size >= 50 else 0.3
        quality += has_topics + non_toy

    count = max(1, len(repos))
    components = {
        "activity": min(25.0, round((activity / count) * 10, 2)),
        "quality": min(25.0, round((quality / count) * 10, 2)),
        "impact": min(25.0, round((impact / count) * 10, 2)),
        "readability": min(25.0, round((readability / count) * 10, 2)),
    }
    return {"score": min(100.0, round(sum(components.values()), 2)), "components": components}


def analyze_github(github_url: str, max_repos: int = 8) -> Dict[str, Any]:
    username = parse_github_username(github_url)
    if not username:
        return {"ok": False, "error": "Invalid GitHub URL or username.", "score": 0.0}
    if requests is None:
        return {"ok": False, "error": "requests package not available.", "score": 0.0, "username": username}

    headers = {"Accept": "application/vnd.github+json"}
    gh_token = os.getenv("GITHUB_TOKEN", "").strip()
    if gh_token:
        headers["Authorization"] = f"Bearer {gh_token}"
    user_url = f"https://api.github.com/users/{username}"
    repos_url = f"https://api.github.com/users/{username}/repos?per_page={max_repos}&sort=updated"

    try:
        u_resp = requests.get(user_url, headers=headers, timeout=20)
        r_resp = requests.get(repos_url, headers=headers, timeout=20)
        if u_resp.status_code >= 400:
            return {
                "ok": False,
                "error": f"GitHub user lookup failed ({u_resp.status_code}).",
                "score": 0.0,
                "username": username,
            }
        user = u_resp.json()
        repos = r_resp.json() if r_resp.status_code < 400 else []
    except Exception as exc:
        return {"ok": False, "error": f"GitHub API error: {exc}", "score": 0.0, "username": username}

    repos = [r for r in repos if not r.get("fork")]
    repos = repos[:max_repos]
    language_counter: Counter[str] = Counter()
    top_projects = []
    stars = 0
    for repo in repos:
        lang = (repo.get("language") or "").strip()
        if lang:
            language_counter[lang] += 1
        stars += int(repo.get("stargazers_count", 0) or 0)
        top_projects.append(
            {
                "name": repo.get("name"),
                "language": lang or "Unknown",
                "stars": int(repo.get("stargazers_count", 0) or 0),
                "updated_at": repo.get("updated_at"),
                "url": repo.get("html_url"),
            }
        )

    score_data = _github_score_from_repos(repos)
    return {
        "ok": True,
        "username": username,
        "profile_url": user.get("html_url", f"https://github.com/{username}"),
        "public_repos": int(user.get("public_repos", 0) or 0),
        "followers": int(user.get("followers", 0) or 0),
        "repos_analyzed": len(repos),
        "top_languages": [name for name, _ in language_counter.most_common(5)],
        "top_projects": top_projects[:5],
        "total_stars_analyzed": stars,
        "score": score_data["score"],
        "score_components": score_data["components"],
    }


def map_github_stack_to_skills(top_languages: List[str]) -> List[str]:
    mapper = {
        "python": "Python",
        "javascript": "JavaScript/TypeScript",
        "typescript": "JavaScript/TypeScript",
        "java": "Java",
        "jupyter notebook": "ML/AI",
        "c++": "DSA",
        "c": "DSA",
        "go": "System Design",
    }
    out = set()
    for lang in top_languages:
        mapped = mapper.get((lang or "").strip().lower())
        if mapped:
            out.add(mapped)
    return sorted(out)


def consistency_check(resume_skills: List[str], github_languages: List[str]) -> Dict[str, Any]:
    github_skills = map_github_stack_to_skills(github_languages)
    resume_set = set(resume_skills)
    github_set = set(github_skills)
    common = sorted(resume_set & github_set)
    resume_only = sorted(resume_set - github_set)
    github_only = sorted(github_set - resume_set)

    raw = 50.0 + (len(common) * 10.0) - (len(resume_only) * 4.0)
    score = max(0.0, min(100.0, raw))
    status = "Strong" if score >= 70 else "Moderate" if score >= 45 else "Weak"
    return {
        "score": round(score, 2),
        "status": status,
        "overlap_skills": common,
        "resume_only_skills": resume_only,
        "github_only_skills": github_only,
    }


def generate_interview_questions(
    resume_skills: List[str],
    github_projects: List[Dict[str, Any]],
    skill_gaps: List[str],
    total_questions: int = 5,
) -> List[Dict[str, str]]:
    questions: List[Dict[str, str]] = []

    for skill in resume_skills[:2]:
        questions.append(
            {
                "type": "resume_skill",
                "question": f"From your resume, explain one real project where you used {skill}. What tradeoff did you make?",
                "focus": skill,
            }
        )

    for project in github_projects[:1]:
        pname = project.get("name", "your recent repository")
        lang = project.get("language", "your chosen stack")
        questions.append(
            {
                "type": "github_project",
                "question": f"In {pname}, how did you structure the codebase and why did you choose {lang}?",
                "focus": pname,
            }
        )

    for gap in skill_gaps[:1]:
        questions.append(
            {
                "type": "skill_gap",
                "question": f"You marked {gap} as an improvement area. How would you improve it in the next 30 days?",
                "focus": gap,
            }
        )

    questions.append(
        {
            "type": "dsa",
            "question": "How would you optimize an API endpoint that is timing out on large datasets?",
            "focus": "DSA",
        }
    )
    questions.append(
        {
            "type": "system_design",
            "question": "Design a scalable resume analysis service for 10k users/day. What components would you include?",
            "focus": "System Design",
        }
    )

    return questions[: max(1, total_questions)]


def _overlap_ratio(question: str, answer: str) -> float:
    q_terms = set(re.findall(r"[a-zA-Z]{3,}", question.lower()))
    a_terms = set(re.findall(r"[a-zA-Z]{3,}", answer.lower()))
    if not q_terms:
        return 0.0
    return len(q_terms & a_terms) / len(q_terms)


def evaluate_interview_answer(question: str, answer: str) -> Dict[str, Any]:
    cleaned = (answer or "").strip()
    if not cleaned:
        return {
            "score": 0.0,
            "technical_depth": 0.0,
            "communication": 0.0,
            "problem_solving": 0.0,
            "feedback": "No answer submitted.",
            "follow_up": "Can you provide a concrete approach with one example?",
        }

    words = len(cleaned.split())
    overlap = _overlap_ratio(question, cleaned)
    technical_depth = min(10.0, round((words / 18.0) + (overlap * 4.0), 2))
    communication = 8.0 if 45 <= words <= 220 else 6.5 if words > 20 else 4.0
    problem_solving = min(10.0, round((overlap * 8.5) + (1.5 if "because" in cleaned.lower() else 0.0), 2))
    score = round(((technical_depth * 0.4) + (communication * 0.25) + (problem_solving * 0.35)) * 10, 2)

    if score >= 80:
        feedback = "Strong answer with good depth and clarity."
        follow_up = "What would you improve if this had to scale 10x?"
    elif score >= 60:
        feedback = "Decent answer. Add more specifics and measurable decisions."
        follow_up = "Can you justify one design choice with metrics or constraints?"
    else:
        feedback = "Answer is too shallow. Add a structured approach and concrete example."
        follow_up = "Walk through your step-by-step implementation plan."

    return {
        "score": score,
        "technical_depth": round(technical_depth, 2),
        "communication": round(communication, 2),
        "problem_solving": round(problem_solving, 2),
        "feedback": feedback,
        "follow_up": follow_up,
    }


def build_final_report(
    resume_analysis: Dict[str, Any] | None,
    github_analysis: Dict[str, Any] | None,
    interview_results: List[Dict[str, Any]],
) -> Dict[str, Any]:
    resume_score = float((resume_analysis or {}).get("ats_score", 0.0))
    github_score = float((github_analysis or {}).get("score", 0.0))
    if interview_results:
        interview_score = round(sum(float(r.get("score", 0.0)) for r in interview_results) / len(interview_results), 2)
    else:
        interview_score = 0.0

    hiring_probability = round(
        max(0.0, min(100.0, (0.35 * resume_score) + (0.25 * github_score) + (0.40 * interview_score))),
        2,
    )
    recommendation = (
        "Interview ready"
        if hiring_probability >= 75
        else "Needs focused practice"
        if hiring_probability >= 55
        else "Needs strong improvement"
    )
    skill_gaps = (resume_analysis or {}).get("skill_gaps", [])
    top_actions = [
        "Strengthen System Design using 3 case studies.",
        "Add measurable impact bullets in resume projects.",
        "Practice explaining project tradeoffs in STAR format.",
    ]
    if skill_gaps:
        top_actions.insert(0, f"Close top skill gap: {skill_gaps[0]}.")

    return {
        "resume_score": resume_score,
        "github_score": github_score,
        "interview_score": interview_score,
        "hiring_probability": hiring_probability,
        "recommendation": recommendation,
        "top_actions": top_actions[:4],
    }
