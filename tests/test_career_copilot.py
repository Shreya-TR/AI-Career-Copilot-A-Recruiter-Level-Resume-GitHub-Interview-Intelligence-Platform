from rag.career_copilot import (
    build_final_report,
    consistency_check,
    compute_ats_score,
    evaluate_interview_answer,
    extract_skills,
    parse_github_username,
)


def test_parse_github_username_variants():
    assert parse_github_username("https://github.com/octocat") == "octocat"
    assert parse_github_username("github.com/octocat") == "octocat"
    assert parse_github_username("@octocat") == "octocat"
    assert parse_github_username("octocat") == "octocat"
    assert parse_github_username("https://example.com/octocat") == ""


def test_extract_skills_and_ats_score():
    text = """
    Software Engineer with Python, SQL, and FastAPI experience.
    Built ML pipelines and improved API latency by 40%.
    Projects, Experience, Education, and Skills sections included.
    """
    skills = extract_skills(text)
    assert "Python" in skills
    assert "SQL" in skills
    ats = compute_ats_score(text, skills)
    assert 0 <= ats["score"] <= 100
    assert set(ats["components"].keys()) == {"keyword_match", "structure", "impact", "relevance", "clarity"}


def test_consistency_check_shape():
    out = consistency_check(["Python", "SQL", "Testing"], ["Python", "JavaScript"])
    assert 0 <= out["score"] <= 100
    assert "status" in out
    assert "overlap_skills" in out


def test_evaluate_interview_answer_empty():
    out = evaluate_interview_answer("Explain your API design choices.", "")
    assert out["score"] == 0.0
    assert "follow_up" in out


def test_build_final_report_aggregation():
    report = build_final_report(
        resume_analysis={"ats_score": 78, "skill_gaps": ["System Design"]},
        github_analysis={"score": 66},
        interview_results=[{"score": 70}, {"score": 80}],
    )
    assert report["resume_score"] == 78
    assert report["github_score"] == 66
    assert report["interview_score"] == 75
    assert 0 <= report["hiring_probability"] <= 100
