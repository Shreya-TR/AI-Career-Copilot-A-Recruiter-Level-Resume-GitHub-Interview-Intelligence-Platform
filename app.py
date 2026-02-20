import json
from datetime import datetime

import streamlit as st

from config import APP_TITLE, CHUNK_OVERLAP, CHUNK_SIZE, TOP_K_RETRIEVE
from main import build_index, generate_eval_set, load_persisted_index, run_query, summarize
from rag.career_copilot import (
    analyze_github,
    analyze_resume,
    build_final_report,
    consistency_check,
    evaluate_interview_answer,
    generate_interview_questions,
)
from rag.eval import pass_fail, retrieval_metrics
from rag.ingest import ingest_files

st.set_page_config(page_title=APP_TITLE, page_icon="📊", layout="wide")

st.markdown(
    """
    <style>
    .block-container {padding-top: 1.2rem; padding-bottom: 2rem;}
    .hero {padding: 1rem 1.2rem; border-radius: 14px; background: linear-gradient(120deg, #0b132b, #1c2541, #3a506b); color: white;}
    .kpi {padding: 0.8rem 1rem; border: 1px solid #d9e2f3; border-radius: 12px; background: #f9fbff;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
      <h2 style="margin:0;">Enterprise Copilot + Analyst Multimodal RAG</h2>
      <p style="margin:0.3rem 0 0 0;">Dense Embeddings + Persistent Index + Model Reranking + Grounded Generation</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Runtime Config")
    top_k = st.slider("Top-K retrieval", 3, 12, TOP_K_RETRIEVE)
    answer_mode = st.radio("Answer mode", options=["detailed", "concise", "executive"], horizontal=True)
    modality_filter = st.selectbox("Modality filter", options=["all", "text", "image", "audio"])
    st.caption(f"Chunk defaults: size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP}")
    st.caption("Required secrets: GROQ_API_KEY, JINA_API_KEY")
    load_saved = st.button("Load Persisted Index")

if "chunks" not in st.session_state:
    st.session_state.chunks = []
if "index_ready" not in st.session_state:
    st.session_state.index_ready = False
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "doc_summary" not in st.session_state:
    st.session_state.doc_summary = ""
if "eval_questions" not in st.session_state:
    st.session_state.eval_questions = []
if "ingest_latency" not in st.session_state:
    st.session_state.ingest_latency = {}
if "ingest_stats" not in st.session_state:
    st.session_state.ingest_stats = {}
if "index_latency" not in st.session_state:
    st.session_state.index_latency = {}
if "benchmark_rows" not in st.session_state:
    st.session_state.benchmark_rows = []
if "benchmark_summaries" not in st.session_state:
    st.session_state.benchmark_summaries = {}
if "benchmark_full" not in st.session_state:
    st.session_state.benchmark_full = {}
if "resume_analysis" not in st.session_state:
    st.session_state.resume_analysis = None
if "github_analysis" not in st.session_state:
    st.session_state.github_analysis = None
if "consistency_analysis" not in st.session_state:
    st.session_state.consistency_analysis = None
if "interview_questions" not in st.session_state:
    st.session_state.interview_questions = []
if "interview_cursor" not in st.session_state:
    st.session_state.interview_cursor = 0
if "interview_results" not in st.session_state:
    st.session_state.interview_results = []
if "interview_started" not in st.session_state:
    st.session_state.interview_started = False

if load_saved:
    loaded = load_persisted_index()
    if loaded is None:
        st.warning("No persisted index found yet. Build index once to create it.")
    else:
        st.session_state.chunks = loaded.chunks
        st.session_state.index_ready = True
        st.session_state.chat_history = []
        st.session_state.doc_summary = summarize(loaded.chunks)
        st.session_state.eval_questions = generate_eval_set(loaded.chunks, n=5)
        stats = {"text": 0, "image": 0, "audio": 0}
        for c in loaded.chunks:
            if c.modality in stats:
                stats[c.modality] += 1
        st.session_state.ingest_stats = stats
        st.success(f"Loaded persisted index with {len(loaded.chunks)} chunks.")

uploaded_files = st.file_uploader(
    "Upload source files",
    type=["pdf", "txt", "png", "jpg", "jpeg", "wav", "mp3", "m4a"],
    accept_multiple_files=True,
)

if uploaded_files and st.button("Process & Build Index", type="primary"):
    with st.spinner("Ingesting files and building enterprise index..."):
        chunks, latency, stats = ingest_files(uploaded_files)
        st.session_state.ingest_latency = latency
        st.session_state.ingest_stats = stats
        if not chunks:
            st.session_state.chunks = []
            st.session_state.index_ready = False
            st.error("No extractable content found in uploaded files.")
        else:
            _, index_latency = build_index(chunks, with_latency=True)
            st.session_state.index_latency = index_latency
            st.session_state.chunks = chunks
            st.session_state.index_ready = True
            st.session_state.chat_history = []
            st.session_state.doc_summary = summarize(chunks)
            st.session_state.eval_questions = generate_eval_set(chunks, n=5)
            st.success(f"Indexed {len(chunks)} chunks successfully.")

if st.session_state.index_ready:
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(f"<div class='kpi'><b>Total chunks</b><br>{len(st.session_state.chunks)}</div>", unsafe_allow_html=True)
    c2.markdown(
        f"<div class='kpi'><b>Text/Image/Audio</b><br>{st.session_state.ingest_stats.get('text',0)}/"
        f"{st.session_state.ingest_stats.get('image',0)}/{st.session_state.ingest_stats.get('audio',0)}</div>",
        unsafe_allow_html=True,
    )
    c3.markdown(
        f"<div class='kpi'><b>Ingest + Index</b><br>{st.session_state.ingest_latency.get('ingest_ms', 0)} + "
        f"{st.session_state.index_latency.get('index_build_ms', 0)} ms</div>",
        unsafe_allow_html=True,
    )
    c4.markdown(
        f"<div class='kpi'><b>Indexed at</b><br>{datetime.now().strftime('%H:%M:%S')}</div>",
        unsafe_allow_html=True,
    )

tab_career, tab_copilot, tab_analyst = st.tabs(["Career Copilot", "Copilot Studio", "Analyst Lab"])

with tab_career:
    st.markdown("### Phase 1 - Resume + GitHub Intelligence")
    left, right = st.columns(2)
    with left:
        resume_upload = st.file_uploader("Upload resume (PDF/TXT)", type=["pdf", "txt"], key="career_resume_upload")
        if st.button("Analyze Resume", key="analyze_resume_btn", type="primary"):
            if resume_upload is None:
                st.warning("Upload a resume first.")
            else:
                with st.spinner("Analyzing resume..."):
                    try:
                        st.session_state.resume_analysis = analyze_resume(resume_upload)
                        st.success("Resume analysis completed.")
                    except Exception as exc:
                        st.error(f"Resume analysis failed: {exc}")

    with right:
        github_url = st.text_input(
            "GitHub URL or username",
            key="career_github_input",
            placeholder="https://github.com/username",
        )
        if st.button("Analyze GitHub", key="analyze_github_btn"):
            if not github_url.strip():
                st.warning("Enter a GitHub URL or username.")
            else:
                with st.spinner("Analyzing GitHub profile..."):
                    gh = analyze_github(github_url.strip())
                if not gh.get("ok"):
                    st.error(gh.get("error", "GitHub analysis failed."))
                else:
                    st.session_state.github_analysis = gh
                    st.success("GitHub analysis completed.")

    resume_analysis = st.session_state.resume_analysis
    github_analysis = st.session_state.github_analysis

    if resume_analysis:
        st.markdown("#### Resume Insights")
        c1, c2, c3 = st.columns(3)
        c1.metric("ATS Score", f"{resume_analysis['ats_score']:.1f}")
        c2.metric("Resume Grade", resume_analysis["ats_grade"])
        c3.metric("Detected Skills", len(resume_analysis["skills"]))
        st.write("Skills:", ", ".join(resume_analysis["skills"]) or "None detected")
        st.write("Skill Gaps:", ", ".join(resume_analysis["skill_gaps"]) or "None")
        with st.expander("ATS Component Breakdown"):
            st.json(resume_analysis["ats_components"])

    if github_analysis and github_analysis.get("ok"):
        st.markdown("#### GitHub Insights")
        c1, c2, c3 = st.columns(3)
        c1.metric("GitHub Score", f"{github_analysis['score']:.1f}")
        c2.metric("Repos Analyzed", github_analysis["repos_analyzed"])
        c3.metric("Followers", github_analysis["followers"])
        st.write("Top Languages:", ", ".join(github_analysis["top_languages"]) or "None")
        if github_analysis["top_projects"]:
            project_names = [p["name"] for p in github_analysis["top_projects"] if p.get("name")]
            st.write("Projects Reviewed:", ", ".join(project_names))
        with st.expander("GitHub Score Components"):
            st.json(github_analysis["score_components"])

    if resume_analysis and github_analysis and github_analysis.get("ok"):
        st.session_state.consistency_analysis = consistency_check(
            resume_analysis["skills"], github_analysis.get("top_languages", [])
        )
        cc = st.session_state.consistency_analysis
        st.markdown("#### Resume vs GitHub Consistency")
        c1, c2 = st.columns(2)
        c1.metric("Consistency Score", f"{cc['score']:.1f}")
        c2.metric("Status", cc["status"])
        st.write("Overlap:", ", ".join(cc["overlap_skills"]) or "No overlap found")
        if cc["resume_only_skills"]:
            st.write("Resume-only skills to validate:", ", ".join(cc["resume_only_skills"]))

    st.markdown("---")
    st.markdown("### Phase 2 - Adaptive AI Interview Simulator")
    ready_for_interview = bool(resume_analysis and github_analysis and github_analysis.get("ok"))

    if not ready_for_interview:
        st.info("Complete Resume + GitHub analysis to start a personalized interview.")
    else:
        if st.button("Start Personalized Interview", key="start_interview_btn", type="primary"):
            st.session_state.interview_questions = generate_interview_questions(
                resume_skills=resume_analysis["skills"],
                github_projects=github_analysis.get("top_projects", []),
                skill_gaps=resume_analysis["skill_gaps"],
                total_questions=5,
            )
            st.session_state.interview_results = []
            st.session_state.interview_cursor = 0
            st.session_state.interview_started = True
            st.rerun()

    if st.session_state.interview_started and st.session_state.interview_questions:
        q_idx = st.session_state.interview_cursor
        q_total = len(st.session_state.interview_questions)
        if q_idx < q_total:
            q_row = st.session_state.interview_questions[q_idx]
            st.markdown(f"**Question {q_idx + 1} of {q_total}**")
            st.caption(f"Type: {q_row['type']} | Focus: {q_row['focus']}")
            st.write(q_row["question"])
            answer_text = st.text_area("Your answer", key=f"career_answer_{q_idx}", height=140)
            if st.button("Submit Answer", key=f"submit_answer_{q_idx}"):
                result = evaluate_interview_answer(q_row["question"], answer_text)
                st.session_state.interview_results.append(
                    {
                        "question": q_row["question"],
                        "type": q_row["type"],
                        "focus": q_row["focus"],
                        "answer": answer_text,
                        **result,
                    }
                )
                st.session_state.interview_cursor += 1
                st.rerun()
        else:
            st.success("Interview completed.")

    if st.session_state.interview_results:
        last = st.session_state.interview_results[-1]
        st.markdown("#### Live Feedback")
        c1, c2, c3 = st.columns(3)
        c1.metric("Technical Depth", f"{last['technical_depth']}/10")
        c2.metric("Communication", f"{last['communication']}/10")
        c3.metric("Problem Solving", f"{last['problem_solving']}/10")
        st.write("Feedback:", last["feedback"])
        st.write("Follow-up:", last["follow_up"])

    st.markdown("---")
    st.markdown("### Phase 3 - Final Recruiter Report")
    final_report = build_final_report(resume_analysis, github_analysis, st.session_state.interview_results)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Resume", f"{final_report['resume_score']:.1f}")
    c2.metric("GitHub", f"{final_report['github_score']:.1f}")
    c3.metric("Interview", f"{final_report['interview_score']:.1f}")
    c4.metric("Hiring Probability", f"{final_report['hiring_probability']:.1f}%")
    st.write("Recommendation:", final_report["recommendation"])
    st.write("Top Actions:")
    for action in final_report["top_actions"]:
        st.write(f"- {action}")
    st.download_button(
        "Download Career Copilot Report",
        data=json.dumps(
            {
                "generated_at": datetime.utcnow().isoformat() + "Z",
                "resume_analysis": resume_analysis,
                "github_analysis": github_analysis,
                "consistency_analysis": st.session_state.consistency_analysis,
                "interview_results": st.session_state.interview_results,
                "final_report": final_report,
            },
            indent=2,
        ),
        file_name="career_copilot_report.json",
        mime="application/json",
    )

with tab_copilot:
    if st.session_state.doc_summary:
        with st.expander("Document Brief", expanded=False):
            st.write(st.session_state.doc_summary)

    q = st.text_input("Ask a grounded question")
    if q:
        if not st.session_state.index_ready:
            st.info("Upload files and build index first.")
        else:
            with st.spinner("Running retrieve -> rerank -> answer..."):
                answer_result, evidence, latency = run_query(
                    q,
                    filters=modality_filter,
                    top_k=top_k,
                    mode=answer_mode,
                    history=st.session_state.chat_history,
                )
            metrics = retrieval_metrics(evidence)
            st.subheader("Answer")
            st.write(answer_result.answer)
            st.caption(f"Confidence: {answer_result.confidence:.3f}")
            st.caption(f"Citations: {' '.join([f'[{e.chunk_id}]' for e in evidence])}")

            with st.expander("Evidence Trace"):
                for i, e in enumerate(evidence, start=1):
                    st.markdown(
                        f"**#{i} {e.chunk_id}** | modality={e.modality} | source={e.source_name} | "
                        f"retrieve={e.score:.3f} | rerank={e.rerank_score:.3f}"
                    )
                    st.write(e.text[:1400] + ("..." if len(e.text) > 1400 else ""))

            with st.expander("Latency + Quality Diagnostics"):
                st.write(
                    {
                        "query_embed_ms": latency.get("query_embed_ms", 0),
                        "vector_search_ms": latency.get("vector_search_ms", 0),
                        "rerank_ms": latency.get("rerank_ms", 0),
                        "rerank_mode": latency.get("rerank_mode", "unknown"),
                        "generation_ms": latency.get("generation_ms", 0),
                        "total_query_ms": latency.get("total_query_ms", 0),
                    }
                )
                st.write(metrics)

            st.session_state.chat_history.append(
                {
                    "question": q,
                    "answer": answer_result.answer,
                    "confidence": f"{answer_result.confidence:.3f}",
                    "citations": answer_result.citations,
                }
            )

            report = {
                "timestamp": datetime.utcnow().isoformat() + "Z",
                "query": q,
                "answer": answer_result.answer,
                "confidence": answer_result.confidence,
                "model_id": answer_result.model_id,
                "latency_ms": latency,
                "retrieval_metrics": metrics,
                "citations": answer_result.citations,
                "evidence": [
                    {
                        "chunk_id": e.chunk_id,
                        "modality": e.modality,
                        "source_name": e.source_name,
                        "retrieval_score": e.score,
                        "rerank_score": e.rerank_score,
                    }
                    for e in evidence
                ],
            }
            st.download_button(
                "Download JSON Report",
                data=json.dumps(report, indent=2),
                file_name="enterprise_rag_report.json",
                mime="application/json",
            )
            st.download_button(
                "Download TXT Report",
                data=f"Query: {q}\n\nAnswer:\n{answer_result.answer}\n\nConfidence: {answer_result.confidence:.3f}",
                file_name="enterprise_rag_report.txt",
                mime="text/plain",
            )

    if st.session_state.chat_history:
        st.subheader("Session Memory")
        if st.button("Clear Conversation"):
            st.session_state.chat_history = []
            st.rerun()
        for i, turn in enumerate(st.session_state.chat_history[-6:], start=1):
            st.markdown(f"**Q{i}:** {turn['question']}")
            st.markdown(f"**A{i}:** {turn['answer']}")
            st.caption(f"confidence={turn['confidence']} | citations={turn['citations']}")

with tab_analyst:
    st.markdown("### Benchmark Pack")
    if not st.session_state.index_ready:
        st.info("Build index first to run analyst workflows.")
    else:
        experiment_label = st.text_input("Experiment label", value="baseline_rag")
        col_l, col_r = st.columns([1, 1])
        with col_l:
            if st.button("Refresh Benchmark Questions"):
                st.session_state.eval_questions = generate_eval_set(st.session_state.chunks, n=6)
                st.rerun()
        with col_r:
            run_benchmark = st.button("Run Benchmark Pack", type="primary")

        if run_benchmark and st.session_state.eval_questions:
            rows = []
            for eq in st.session_state.eval_questions:
                ans, ev, lat = run_query(eq, filters=modality_filter, top_k=top_k, mode="concise", history=[])
                verdict = pass_fail(ans.confidence, threshold=0.30)
                rows.append(
                    {
                        "question": eq,
                        "confidence": round(ans.confidence, 3),
                        "avg_rerank": retrieval_metrics(ev)["avg_score"],
                        "query_embed_ms": lat.get("query_embed_ms", 0),
                        "generation_ms": lat.get("generation_ms", 0),
                        "latency_ms": lat.get("total_query_ms", 0),
                        "verdict": verdict,
                    }
                )
            total = len(rows)
            pass_count = sum(1 for r in rows if r["verdict"] == "PASS")
            pass_pct = round((pass_count / total) * 100, 2) if total else 0.0
            avg_conf = round(sum(r["confidence"] for r in rows) / total, 3) if total else 0.0
            avg_rerank = round(sum(r["avg_rerank"] for r in rows) / total, 3) if total else 0.0
            avg_latency = round(sum(r["latency_ms"] for r in rows) / total, 2) if total else 0.0

            summary = {
                "experiment": experiment_label.strip() or f"run_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}",
                "questions": total,
                "pass_count": pass_count,
                "pass_pct": pass_pct,
                "avg_confidence": avg_conf,
                "avg_retrieval_score": avg_rerank,
                "avg_latency_ms": avg_latency,
            }
            st.session_state.benchmark_rows = rows
            st.session_state.benchmark_summaries[summary["experiment"]] = summary
            st.session_state.benchmark_full[summary["experiment"]] = rows
            st.success(f"Saved benchmark run: {summary['experiment']} (PASS {pass_pct}%)")

        if st.session_state.benchmark_rows:
            st.dataframe(st.session_state.benchmark_rows, use_container_width=True)

        if st.session_state.benchmark_summaries:
            st.markdown("#### Benchmark Summary Runs")
            summary_rows = list(st.session_state.benchmark_summaries.values())
            st.dataframe(summary_rows, use_container_width=True)

            latest_key = list(st.session_state.benchmark_summaries.keys())[-1]
            latest_summary = st.session_state.benchmark_summaries[latest_key]
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("PASS %", f"{latest_summary['pass_pct']}%")
            c2.metric("Avg Confidence", latest_summary["avg_confidence"])
            c3.metric("Avg Retrieval Score", latest_summary["avg_retrieval_score"])
            c4.metric("Avg Latency (ms)", latest_summary["avg_latency_ms"])

            bench_payload = {
                "generated_at": datetime.utcnow().isoformat() + "Z",
                "latest_experiment": latest_key,
                "summary": latest_summary,
                "rows": st.session_state.benchmark_full.get(latest_key, []),
            }
            st.download_button(
                "Download Latest Benchmark JSON",
                data=json.dumps(bench_payload, indent=2),
                file_name=f"benchmark_{latest_key}.json",
                mime="application/json",
            )

            keys = list(st.session_state.benchmark_summaries.keys())
            if len(keys) >= 2:
                st.markdown("#### Before vs After Comparison")
                base_key = st.selectbox("Baseline run", options=keys, index=0, key="cmp_base")
                after_key = st.selectbox("After run", options=keys, index=len(keys) - 1, key="cmp_after")
                base = st.session_state.benchmark_summaries[base_key]
                after = st.session_state.benchmark_summaries[after_key]
                comparison = [
                    {"metric": "avg_retrieval_score", "baseline": base["avg_retrieval_score"], "after": after["avg_retrieval_score"], "delta": round(after["avg_retrieval_score"] - base["avg_retrieval_score"], 3)},
                    {"metric": "avg_confidence", "baseline": base["avg_confidence"], "after": after["avg_confidence"], "delta": round(after["avg_confidence"] - base["avg_confidence"], 3)},
                    {"metric": "pass_pct", "baseline": base["pass_pct"], "after": after["pass_pct"], "delta": round(after["pass_pct"] - base["pass_pct"], 2)},
                    {"metric": "avg_latency_ms", "baseline": base["avg_latency_ms"], "after": after["avg_latency_ms"], "delta": round(after["avg_latency_ms"] - base["avg_latency_ms"], 2)},
                ]
                st.dataframe(comparison, use_container_width=True)
                st.download_button(
                    "Download Comparison JSON",
                    data=json.dumps(
                        {
                            "generated_at": datetime.utcnow().isoformat() + "Z",
                            "baseline": base,
                            "after": after,
                            "comparison": comparison,
                        },
                        indent=2,
                    ),
                    file_name=f"comparison_{base_key}_vs_{after_key}.json",
                    mime="application/json",
                )

        st.markdown("### Side-by-Side Modality Comparison")
        cmp_query = st.text_input("Comparison query", key="cmp_query")
        left_filter = st.selectbox("Left filter", ["all", "text", "image", "audio"], key="left_filter")
        right_filter = st.selectbox("Right filter", ["all", "text", "image", "audio"], index=1, key="right_filter")
        if cmp_query:
            c1, c2 = st.columns(2)
            with c1:
                ans_l, ev_l, _ = run_query(cmp_query, filters=left_filter, top_k=top_k, mode="concise", history=[])
                st.markdown(f"**{left_filter.upper()}** | confidence={ans_l.confidence:.3f}")
                st.write(ans_l.answer)
                st.caption(f"Top citation: {ev_l[0].chunk_id if ev_l else 'none'}")
            with c2:
                ans_r, ev_r, _ = run_query(cmp_query, filters=right_filter, top_k=top_k, mode="concise", history=[])
                st.markdown(f"**{right_filter.upper()}** | confidence={ans_r.confidence:.3f}")
                st.write(ans_r.answer)
                st.caption(f"Top citation: {ev_r[0].chunk_id if ev_r else 'none'}")
