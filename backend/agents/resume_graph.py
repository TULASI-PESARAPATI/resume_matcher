from typing import TypedDict
from services.embedding_service import generate_embedding
from services.vector_store import search_resumes
from services.similarity_service import match_sections, find_missing_skills
from agents.bullet import identify_weak_bullets, select_weakest_bullets, rewrite_bullets
from services.resume_chain import analyze_resume
from langgraph.graph import StateGraph, START, END

class ResumeData(TypedDict):
    job_description: str
    jd_sections: dict[str,list[str]]
    retrieved_context: str
    resume_id: str
    resume_sections: dict[str,list[str]]
    section_scores: dict[str,float]
    total_score: float
    missing_skills: list[str]
    weakest_bullets: list[dict]
    rewritten_bullets: list[dict]
    rag_response: dict
    found_outside_skills: list[str]
    

def retrieve_context(state: ResumeData):
    job_description = state["job_description"]

    jd_embedding = generate_embedding(job_description)
    if jd_embedding is None:
        raise ValueError("Could not generate JD embedding")

    results = search_resumes(jd_embedding, state["resume_id"], n_results=8)

    documents = results.get("documents", [[]])[0]
    retrieved_context = "\n".join(documents)

    return {
        "retrieved_context": retrieved_context
    }
    
def score_resume(state: ResumeData):
    jd_sections = state["jd_sections"]
    resume_sections = state["resume_sections"]

    match_result = match_sections(jd_sections, resume_sections)

    missing_skills = find_missing_skills(
        jd_sections,
        resume_sections,
        state["resume_id"]
    )
    skill_result = find_missing_skills(jd_sections, resume_sections, state["resume_id"])
    return {
        "section_scores": match_result["section_scores"],
        "total_score": match_result["total_score"],
        "missing_skills": skill_result["missing_skills"],
        "found_outside_skills": skill_result["found_outside_skills"]
    }

def review_bullets(state: ResumeData):
    resume_sections = state["resume_sections"]

    bullet_points = identify_weak_bullets(resume_sections)

    weakest_bullets = select_weakest_bullets(bullet_points)

    return {
        "weakest_bullets": weakest_bullets
    }   
    
def should_rewrite(state: ResumeData):
    if state["weakest_bullets"]:
        return "rewrite"
    return "skip"
    
def rewrite_resume_bullets(state: ResumeData):
    weakest_bullets = state["weakest_bullets"]

    rewritten_bullets = rewrite_bullets(weakest_bullets)

    return {
        "rewritten_bullets": rewritten_bullets
    }

def rag_analyze(state: ResumeData):
    job_description = state["job_description"]
    retrieved_context = state["retrieved_context"]

    rag_response = analyze_resume(job_description, retrieved_context)

    return {
        "rag_response": rag_response
    }
    
graph=StateGraph(ResumeData)
graph.add_node("retrieve_context", retrieve_context)
graph.add_node("score_resume", score_resume)
graph.add_node("review_bullets", review_bullets)
graph.add_node("rewrite_resume_bullets", rewrite_resume_bullets)
graph.add_node("rag_analyze", rag_analyze)

graph.add_edge(START, "retrieve_context")
graph.add_edge("retrieve_context", "score_resume")
graph.add_edge("score_resume", "review_bullets")
graph.add_conditional_edges(
    "review_bullets",
    should_rewrite,
    {
        "rewrite": "rewrite_resume_bullets",
        "skip": "rag_analyze"
    }
)

graph.add_edge("rewrite_resume_bullets", "rag_analyze")
graph.add_edge("rag_analyze", END)

resume_graph=graph.compile()