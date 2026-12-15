#--------------------day-5-------------------------
import math
from services.embedding_service import generate_embedding
import re
import json
from services.resume_chain import skill_check_chain

from functools import lru_cache

@lru_cache(maxsize=2000)
def _cached_embedding_inner(text):
    return generate_embedding(text)

def _cached_embedding(text):
    result = _cached_embedding_inner(text)
    if result is None:
        _cached_embedding_inner.cache_clear()
    return result


def similarity(a: list[float], b: list[float]) -> float:
    if a is None or b is None or len(a) == 0 or len(b) == 0 or len(a) != len(b):
        return 0.0

    dot = sum(x * y for x, y in zip(a, b))

    length_a = math.sqrt(sum(x * x for x in a))
    length_b = math.sqrt(sum(y * y for y in b))

    if length_a == 0 or length_b == 0:
        return 0.0

    return dot / (length_a * length_b)

#-----------------------day-7-------------------------
# JD section -> resume lo ekkada vethakali
RESUME_LOOKUP = {
    "skills": ["skills"],
    "responsibilities": ["experience", "projects"],
    "requirements": ["experience", "projects", "education"],
    "education": ["education"],
    "summary": ["summary"],
    "experience": ["experience", "projects"],
    "projects": ["projects"],
    "certifications": ["certifications"],
    "achievements": ["achievements"],
    "publications": ["publications"],
}

SKIP_KEYS = {"contacts","summary"}


def _collect_text(sections, keys):
    return " ".join(
        line.strip()
        for key in keys
        for line in sections.get(key, [])
        if isinstance(line, str) and line.strip()
    )


def match_sections(jd_sections, resume_sections):
    # 1. JD lo content unna sections matrame
    active = {
        key: _collect_text(jd_sections, [key])
        for key in jd_sections
        if key not in SKIP_KEYS
    }
    active = {k: v for k, v in active.items() if v}

    if not active:
        return {"section_scores": {}, "total_score": 0.0}

    # 2. Equal weight, JD lo enni sections unte anni bhagalu
    weight = 1 / len(active)

    section_scores = {}
    total_score = 0.0

    for jd_key, jd_text in active.items():
        resume_keys = RESUME_LOOKUP.get(jd_key, [jd_key])
        resume_text = _collect_text(resume_sections, resume_keys)

        if not resume_text:
            section_scores[jd_key] = 0.0
            continue

        jd_emb = _cached_embedding(jd_text)
        resume_emb = _cached_embedding(resume_text)
        if jd_emb is None or resume_emb is None:
            raise ValueError(f"Could not generate embeddings for {jd_key}")

        score = similarity(jd_emb, resume_emb)
        section_scores[jd_key] = score
        total_score += weight * score

    return {
        "section_scores": section_scores,
        "total_score": total_score,
    }   
    
def _normalize(text):
    text = re.sub(r'[-_/]', ' ', text.lower())
    return re.sub(r'\s+', ' ', text).strip()
 
def find_missing_skills(jd_sections, resume_sections, resume_id=None):
    jd_skills = jd_sections.get("skills", [])
    if not jd_skills:
        return {"missing_skills": [], "found_outside_skills": []}

    def has(skill, text):
        pattern = r'(?<!\w)' + re.escape(_normalize(skill)) + r'(?!\w)'
        return re.search(pattern, text)

    skills_text = _normalize(" ".join(
        s for s in resume_sections.get("skills", []) if isinstance(s, str)
    ))
    other_text = "\n".join(
        item for cat, content in resume_sections.items()
        if cat not in ("contacts", "skills") and isinstance(content, list)
        for item in content if isinstance(item, str)
    )
    norm_other = _normalize(other_text)

    found_outside, to_check = [], []
    for skill in jd_skills:
        if has(skill, skills_text):
            continue
        if has(skill, norm_other):
            found_outside.append(skill)
        else:
            to_check.append(skill)

    missing = []
    if to_check:
        full_text = "\n".join(s for s in resume_sections.get("skills", []) if isinstance(s, str)) + "\n" + other_text
        norm_full = _normalize(full_text)
        result = skill_check_chain.invoke({
            "jd_skills": json.dumps(to_check),
            "resume_text": full_text
        })
        verdicts = {r.get("skill"): r for r in result.get("results", []) if isinstance(r, dict)}
        for skill in to_check:
            v = verdicts.get(skill)
            evidence = _normalize(v.get("evidence", "")) if v else ""
            if v and v.get("present") and evidence and evidence in norm_full:
                found_outside.append(skill)   # synonym evidence dorikindi
            else:
                missing.append(skill)

    return {"missing_skills": missing, "found_outside_skills": found_outside}