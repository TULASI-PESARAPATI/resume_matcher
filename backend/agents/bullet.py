import json,re
from services.resume_chain import (select_bullets_chain,rewrite_bullets_chain)
def identify_weak_bullets(resume_sections):
    bullet_points=[]
    categories=[
        "projects",
        "experience",
        "achievements",
        "publications"
    ]
    for category in categories:
        content=resume_sections.get(category,[])
        
        for item in content:
            parts = [p.strip() for p in re.split(r'\s+[–•]\s*(?=[A-Z])', item)]
            for part in parts:
                if len(part.split()) >= 8:
                    bullet_points.append({"category": category, "text": part})
                    
            
    return bullet_points

def select_weakest_bullets(bullet_points):
    if not bullet_points:
        return []

    result = select_bullets_chain.invoke({
    "bullet_points": json.dumps(bullet_points)
    })

    return result.get("weakest_bullets", [])[:3]
        
def rewrite_bullets(weakest_bullets):
    if not weakest_bullets:
        return []

    result = rewrite_bullets_chain.invoke({
    "weakest_bullets": json.dumps(weakest_bullets)
    })

    return result.get("rewritten_bullets", [])[:3]