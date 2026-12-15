
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser
from services.llm_service import llm
import json
import re

resume_prompt = ChatPromptTemplate.from_messages([
    ("system", """
    You are an AI resume analysis assistant.

    Based only on the retrieved resume context, identify how well
    the candidate matches the job description.

    Do not list missing skills. Missing skills are computed separately.
        
    Return your response in JSON format with:
    - relevant_skills
    - matching_experience
    - overall_summary
    """),
    ("human", """
    Job Description:
    {job_description}

    Retrieved Resume Context:
    {retrieved_context}
    """)
])

resume_chain = resume_prompt | llm | StrOutputParser()

 
def analyze_resume(job_description, retrieved_context):
    response = resume_chain.invoke({
        "job_description": job_description,
        "retrieved_context": retrieved_context
    })
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", response.strip())
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        return {"error": "Could not parse RAG response", "raw": response}


json_parser = JsonOutputParser()


select_bullets_prompt = ChatPromptTemplate.from_messages([
    ("system", """
    You are an expert resume reviewer.

    Evaluate each bullet based on:
    1. Clarity
    2. Strong action verbs
    3. Technical details
    4. Specific contribution
    5. Result or impact

    Select the 3 weakest bullet points.

    Rules:
    - Select only from the given bullet points.
    - Do not invent new bullet points.
    - Do not rewrite them.
    - Preserve original category and text.
    - Include a reason for each selection.

    Return JSON with this structure:
    {{
        "weakest_bullets": [
            {{
                "category": "projects",
                "text": "Original text",
                "reason": "Why it is weak"
            }}
        ]
    }}
    """),
    ("human", "Bullet points:\n{bullet_points}")
])

select_bullets_chain = select_bullets_prompt | llm | json_parser



rewrite_bullets_prompt = ChatPromptTemplate.from_messages([
    ("system", """
    You are an expert resume writer.

    Improve the given resume bullet points.

    Rules:
    - Improve clarity and professionalism.
    - Use strong action verbs.
    - Preserve original meaning and facts.
    - Do not invent technologies, achievements, metrics,
      responsibilities, or results.
    - Do not add information that is not in the original bullet.
    - If details are missing, improve only the wording.

    Return JSON with this structure:
    {{
        "rewritten_bullets": [
            {{
                "original": "Original bullet",
                "rewritten": "Improved bullet"
            }}
        ]
    }}
    """),
    ("human", "Weak bullet points:\n{weakest_bullets}")
])

rewrite_bullets_chain = rewrite_bullets_prompt | llm | json_parser


skill_check_prompt = ChatPromptTemplate.from_messages([
    ("system", """
        Mark present ONLY if you can copy an exact quote from the resume
    that proves it. Otherwise present=false.

    Return JSON only:
    {{"results": [{{"skill": "<skill>", "present": true, "evidence": "<exact quote from resume or empty>"}}]}}
    """),
    ("human", "JD skills:\n{jd_skills}\n\nResume:\n{resume_text}")
])

skill_check_chain = skill_check_prompt | llm | json_parser