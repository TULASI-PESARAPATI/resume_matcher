#-----------------------day-4-----------------------

import json
from services.embedding_service import generate_content
import pdfplumber
import os
from docx import Document
import re
def extract_text_from_pdf(file_path):
    with pdfplumber.open(file_path) as pdf:
        text=""
        for page in pdf.pages:
            text+=page.extract_text(layout=True) or ""
    return text


def extract_text_from_docx(file_path):
    doc=Document(file_path)
    text=""
    for para in doc.paragraphs:
       text+=para.text+"\n"
    return text

def validate_file_type(file_path):
    file_extension=os.path.splitext(file_path)[1].lower()#os.path.splitext() — filename and extension separate.
    if file_extension in [".pdf", ".docx"]:
        return True
    return False

def clean_text(text):
    text=re.sub(r'\s+', ' ', text)
    return text.strip()


def extract_email(text):
    email_pattern = r'[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}'
    return re.findall(email_pattern, text)


def extract_phone(text):
    phone_pattern = r'(?:\+91[\s-]?)?[6-9]\d{9}'
    return re.findall(phone_pattern, text)


def extract_linkedin(text):
    linkedin_pattern = r'(?:https?://)?(?:www\.)?linkedin\.com/in/[A-Za-z0-9_-]+'
    return re.findall(linkedin_pattern, text)

def classify_sections(text, document_type):
    if document_type not in ["resume", "jd"]:
        raise ValueError("document_type must be 'resume' or 'jd'")
    prompt = f"""
    ROLE:
    You are an expert document understanding and semantic
    classification system specialized in resumes and job descriptions.
    DOCUMENT TYPE:
    The input document is a {document_type}.

    If document_type is "resume":
    - Classify resume content into appropriate resume categories.
    - Keep responsibilities and requirements empty unless explicitly relevant.

    If document_type is "jd":
    - Classify job description content into skills, responsibilities,
    requirements and other relevant categories.
    - Do not classify job duties as resume experience.
    TASK:
    Analyze the provided document and classify its content
    into the most appropriate predefined categories.

    Your classification must be based on the MEANING and CONTEXT
    of the heading and its associated content, not merely exact
    keyword matching.

    AVAILABLE CATEGORIES:

    1. skills:
    Technical abilities, programming languages, frameworks,
    tools, technologies, soft skills, domain knowledge,
    competencies and areas of expertise.

    2. experience:
    Professional employment history, internships, job roles,
    work responsibilities, career history and practical
    professional experience.

    3. education:
        For resumes, identify academic qualifications such as B.Tech,
        B.E., B.Sc., M.Tech, degrees and institutions.

        For job descriptions, identify required educational
        qualifications such as Bachelor's degree, Master's degree,
        Computer Science or related field.
        
    4. projects:
    Personal, academic, professional and technical projects,
    including project descriptions, technologies used,
    implementation details and outcomes.

    5. certifications:
    Professional certificates, training certificates,
    licenses and completed certification programs.

    6. summary:
    For resumes:
    Career objective, professional profile, personal
    introduction and professional overview.

    For job descriptions:
    Include only a separately stated job overview or
    role introduction section.
    Do not copy the entire job description or individual
    skill requirements into this category.
    If no separate overview exists, return an empty array.
    
    7. achievements:
    Awards, recognitions, competitions, accomplishments,
    leadership achievements and notable successes.

    8. publications:
    Research papers, journals, articles, published work
    and academic publications.

    9. responsibilities:
    Duties, tasks, expectations and work activities
    described in a job description.

    10. requirements:
    Mandatory eligibility criteria, educational qualifications,
    minimum years of experience, certifications and prerequisites.

    Do not include individual technical skills here.
    Classify technical skills under the skills category.
    Do not copy the same content from other categories.
    
    CLASSIFICATION RULES:

    1. SEMANTIC UNDERSTANDING:
    Understand the actual meaning of each heading and its
    associated content. Do not depend only on predefined
    heading names.

    2. HEADING VARIATIONS:
    Different headings with the same meaning must map to
    the same category.

    Examples:
    - Technical Skills, Core Competencies, Areas of Expertise
        -> skills
    - Career Journey, Employment History, Professional Background
        -> experience
    - Academic Qualifications, Educational Background
        -> education
    - Selected Work, Project Portfolio
        -> projects
    - Key Accomplishments, Honors and Recognition
        -> achievements

    These are examples, not a complete list.

    3. CONTEXT-BASED CLASSIFICATION:
    Consider both heading and content.
    If a heading is ambiguous, use the content to determine
    its most appropriate category.

    4. NO FALSE HEADING DETECTION:
    A keyword appearing inside an ordinary sentence must
    not automatically be treated as a section heading.
    Classify content based on its actual context.

    5. CONTENT PRESERVATION:
    Preserve the original information and wording.
    Do not summarize, paraphrase, correct grammar,
    or remove meaningful details.

    6. NO HALLUCINATION:
    Never invent skills, qualifications, experience,
    project details or other information.
    Use only information present in the input.

    7. CATEGORY SEPARATION:
    Keep unrelated content in separate categories.
    Do not combine projects with experience merely because
    a project demonstrates practical experience.

    8. MULTIPLE SECTIONS:
    If the same category appears under multiple headings,
    combine their content under that category without
    losing information.

    9. JOB DESCRIPTION:
    Distinguish responsibilities from requirements.
    Do not classify job responsibilities as resume experience.

    10. EMPTY CATEGORIES:
        Return an empty array when a category has no relevant
        information.

    11. CONTACT INFORMATION:
        Do not include names, phone numbers, email addresses,
        LinkedIn URLs or postal addresses in these categories.

    12. NO DUPLICATE CLASSIFICATION:
    Each piece of information must be assigned to its
    most appropriate category.

    Do not repeat the same sentence or information
    across multiple categories.

    For job descriptions:
    - Technical skills -> skills
    - Job duties -> responsibilities
    - Eligibility criteria and qualifications -> requirements
    - Separate role overview -> summary

    If information is already classified in one category,
    do not copy it into another category.
    13. INDIVIDUAL SKILL EXTRACTION:

    For job descriptions, each distinct skill must be returned
    as a separate string in the skills array.

    If multiple skills appear in a single sentence, comma-separated
    list, or paragraph, split them into individual skill items.

    Examples:
    Input:
    "Python, SQL, OOP, FastAPI and REST APIs"

    Output:
    [
        "Python",
        "SQL",
        "OOP",
        "FastAPI",
        "REST APIs"
    ]

    Do not combine multiple unrelated skills into one string.
    Preserve the original skill names.
    Do not invent or add skills that are not present.
    OUTPUT REQUIREMENTS:

    Return ONLY valid JSON.
    Do not include Markdown, explanations, comments or code fences.

    Use exactly this JSON structure:

    {{
        "skills": [],
        "experience": [],
        "education": [],
        "projects": [],
        "certifications": [],
        "summary": [],
        "achievements": [],
        "publications": [],
        "responsibilities": [],
        "requirements": []
    }}

    Each category must contain an array of original text strings.

    DOCUMENT TO ANALYZE:
    {text}
    """

    response = generate_content(prompt)
    
    if not response:
        raise ValueError("Semantic classification failed")

    try:
        result = json.loads(response)
    except json.JSONDecodeError:
        raise ValueError("Gemini returned invalid JSON")
    if not isinstance(result, dict):
        raise ValueError("Gemini response must be a JSON object")
    required_categories = [
        "skills",
        "experience",
        "education",
        "projects",
        "certifications",
        "summary",
        "achievements",
        "publications",
        "responsibilities",
        "requirements"
    ]

    for category in required_categories:
        if category not in result or not isinstance(result[category], list):
            raise ValueError(
                f"Invalid or missing category: {category}"
            )
    return result
    
    
    
def extract_sections(text, document_type):

    result = classify_sections(text, document_type)

    emails = extract_email(text)
    phones = extract_phone(text)
    linkedin_urls = extract_linkedin(text)

    result["contacts"] = {
        "emails": emails,
        "phones": phones,
        "linkedin": linkedin_urls
    }

    return result

