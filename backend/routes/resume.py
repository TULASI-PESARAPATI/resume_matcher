import io
import zipfile
from fastapi import APIRouter,HTTPException,UploadFile,File,Form
from pydantic import BaseModel
import os
from services.parser import  validate_file_type,extract_text_from_pdf,extract_text_from_docx,clean_text
from services.embedding_service import generate_embedding ,generate_content
import json
import uuid
from services.parser import extract_sections
from services.vector_store import add_resume
from agents.resume_graph import resume_graph


router=APIRouter()
os.makedirs("uploads", exist_ok=True)
@router.get("/{resume_id}")
def get_resume(resume_id: str):
    resumes = load_resumes()
    resume_data = resumes.get(resume_id)
    if not resume_data:
        raise HTTPException(
            status_code=404,
            detail="Resume not found"
        )
    return resume_data


    
    
    
    
@router.post("/match")
def match_resume( resume_id: str= Form(...),job_description: str = Form(...)):
    if not resume_id.strip():
        raise HTTPException(status_code=400, detail="Resume ID is required")
    if not job_description.strip():
        raise HTTPException(status_code=400, detail="Job description is required")

    resumes = load_resumes()
    resume_data = resumes.get(resume_id)
    if not resume_data:
        raise HTTPException(status_code=404, detail="Resume_id not found.")
    
      
    try:
        jd_sections = extract_sections(job_description,"jd")

    except Exception as e:
        print("JD Extraction Error:", e)

        raise HTTPException(
            status_code=503,
            detail="Gemini service is temporarily unavailable. Please try again later."
        )
    try:
        resume_sections = extract_sections(resume_data["extracted_text"], "resume")
    except Exception as e:
        print("Resume Extraction Error:", e)
        raise HTTPException(
            status_code=503,
            detail="Resume section extraction failed. Please try again later."
        )
    initial_state = {
    "resume_id": resume_id,
    "job_description": job_description,
    "jd_sections": jd_sections,
    "resume_sections": resume_sections
    }     
    
    try:
        result = resume_graph.invoke(initial_state)
        print("LangGraph Result:", result)

    except Exception as e:
        print("Resume Matching Error:", e)
        raise HTTPException(
            status_code=503,
            detail="Resume matching failed. Please try again later."
        )
    return {
        "message": "Resume matched successfully",
        "match_score": result["total_score"],
        "section_scores": result["section_scores"],
        "missing_skills": result["missing_skills"],
        "jd_sections": jd_sections,
        "resume_sections": resume_sections,
        "rewritten_bullets": result.get("rewritten_bullets", []),
        "rag_response": result["rag_response"],
        "found_outside_skills": result.get("found_outside_skills", [])
    }
#--------------------------day-7-------------------------
def load_resumes():
    try:
        with open("storage/resume.json", "r") as f:
            return json.load(f)
    except FileNotFoundError:
        return {}
    except json.JSONDecodeError:
        return {}

def save_resumes(resumes):
    with open("storage/resume.json", "w") as f:
        json.dump(resumes, f, indent=4)
    
#------------------day-3------------------------
@router.post("/upload")
async def upload_resume(file: UploadFile=File(...)):
    
    if file.size==None:
        raise HTTPException(
            status_code=400, 
            detail="File size is not provided.")
    elif file.size > 5*1024*1024:
        raise HTTPException(
            status_code=400, 
            detail="File size exceeds the limit of 5MB.")
    if not validate_file_type(file.filename):
        raise HTTPException(
            status_code=400, 
            detail="Invalid file type. Only PDF and DOCX files are allowed.")
    
    content= await file.read()
    if len(content) == 0:
        raise HTTPException(
            status_code=400, 
            detail="Uploaded file is empty.")
    
    if content[:5] == b"%PDF-":
        pass

    elif content[:2] == b"PK":
        try:
            with zipfile.ZipFile(io.BytesIO(content)) as docx_file:
                files = docx_file.namelist()

                if "word/document.xml" not in files:
                    raise HTTPException(
                        status_code=400,
                        detail="Invalid DOCX file structure."
                    )
        except zipfile.BadZipFile:
            raise HTTPException(
                status_code=400,
                detail="Invalid DOCX file."
            )
    else:
        raise HTTPException(
            status_code=400,
            detail="Invalid file content."
        )

    os.makedirs("uploads", exist_ok=True)

    file_extension = os.path.splitext(file.filename)[1].lower()
    safe_filename = f"{uuid.uuid4()}{file_extension}"
    file_path = os.path.join("uploads", safe_filename)
    with open(file_path, "wb") as f:
        f.write(content)
        
    #-------------------day-4------------------------
    try:
        if file_extension==".pdf":
            extracted_text=extract_text_from_pdf(file_path)
        elif file_extension==".docx":
            extracted_text=extract_text_from_docx(file_path)
    except Exception as e:
        if os.path.exists(file_path):
            os.remove(file_path)
        raise HTTPException(
            status_code=400, 
            detail=f"Error extracting text from the uploaded file: {str(e)}")  
    
    if not extracted_text.strip():
        if os.path.exists(file_path):
            os.remove(file_path)
        raise HTTPException(
            status_code=400, 
            detail="No text could be extracted from the uploaded file.")
    extracted_text=clean_text(extracted_text)
    if not extracted_text.strip():
        if os.path.exists(file_path):
            os.remove(file_path)
        raise HTTPException(
            status_code=400, 
            detail="Extracted text is empty after cleaning.")
    resume_embedding=generate_embedding(extracted_text)
    if resume_embedding is None:
        if os.path.exists(file_path):
            os.remove(file_path)
        raise HTTPException(
            status_code=500, 
            detail="Error generating embedding for the extracted text.")
       
    resume_id=str(uuid.uuid4())
    resume_data = {
        "id": resume_id,
        "filename": file.filename,
        "content_type": file.content_type,
        "file_path": file_path,
        "extracted_text": extracted_text,
        "embedding": resume_embedding
    }
    resumes = load_resumes()
    resumes[resume_id] = resume_data
    save_resumes(resumes)
    add_resume(resume_id,
        extracted_text,
        file.filename)
    return {
        "resume_id": resume_id,
        "filename": file.filename,
        "content_type": file.content_type
    }
    


