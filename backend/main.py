from fastapi import FastAPI

app = FastAPI()

@app.get("/resume/{resume_id}")
def get_resume(resume_id: int):
    return {"resume_id": resume_id}