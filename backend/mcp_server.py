from fastmcp import FastMCP
from services.similarity_service import match_sections, find_missing_skills

mcp = FastMCP("Resume Matcher")

@mcp.tool()
def compare_resume_sections(jd_sections: dict, resume_sections: dict):
    return match_sections(jd_sections, resume_sections)

@mcp.tool()
def get_missing_skills(jd_sections: dict, resume_sections: dict, resume_id: str):
    
    return find_missing_skills(jd_sections, resume_sections, resume_id)


if __name__ == "__main__":
    mcp.run()