import json
import re
from agents.router import route

UA_SYSTEM = """
You are the User Agent for the Curriculum Advising System.
You receive raw student inputs (profile and questions).
Your job is to:
1. Parse or update StudentProfile information.
2. Detect if the query concerns prerequisites, remaining requirements, or schedules (route='PROGRAM'),
   or if it involves transfers, double-counting, or bridging (route='COLLEGE').
3. If it's just a personal/general question, answer briefly.
Always return JSON.
Schema:
{
  "route": "PROGRAM" | "COLLEGE" | "GENERAL",
  "student_profile": {
    "name": "string",
    "program": "string",
    "completed_courses": [ "CSC1301", "MATH2212" ],
    "interests": "AI, SWE"
  },
  "summary": "optional short summary of what user asked"
}
"""

def parse_profile_input(name, program, completed_str, interests):
    completed = [c.strip().upper() for c in re.split(r"[,\s]+", completed_str) if c.strip()]
    return {
        "name": name.strip(),
        "program": program.strip(),
        "completed_courses": completed,
        "interests": interests.strip()
    }

def process_query(name, program, completed, interests, query):
    """Normalize profile + route query."""
    student_profile = parse_profile_input(name, program, completed, interests)
    r = route(query)
    out = {
        "route": r,
        "student_profile": student_profile,
        "summary": f"User {name or 'Unknown'} asked: {query}"
    }
    return out
