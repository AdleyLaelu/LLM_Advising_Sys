# agents/college_agent_lora.py
import os
import json
import subprocess
from pathlib import Path
from dotenv import load_dotenv
from typing import Dict, Any

# =========================================
# ENVIRONMENT SETUP
# =========================================
# Always load .env from project root (works even when Streamlit runs from subdirectory)
env_path = Path(__file__).resolve().parents[1] / ".env"
load_dotenv(dotenv_path=env_path)

# Load model + adapter directories
MLX_MODEL_DIR = os.getenv("MLX_MODEL_DIR")
MLX_ADAPTER_DIR = os.getenv("MLX_ADAPTER_DIR")

# =========================================
# SYSTEM PROMPT (College Advising Agent)
# =========================================
CAA_SYSTEM = """You are the College-Advising Agent (CAA).
Your role is to reason across multiple academic programs (e.g., BSCS ↔ BBA-CIS).
You resolve:
- Double-counting: courses valid for both programs
- Transfer equivalence: similar content courses
- Policy or curriculum comparison
- Cross-program planning or merged requirements

Return STRICT JSON ONLY using this schema:
{
  "type": "cross_program_equivalence|cross_program_plan|comparison|policy_check",
  "double_counting": [ {"course": "CSCxxxx", "applied_to": ["BSCS_core", "BBA-CIS_core"]} ],
  "equivalents": [ {"BSCS": "CSC1301", "BBA-CIS": "IT1110"} ],
  "term_plan": [ {"term": "F25", "courses": ["..."]} ],
  "policy_evidence": [ {"id": "page_number_or_rule"} ],
  "note": "short explanation"
}
"""

# =========================================
# DEBUG LOGGING FUNCTION
# =========================================
def debug_log(message: str):
    """Simple debug print for Streamlit logs."""
    print(f"[CAA DEBUG] {message}")

# =========================================
# HELPER FUNCTION
# =========================================
def call_mlx_generate(prompt: str) -> str:
    """Invoke MLX fine-tuned LoRA model for generation."""
    if not Path(MLX_MODEL_DIR or "").exists() or not Path(MLX_ADAPTER_DIR or "").exists():
        raise FileNotFoundError(
            f"❌ Missing LoRA model or adapter path.\n"
            f"MLX_MODEL_DIR={MLX_MODEL_DIR}\n"
            f"MLX_ADAPTER_DIR={MLX_ADAPTER_DIR}\n"
            f"💡 Please verify your .env configuration."
        )

    cmd = [
        "python", "-m", "mlx_lm", "generate",
        "--model", MLX_MODEL_DIR,
        "--adapter", MLX_ADAPTER_DIR,
        "--prompt", prompt,
    ]

    debug_log(f"Running MLX command:\n{' '.join(cmd)}")

    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    output = proc.stdout.strip()
    debug_log(f"Raw model output:\n{output[:800]}...")  # truncate for readability
    return output

# =========================================
# MAIN FUNCTION
# =========================================
def answer_cross_program(
    question: str,
    student_profile: Dict[str, Any],
    pa_json: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """
    Use your LoRA-fine-tuned College Advising Agent (CAA) model
    to reason about cross-program equivalence, transfer, or double-count rules.
    """
    profile_str = json.dumps(student_profile, indent=2, ensure_ascii=False)
    pa_part = f"\nPROGRAM AGENT RESULT:\n{json.dumps(pa_json, indent=2, ensure_ascii=False)}" if pa_json else ""

    prompt = f"""{CAA_SYSTEM}

STUDENT PROFILE:
{profile_str}

QUESTION:
{question}

{pa_part}

Return JSON only according to schema.
"""

    debug_log("Generated prompt:")
    debug_log(prompt[:600] + ("..." if len(prompt) > 600 else ""))

    try:
        raw_output = call_mlx_generate(prompt)
    except Exception as e:
        debug_log(f"Error during LoRA call: {e}")
        return {"type": "error", "message": str(e)}

    try:
        parsed = json.loads(raw_output)
        if isinstance(parsed, dict):
            return parsed
        return {
            "type": "raw",
            "text": raw_output,
            "note": "Model returned valid JSON but not a dictionary.",
        }
    except Exception:
        return {
            "type": "raw",
            "text": raw_output,
            "note": "⚠️ Model output not valid JSON; showing raw text.",
        }
