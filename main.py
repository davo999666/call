from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import openai
import os
import json
from dotenv import load_dotenv

load_dotenv()  # load variables from .env
openai.api_key = os.getenv("OPENAI_API_KEY")

app = FastAPI(title="Clinic Phone Assistant AI")

class TranscriptRequest(BaseModel):
    transcript: str

@app.post("/analyze")
async def analyze_transcript(request: TranscriptRequest):
    transcript = request.transcript

    prompt = f"""
    Extract structured information from this clinic call transcript:

    Transcript: "{transcript}"

    Output JSON with keys:
    - intent (appointment_booking, prescription_refill, billing_question, urgent_medical_issue)
    - name
    - dob (YYYY-MM-DD)
    - phone
    - summary (brief reason for call)
    - urgency (high, medium, low)
    """

    try:
        response = openai.chat.completions.create(
            model="gpt-4",
            messages=[{"role": "user", "content": prompt}],
            temperature=0
        )

        # Correct: access .content attribute
        result_text = response.choices[0].message.content.strip()

        try:
            result_json = json.loads(result_text)
        except json.JSONDecodeError:
            return {"error": "Invalid JSON from AI", "raw": result_text}

        return result_json

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
