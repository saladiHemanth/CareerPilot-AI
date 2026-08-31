import os
import json

from flask import Flask, render_template, request
from PyPDF2 import PdfReader
from dotenv import load_dotenv
from google import genai


load_dotenv()

app = Flask(__name__)

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    print("ERROR: GEMINI_API_KEY is missing from .env")
    client = None
else:
    client = genai.Client(api_key=API_KEY)


MODEL_NAME = "gemini-3.6-flash"


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/analyze", methods=["POST"])
def analyze():

    resume = request.files.get("resume")
    target_role = request.form.get("target_role")

    if not resume:
        return "Please upload a resume."

    # ----------------------------------------
    # Extract resume text
    # ----------------------------------------

    try:

        reader = PdfReader(resume)

        resume_text = ""

        for page in reader.pages:

            text = page.extract_text()

            if text:
                resume_text += text + "\n"

    except Exception as error:

        return f"Could not read the PDF: {error}"

    if not resume_text.strip():

        return "Could not extract text from this PDF."

    resume_text = resume_text[:20000]


    # ----------------------------------------
    # Check API
    # ----------------------------------------

    if not client:

        return """
        <h2>Gemini API key not configured.</h2>
        <p>Check your .env file.</p>
        """


    # ----------------------------------------
    # AI prompt
    # ----------------------------------------

    prompt = f"""
You are CareerPilot AI, an AI career assistant designed for
college students and fresh graduates.

Analyze the following resume for the target career.

TARGET CAREER:
{target_role}

RESUME:
{resume_text}

Provide a realistic career-readiness assessment.

IMPORTANT:

- Only identify skills actually supported by the resume.
- Do not invent experience.
- Identify important missing skills for the target role.
- Give a job-readiness score from 0 to 100.
- Explain the score.
- Identify strengths.
- Create a practical learning roadmap.
- Recommend suitable projects.
- Recommend interview preparation topics.
- Keep recommendations suitable for a college student/fresher.

Return ONLY valid JSON using exactly these fields:

{{
    "career_summary": "short assessment",
    "skills": ["skill1", "skill2"],
    "missing_skills": ["skill1", "skill2"],
    "job_readiness_score": 50,
    "score_reason": "reason",
    "strengths": ["strength1", "strength2"],
    "roadmap": ["step1", "step2", "step3"],
    "recommended_projects": ["project1", "project2"],
    "interview_topics": ["topic1", "topic2"]
}}
"""


    # ----------------------------------------
    # Call Gemini Interactions API
    # ----------------------------------------

    try:

        interaction = client.interactions.create(
            model=MODEL_NAME,
            input=prompt
        )

        ai_text = interaction.output_text

        print("\n========== GEMINI RESPONSE ==========\n")
        print(ai_text)
        print("\n=====================================\n")


        # Remove accidental markdown fences
        ai_text = ai_text.strip()

        if ai_text.startswith("```json"):
            ai_text = ai_text[7:]

        if ai_text.startswith("```"):
            ai_text = ai_text[3:]

        if ai_text.endswith("```"):
            ai_text = ai_text[:-3]

        ai_text = ai_text.strip()


        ai_result = json.loads(ai_text)


    except Exception as error:

        print("Gemini error:", error)

        return f"""
        <h2>AI analysis failed.</h2>

        <p>
        Gemini returned an error while analyzing the resume.
        </p>

        <pre>{error}</pre>
        """


    # ----------------------------------------
    # Render results
    # ----------------------------------------

    return render_template(
        "analysis.html",
        target_role=target_role,
        analysis=ai_result
    )


# ---------------------------------------------------------
# Mock Interview
# ---------------------------------------------------------

@app.route("/interview")
def interview():

    target_role = request.args.get("role", "Software Developer")

    if not client:
        return "Gemini API key is not configured."

    prompt = f"""
Generate ONE short technical interview question for an entry-level
{target_role} candidate.

Return only the question.
"""

    try:

        print("Generating interview question...")

        interaction = client.interactions.create(
            model=MODEL_NAME,
            input=prompt
        )

        question = interaction.output_text.strip()

        print("Question generated:", question)

        return render_template(
            "interview.html",
            target_role=target_role,
            question=question
        )

    except Exception as error:

        print("Interview error:", error)

        return f"""
        <h2>Interview generation failed</h2>
        <pre>{error}</pre>
        """

# ---------------------------------------------------------
# Evaluate Interview Answer
# ---------------------------------------------------------

@app.route("/evaluate", methods=["POST"])
def evaluate():

    target_role = request.form.get("target_role", "Software Developer")
    question = request.form.get("question", "")
    answer = request.form.get("answer", "")

    if not answer.strip():
        return "Please provide an answer."

    prompt = f"""
You are an expert technical interviewer.

Target role:
{target_role}

Interview question:
{question}

Student answer:
{answer}

Evaluate the student's answer for an entry-level software developer.

Give:
1. Score out of 10
2. What was done well
3. What needs improvement
4. A better answer
5. One interview tip

Keep the feedback clear and concise.
Return the evaluation as plain text.
"""

    try:

        print("Evaluating interview answer...")

        interaction = client.interactions.create(
            model=MODEL_NAME,
            input=prompt
        )

        feedback = interaction.output_text.strip()

        print("Evaluation received.")

        return render_template(
            "evaluation.html",
            target_role=target_role,
            question=question,
            answer=answer,
            feedback=feedback
        )

    except Exception as error:

        print("Interview evaluation error:", error)

        return f"""
        <h2>Could not evaluate the answer.</h2>
        <pre>{error}</pre>
        """

# ---------------------------------------------------------
# Run Flask
# ---------------------------------------------------------

if __name__ == "__main__":

    app.run(debug=True)