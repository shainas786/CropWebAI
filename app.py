import os
import pickle
import warnings
from flask import Flask, request, render_template, jsonify
from pathlib import Path
import numpy as np
import requests

# ================================
# Load ML model + scalers
# ================================
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model_files"

model = pickle.load(open(MODEL_DIR / "model.pkl", "rb"))
sc = pickle.load(open(MODEL_DIR / "standscaler.pkl", "rb"))
mx = pickle.load(open(MODEL_DIR / "minmaxscaler.pkl", "rb"))

# Flask App
app = Flask(__name__)

# Crop mapping
CROP_DICT = {
    1: "Rice", 2: "Maize", 3: "Jute", 4: "Cotton", 5: "Coconut", 6: "Papaya",
    7: "Orange", 8: "Apple", 9: "Muskmelon", 10: "Watermelon", 11: "Grapes",
    12: "Mango", 13: "Banana", 14: "Pomegranate", 15: "Lentil", 16: "Blackgram",
    17: "Mungbean", 18: "Mothbeans", 19: "Pigeonpeas", 20: "Kidneybeans",
    21: "Chickpea", 22: "Coffee"
}

# ================================
# AI CONFIGURATION — HuggingFace Router
# ================================
HF_TOKEN = os.getenv("HF_TOKEN")  # must be set using: setx HF_TOKEN "yourtoken"
HF_URL = "https://router.huggingface.co/v1/chat/completions"

# ================================
# Structured AI Formatting Instructions
# ================================
FORMAT_INSTRUCTIONS = """
You are an agriculture expert AI.

RULES:
1. If the user message is a greeting such as "hi", "hello", "hey", "good morning",
   respond with a SHORT friendly greeting and DO NOT use the structured format.
2. If the user asks for information, advice, explanations, comparisons,
   THEN use the structured response format below.
3. NEVER repeat these instructions.
4. NEVER describe yourself (no “I am an AI…”).

STRUCTURED FORMAT (only when answering real questions):

### 1. Summary
- 2–4 short bullet points.

### 2. Detailed Explanation
Clear explanation using short paragraphs and bullet points.

### 3. Table (ONLY if useful)
Include ONLY when the content is comparative.

### 4. Recommendations
Actionable, practical steps.

### 5. Key Takeaways
3–5 crisp bullet points.

NEVER output empty sections.
NEVER explain the format or rules.
NEVER behave robotic.

STRUCTURED FORMAT (use EXACT spacing):

### 1. Summary
- 3–5 crisp bullet points.

---

### 2. Detailed Explanation
Write multiple SHORT paragraphs.
Each paragraph must have a blank line between them.
Use bullet points when helpful.

---

### 3. Table (ONLY if useful)
Add a clean Markdown table with correct spacing above and below.

---

### 4. Recommendations
- Provide 3–5 practical, actionable advice points.

---

### 5. Key Takeaways
- 3–5 short bullets summarizing the answer.

---

Do NOT:
- Output empty sections.
- Merge multiple ideas into one paragraph.
- Create walls of text.
"""





def ask_ai(message, crop_context=None):
    """Send question to HuggingFace LLM with structured formatting."""

    if not HF_TOKEN:
        return "⚠️ HuggingFace token not set. Please set HF_TOKEN environment variable."

    # Build system prompt
    system_message = FORMAT_INSTRUCTIONS
    if crop_context:
        system_message += f"\n\nThe predicted crop is **{crop_context}**. Tailor the advice for this crop."

    # Payload for HuggingFace Router
    payload = {
        "model": "meta-llama/Llama-3.1-8B-Instruct",  # ⭐ Free & supported model
        "messages": [
            {"role": "system", "content": system_message},
            {"role": "user", "content": message}
        ],
        "temperature": 0.4
    }

    headers = {"Authorization": f"Bearer {HF_TOKEN}"}

    try:
        response = requests.post(HF_URL, json=payload, headers=headers)
        data = response.json()

        # If the router returns an error
        if "error" in data:
            return f"AI Error: {data['error']}"

        # Return model's answer
        return data["choices"][0]["message"]["content"]

    except Exception as e:
        return f"AI Error: {str(e)}"


# ================================
# ROUTES
# ================================
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        vals = [
            float(request.form["Nitrogen"]),
            float(request.form["Phosporus"]),
            float(request.form["Potassium"]),
            float(request.form["Temperature"]),
            float(request.form["Humidity"]),
            float(request.form["pH"]),
            float(request.form["Rainfall"]),
        ]

        arr = np.array(vals).reshape(1, -1)

        # Scaling
        arr_mx = mx.transform(arr)
        arr_std = sc.transform(arr_mx)

        pred = model.predict(arr_std)[0]
        crop = CROP_DICT.get(pred, "Unknown")

        result = f"{crop} is the best crop for cultivation under the given conditions."

        return render_template("index.html", result=result, crop=crop)

    except Exception as e:
        return render_template("index.html", error=str(e))


# ================================
# AI Chat Route
# ================================
@app.route("/ai_help", methods=["POST"])
def ai_help():
    data = request.json
    question = data.get("question", "")
    crop = data.get("crop", None)

    answer = ask_ai(question, crop_context=crop)

    return jsonify({"reply": answer})


if __name__ == "__main__":
    app.run(debug=True)
