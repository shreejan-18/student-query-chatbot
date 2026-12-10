"""
app.py
------
Flask web server and REST API for the AI Student Query Chatbot.
Serves a mobile-responsive chat interface at '/' and exposes JSON endpoints
at '/chat' (POST) and '/health' (GET).
"""

import random
import re
import string
import joblib
import nltk
from flask import Flask, jsonify, render_template_string, request
from nltk.corpus import stopwords

# Initialize stopwords for inference-time preprocessing
nltk.download("stopwords", quiet=True)
STOP_WORDS = set(stopwords.words("english"))

app = Flask(__name__)

# Load serialized NLP pipeline and response dictionary
MODEL_PATH = "chatbot_model.joblib"
artifacts = joblib.load(MODEL_PATH)
pipeline = artifacts["pipeline"]
response_map = artifacts["response_map"]

# Minimum probability score required to accept a predicted intent
CONFIDENCE_THRESHOLD = 0.28


def clean_text(text: str) -> str:
    """
    Apply identical normalization to incoming user queries as used during training.

    Args:
        text (str): Raw query string submitted by the user.

    Returns:
        str: Normalized query string.
    """
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()
    tokens = [word for word in text.split() if word not in STOP_WORDS]
    return " ".join(tokens) if tokens else text


def get_bot_reply(user_message: str) -> tuple[str, str, float]:
    """
    Predict intent for a user message and select an appropriate response.

    Args:
        user_message (str): Raw user message.

    Returns:
        tuple[str, str, float]: (bot_reply, predicted_intent, confidence_score)
    """
    cleaned = clean_text(user_message)
    probabilities = pipeline.predict_proba([cleaned])[0]
    best_idx = probabilities.argmax()
    confidence = float(probabilities[best_idx])
    predicted_intent = str(pipeline.classes_[best_idx])

    if confidence < CONFIDENCE_THRESHOLD:
        fallback_msg = (
            "I'm not sure I understood that. Please ask about admissions, "
            "courses, fees, internships, or placements."
        )
        return fallback_msg, "fallback", round(confidence, 2)

    reply = random.choice(response_map[predicted_intent])
    return reply, predicted_intent, round(confidence, 2)


# Mobile-responsive HTML/CSS/JS client connected to POST /chat
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0" />
  <title>AI Student Query Assistant</title>
  <style>
    * { box-sizing: border-box; }
    body {
      font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: #f0f4f8;
      margin: 0;
      display: flex;
      justify-content: center;
      align-items: center;
      min-height: 100dvh;
    }
    .chat-container {
      width: 100%;
      max-width: 460px;
      height: 100dvh;
      max-height: 700px;
      background: #ffffff;
      display: flex;
      flex-direction: column;
      overflow: hidden;
      box-shadow: 0 10px 30px rgba(15, 23, 42, 0.12);
    }
    @media (min-width: 500px) {
      .chat-container {
        height: 88dvh;
        border-radius: 16px;
      }
    }
    .header {
      background: #1e3a8a;
      color: #ffffff;
      padding: 16px 18px;
      font-weight: 600;
      font-size: 1.05rem;
      flex-shrink: 0;
    }
    .header span {
      display: block;
      font-size: 0.78rem;
      font-weight: 400;
      opacity: 0.85;
      margin-top: 3px;
    }
    .messages {
      flex: 1;
      padding: 16px;
      overflow-y: auto;
      display: flex;
      flex-direction: column;
      gap: 10px;
    }
    .msg {
      max-width: 82%;
      padding: 10px 14px;
      border-radius: 14px;
      font-size: 0.93rem;
      line-height: 1.45;
      word-wrap: break-word;
    }
    .bot {
      background: #e2e8f0;
      color: #0f172a;
      align-self: flex-start;
      border-bottom-left-radius: 4px;
    }
    .user {
      background: #2563eb;
      color: #ffffff;
      align-self: flex-end;
      border-bottom-right-radius: 4px;
    }
    .meta {
      font-size: 0.7rem;
      color: #475569;
      margin-top: 4px;
    }
    .quick-chips {
      display: flex;
      gap: 8px;
      padding: 10px 14px;
      overflow-x: auto;
      background: #f8fafc;
      border-top: 1px solid #e2e8f0;
      flex-shrink: 0;
      -webkit-overflow-scrolling: touch;
    }
    .chip {
      background: #dbeafe;
      color: #1d4ed8;
      border: none;
      border-radius: 999px;
      padding: 6px 12px;
      font-size: 0.8rem;
      font-weight: 500;
      cursor: pointer;
      white-space: nowrap;
    }
    .chip:hover { background: #bfdbfe; }
    .input-area {
      display: flex;
      border-top: 1px solid #e2e8f0;
      padding: 10px 12px;
      gap: 8px;
      background: #ffffff;
      flex-shrink: 0;
    }
    input {
      flex: 1;
      border: 1px solid #cbd5e1;
      border-radius: 10px;
      padding: 10px 12px;
      font-size: 1rem;
      outline: none;
    }
    input:focus { border-color: #2563eb; }
    button.send {
      background: #2563eb;
      color: #ffffff;
      border: none;
      border-radius: 10px;
      padding: 0 18px;
      font-size: 0.95rem;
      font-weight: 600;
      cursor: pointer;
    }
    button.send:hover { background: #1d4ed8; }
  </style>
</head>
<body>
  <div class="chat-container">
    <div class="header">
      AI Student Query Assistant
      <span>Admissions • Courses • Fees • Internships • Placements</span>
    </div>
    <div class="messages" id="messages">
      <div class="msg bot">Hello! Ask me anything about college admissions, courses, fees, internships, or placements.</div>
    </div>
    <div class="quick-chips">
      <button class="chip" onclick="sendQuick('How do I apply for admission?')">Admissions</button>
      <button class="chip" onclick="sendQuick('What courses do you offer?')">Courses</button>
      <button class="chip" onclick="sendQuick('What is the fee structure?')">Fees</button>
      <button class="chip" onclick="sendQuick('Does the college provide internships?')">Internships</button>
      <button class="chip" onclick="sendQuick('What is the average placement package?')">Placements</button>
    </div>
    <div class="input-area">
      <input type="text" id="userInput" placeholder="Ask a question..." onkeydown="if(event.key==='Enter') sendMessage()" />
      <button class="send" onclick="sendMessage()">Send</button>
    </div>
  </div>

  <script>
    function addMessage(text, sender, meta = "") {
      const box = document.getElementById("messages");
      const div = document.createElement("div");
      div.className = `msg ${sender}`;
      div.innerHTML = text + (meta ? `<div class="meta">${meta}</div>` : "");
      box.appendChild(div);
      box.scrollTop = box.scrollHeight;
    }

    function sendQuick(text) {
      document.getElementById("userInput").value = text;
      sendMessage();
    }

    async function sendMessage() {
      const input = document.getElementById("userInput");
      const text = input.value.trim();
      if (!text) return;

      addMessage(text, "user");
      input.value = "";

      try {
        const response = await fetch("/chat", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ message: text })
        });
        const data = await response.json();
        if (!response.ok) {
          addMessage(data.error || "Something went wrong.", "bot");
          return;
        }
        addMessage(data.reply, "bot", `Intent: ${data.intent} (${Math.round(data.confidence * 100)}%)`);
      } catch (err) {
        addMessage("Unable to reach server. Please ensure the backend API is running.", "bot");
      }
    }
  </script>
</body>
</html>
"""


@app.route("/", methods=["GET"])
def home():
    """Render the mobile-responsive chatbot web interface."""
    return render_template_string(HTML_TEMPLATE)


@app.route("/chat", methods=["POST"])
def chat():
    """
    REST API endpoint to process student queries and return JSON responses.
    Expects JSON payload: {"message": "<query>"}
    """
    payload = request.get_json(silent=True) or {}
    user_message = payload.get("message", "").strip()

    if not user_message:
        return jsonify({"error": "Message field cannot be empty."}), 400

    reply, intent, confidence = get_bot_reply(user_message)
    return jsonify({
        "reply": reply,
        "intent": intent,
        "confidence": confidence,
    }), 200


@app.route("/health", methods=["GET"])
def health():
    """Health-check endpoint verifying API and model availability."""
    return jsonify({"status": "healthy", "intents_loaded": len(response_map)}), 200


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
