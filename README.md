# AI Chatbot for Student Queries (Minor Project)

An NLP-powered conversational assistant designed to answer student queries 24/7 across five core college domains: **Admissions, Courses, Fees, Internships, and Placements**.

## Features
- **Intent Classification Pipeline:** Uses text normalization, NLTK stopword removal, TF-IDF vectorization (unigrams & bigrams), and Logistic Regression to classify user queries.
- **Confidence-Based Fallback:** Automatically detects low-confidence inputs and prompts users with supported query topics.
- **REST API Backend:** Exposes `/chat` (`POST`) and `/health` (`GET`) JSON endpoints via Flask.
- **Mobile-Responsive Web Interface:** Clean, adaptive chat UI with quick-topic chips optimized for both desktop and mobile viewports.

## Project Structure
```text
student-query-chatbot/
├── README.md
├── requirements.txt
├── data/
│   └── college_faq.json
├── train.py
└── app.py
