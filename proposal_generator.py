import google.generativeai as genai
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Retrieve API key securely
API_KEY = os.getenv("GEMINI_API_KEY")

# Check whether API key is available
if not API_KEY:
    raise ValueError("GEMINI_API_KEY not found in .env file")

# Configure Gemini AI
genai.configure(api_key=API_KEY)

model = genai.GenerativeModel("gemini-2.5-flash")

topic = input("Enter Research Area: ")

prompt = f"""
Generate a mini research proposal on:

{topic}

Include:

1. Title
2. Abstract
3. Problem Statement
4. Objectives
5. Methodology
6. Expected Outcomes
7. Future Scope
"""

response = model.generate_content(prompt)

print(response.text)