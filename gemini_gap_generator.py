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

topics = """
Artificial Intelligence
Machine Learning
Deep Learning
Explainable AI
Cybersecurity
Graph Neural Networks
Quantum Computing
Computer Vision
Robotics
Edge Computing
"""

prompt = f"""
Using these related research topics:

{topics}

Generate:

1. Research Gap
2. Research Direction
3. Novelty Score out of 100
"""

response = model.generate_content(prompt)

print(response.text)