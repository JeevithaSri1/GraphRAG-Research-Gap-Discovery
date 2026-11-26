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

# List available Gemini models
for m in genai.list_models():
    print(m.name)