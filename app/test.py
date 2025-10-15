import google.generativeai as genai
import os

genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

# List all available models
for model in genai.list_models():
    print(model)
