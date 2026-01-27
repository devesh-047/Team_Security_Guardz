import google.generativeai as genai
import os

# Configure the API key using the environment variable
genai.configure(api_key="AIzaSyDj6yIEa1XXqyekCL973Ya-kSRLmORJxcc")

# Specify the model
model = genai.GenerativeModel("gemini-2.5-flash")


# Generate content
response = model.generate_content("Explain how AI works in a few words")

# Print the response
print(response.text)
