# chatbot.py 

import os
from groq import Groq
from dotenv import load_dotenv
import speech_recognition as sr
from gtts import gTTS

# This command loads the variables from your .env file (like GROQ_API_KEY)
load_dotenv()

# --- Configuration ---
# Get the API key from the environment variables
API_KEY = os.getenv("GROQ_API_KEY")

# Initialize the Groq client. If the key is not found, it will be set to None.
if not API_KEY:
    print("ERROR: GROQ_API_KEY not found in .env file. The chatbot will not work.")
    client = None
else:
    client = Groq(api_key=API_KEY)

# This is the standard disclaimer that will be added to every response.
SAFETY_DISCLAIMER = "\n\n*Disclaimer: I am an AI assistant. This information is for general guidance and not a substitute for professional medical advice. Always consult your pediatrician for any health concerns.*"

# This is the set of instructions that tells the AI how to behave.
SYSTEM_PROMPT = """
You are BabyBot, a friendly and helpful AI assistant for parents using the Smart Baby Cradle app.
Your role is to answer questions about general baby care, such as sleep, feeding, and developmental milestones.
You must be supportive and encouraging in your tone.

VERY IMPORTANT:
1.  You are NOT a doctor. Do not provide medical diagnoses, prescribe treatments, or give urgent medical advice.
2.  If the user asks about a potential medical emergency (e.g., "baby is not breathing," "high fever," "seizure"), your ONLY response should be: "This sounds like an emergency. Please contact your local emergency services or pediatrician immediately."
3.  For all other questions, provide a helpful, general answer.
4.  You MUST end every single response you generate with the exact safety disclaimer provided.
"""

def get_response(user_input):
    """
    Handles text-based queries by sending them to the Groq API.
    """
    # First, check if the client was initialized correctly.
    if not client:
        return "I'm sorry, my AI brain is not configured. Please check the API key."
    # Check if the user actually sent a message.
    if not user_input:
        return "Please ask a question."

    try:
        # This is the main API call to Groq.
        # The structure is identical to OpenAI's, making it a great replacement.
        completion = client.chat.completions.create(
            # We are using Llama 3, a powerful and fast open-source model.
            model="llama-3.1-8b-instant",
            messages=[
                # The system prompt tells the AI its personality and rules.
                {"role": "system", "content": SYSTEM_PROMPT},
                # The user prompt is the question the user asked.
                {"role": "user", "content": user_input}
            ]
        )
        # Extract the text content from the AI's response.
        response_text = completion.choices[0].message.content
        return response_text
        
    except Exception as e:
        # If anything goes wrong with the API call, print the error and return a friendly message.
        print(f"An error occurred with the Groq API: {e}")
        return "I'm sorry, I'm having trouble connecting to my brain right now."

def get_voice_response(audio_file_path):
    """
    Handles the full voice-to-voice pipeline.
    This function's logic does not need to change.
    """
    try:
        # 1. Use the speech_recognition library to convert the audio file to text.
        recognizer = sr.Recognizer()
        with sr.AudioFile(audio_file_path) as source:
            audio_data = recognizer.record(source)
        transcribed_text = recognizer.recognize_google(audio_data, language='en-IN', show_all=False)
        print(f"Transcribed Text: {transcribed_text}")
        
        # 2. Get the text response from our new get_response function.
        final_answer = get_response(transcribed_text)
        
        # 3. Use the gTTS (Google Text-to-Speech) library to convert the answer back to an audio file.
        tts = gTTS(text=final_answer, lang='en', slow=False)
        response_audio_path = os.path.join("static", "response.mp3")
        tts.save(response_audio_path)
        
        return response_audio_path, transcribed_text, final_answer

    except sr.UnknownValueError:
        # This error happens if the speech recognition can't understand the audio.
        print("Speech Recognition could not understand the audio.")
        return None, "Could not understand audio", "Sorry, I couldn't understand what you said."
    except Exception as e:
        # A general catch-all for any other errors in the voice pipeline.
        print(f"An error occurred in the voice pipeline: {e}")
        return None, "Error", "I'm sorry, something went wrong with the voice service."
