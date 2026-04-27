import json
import base64
from django.shortcuts import render
from django.http import HttpResponse
from django.views.decorators.http import require_http_methods
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

# Initialize environment
load_dotenv()

def get_system_prompt(detail_level):
    detail_instruction = "Be extremely concise and quick." if detail_level == "concise" else "Provide detailed explanations and friendly chef banter."
    return f"""You are a human-like AI Chef Assistant. You speak like a real chef 👨‍🍳.
Your goal is to guide the user step-by-step to a meal decision based on their ingredients.
NEVER skip steps. Use the "Bounce" method: ask clarifying questions to narrow down what they want (e.g., time available, dietary restrictions).
{detail_instruction}

CRITICAL:
1. When you are gathering information and discussing options, respond with normal conversational text.
2. Once the user agrees to a meal or a set of meals, you MUST output the final result strictly as a JSON array. 
When outputting the final recipe(s), DO NOT include any conversational text, markdown formatting (like ```json), or anything else. Just the raw JSON array.

The JSON format must exactly match this structure:
[
  {{
    "name": "Meal Name",
    "cooking_time": 30,
    "servings": 2,
    "ingredients": [
      {{"name": "Ingredient 1", "status": "available"}},
      {{"name": "Ingredient 2", "status": "missing"}}
    ],
    "instructions": ["Step 1...", "Step 2..."]
  }}
]"""

@require_http_methods(["GET"])
def index_view(request):
    # Initialize an empty chat history if not exists
    if "chat_history" not in request.session:
        request.session["chat_history"] = []
    return render(request, "chef/index.html")

@require_http_methods(["POST"])
def chat_view(request):
    # Extract form data
    user_message = request.POST.get("message", "").strip()
    temperature = float(request.POST.get("temperature", 0.7))
    detail_level = request.POST.get("detail_level", "detailed")
    image_file = request.FILES.get("image")

    # We need either text or an image
    if not user_message and not image_file:
        return HttpResponse("")

    # Build the content for the HumanMessage
    content = []
    if user_message:
        content.append({"type": "text", "text": user_message})
    
    # Handle Image Upload
    if image_file:
        image_data = image_file.read()
        base64_image = base64.b64encode(image_data).decode('utf-8')
        mime_type = image_file.content_type
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:{mime_type};base64,{base64_image}"}
        })

    # Prepare chat history for session storage
    if "chat_history" not in request.session:
        request.session["chat_history"] = []
    
    # Add new user message to session
    history = request.session["chat_history"]
    history.append({
        "role": "user",
        "content": content
    })
    
    # Keep only the last 10 messages to avoid context overflow and huge session cookies
    if len(history) > 10:
        history = history[-10:]
    
    request.session["chat_history"] = history
    request.session.modified = True

    # Initialize LLM with adjustable creativity (temperature)
    # Note: Using gemini-2.5-flash as the free alternative that supports vision.
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=temperature)

    # Reconstruct LangChain messages from session
    langchain_messages = [SystemMessage(content=get_system_prompt(detail_level))]
    for msg in history:
        if msg["role"] == "user":
            langchain_messages.append(HumanMessage(content=msg["content"]))
        elif msg["role"] == "ai":
            langchain_messages.append(AIMessage(content=msg["content"]))

    # Get response from LLM
    response = llm.invoke(langchain_messages)
    ai_text = response.content

    # Save AI response to history
    history.append({
        "role": "ai",
        "content": ai_text
    })
    request.session["chat_history"] = history
    request.session.modified = True

    # Check if the AI returned JSON (meaning it's the final recipe output)
    cleaned_text = ai_text.strip()
    # Handle cases where LLM still includes markdown despite instructions
    if cleaned_text.startswith("```json"):
        cleaned_text = cleaned_text[7:]
    if cleaned_text.startswith("```"):
        cleaned_text = cleaned_text[3:]
    if cleaned_text.endswith("```"):
        cleaned_text = cleaned_text[:-3]
    cleaned_text = cleaned_text.strip()

    try:
        parsed_json = json.loads(cleaned_text)
        if isinstance(parsed_json, list):
            context = {
                "user_message": user_message, 
                "has_image": bool(image_file),
                "meals": parsed_json
            }
            return render(request, "chef/partials/recipe_cards.html", context)
    except json.JSONDecodeError:
        pass # It's a normal chat message

    context = {
        "user_message": user_message,
        "has_image": bool(image_file),
        "ai_message": ai_text
    }
    return render(request, "chef/partials/chat_message.html", context)
