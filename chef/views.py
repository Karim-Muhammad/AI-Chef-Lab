import json
import base64
from django.shortcuts import render
from django.template.loader import render_to_string
from django.http import HttpResponse, StreamingHttpResponse
from django.views.decorators.http import require_http_methods
from dotenv import load_dotenv

from .services.llm_service import LLMService

# Initialize environment
load_dotenv()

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
    provider = request.POST.get("provider", "gemini")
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

    # Initialize LLM Service
    llm_service = LLMService(provider_name=provider)
    llm = llm_service.get_llm(temperature)

    # Reconstruct LangChain messages from session
    langchain_messages = llm_service.reconstruct_messages(history, detail_level)

    def stream_response():
        # First yield the user message HTML
        user_msg_html = render_to_string("chef/partials/chat_message.html", {
            "user_message": user_message,
            "has_image": bool(image_file),
            "is_user": True
        })
        yield json.dumps({"type": "user_message", "html": user_msg_html}) + "\n"

        buffer = ""
        determined = False
        is_json_response = False
        ai_text = ""

        # Use llm.stream for streaming chunks
        for chunk in llm.stream(langchain_messages):
            text = chunk.content
            ai_text += text
            
            if not determined:
                buffer += text
                if len(buffer) >= 15:
                    determined = True
                    cleaned = buffer.strip()
                    if cleaned.startswith("[") or cleaned.startswith("```json"):
                        is_json_response = True
                    else:
                        # Yield the start of the message and initial chunk
                        yield json.dumps({"type": "message_start"}) + "\n"
                        yield json.dumps({"type": "chunk", "text": buffer}) + "\n"
            else:
                if is_json_response:
                    buffer += text
                else:
                    yield json.dumps({"type": "chunk", "text": text}) + "\n"
        
        if not determined:
            # Response was very short
            cleaned = buffer.strip()
            if cleaned.startswith("[") or cleaned.startswith("```json"):
                is_json_response = True
            else:
                yield json.dumps({"type": "message_start"}) + "\n"
                yield json.dumps({"type": "chunk", "text": buffer}) + "\n"

        if is_json_response:
            # Full response is in buffer
            cleaned_text = buffer.strip()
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
                    recipes_html = render_to_string("chef/partials/recipe_cards.html", {
                        "meals": parsed_json
                    })
                    yield json.dumps({"type": "recipes", "html": recipes_html}) + "\n"
                else:
                    yield json.dumps({"type": "message_start"}) + "\n"
                    yield json.dumps({"type": "chunk", "text": buffer}) + "\n"
            except json.JSONDecodeError:
                yield json.dumps({"type": "message_start"}) + "\n"
                yield json.dumps({"type": "chunk", "text": buffer}) + "\n"

        yield json.dumps({"type": "done"}) + "\n"

        # Save AI response to history directly to DB
        history.append({
            "role": "ai",
            "content": ai_text
        })
        request.session["chat_history"] = history
        request.session.save()

    return StreamingHttpResponse(stream_response(), content_type="application/x-ndjson")
