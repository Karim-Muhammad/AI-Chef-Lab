import json
import base64
from django.shortcuts import render
from django.template.loader import render_to_string
from django.http import HttpResponse, StreamingHttpResponse
from django.views.decorators.http import require_http_methods
from dotenv import load_dotenv

from .services.llm_service import LLMService
from langchain_core.messages import BaseMessage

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
    if "chat_summary" not in request.session:
        request.session["chat_summary"] = ""
    
    # Add new user message to session
    history = request.session["chat_history"]
    history.append({
        "role": "user",
        "content": content
    })
    
    request.session["chat_history"] = history
    request.session.modified = True

    # Initialize LLM Service
    llm_service = LLMService(provider_name=provider, temperature=temperature)

    # Reconstruct LangChain messages from session
    langchain_messages = llm_service.reconstruct_messages(history)
    summary = request.session.get("chat_summary", "")

    def stream_response():
        # First yield the user message HTML
        user_msg_html = render_to_string("chef/partials/chat_message.html", {
            "user_message": user_message,
            "has_image": bool(image_file),
            "is_user": True
        })
        yield json.dumps({"type": "user_message", "html": user_msg_html}) + "\n"

        ai_text = ""
        started = False
        new_summary = summary
        final_history = history.copy()

        # Stream from LangGraph
        # We use stream_mode=["messages", "updates"] to get both token chunks and state updates (like new summary)
        for mode, data in llm_service.app.stream(
            {"messages": langchain_messages, "summary": summary},
            stream_mode=["messages", "updates"]
        ):
            if mode == "messages":
                msg, metadata = data
                if isinstance(msg, BaseMessage) and msg.content and metadata.get("langgraph_node") == "agent":
                    if not started:
                        yield json.dumps({"type": "message_start"}) + "\n"
                        started = True
                    yield json.dumps({"type": "chunk", "text": msg.content}) + "\n"
                    ai_text += msg.content
            elif mode == "updates":
                # Handle updates from the summarize node
                if "summarize" in data:
                    new_summary = data["summarize"].get("summary", new_summary)
                    # The summarize node also returns messages to delete, but for our simple dict history,
                    # we can just keep the last few messages or clear it out.
                    # To keep it simple, we just keep the last 4 messages if summarization happened.
                    if len(final_history) > 4:
                        final_history = final_history[-4:]

        if not started and ai_text:
            yield json.dumps({"type": "message_start"}) + "\n"
            yield json.dumps({"type": "chunk", "text": ai_text}) + "\n"

        yield json.dumps({"type": "done"}) + "\n"

        # Save AI response to history
        final_history.append({
            "role": "ai",
            "content": ai_text
        })
        request.session["chat_history"] = final_history
        request.session["chat_summary"] = new_summary
        request.session.save()

    return StreamingHttpResponse(stream_response(), content_type="application/x-ndjson")
