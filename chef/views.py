import json

from django.http import JsonResponse
from django.shortcuts import render
from django.views.decorators.http import require_http_methods
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage

llm = None  # set on first POST so imports work without OPENAI_API_KEY

# Same format as your AI Chef LangChain script (chef.ipynb) — return JSON only, no markdown.
SYSTEM_PROMPT = """
You are a chef.

Give meals based on ingredients.
Return JSON only. No markdown.

Format:
[
  {
    "name": "",
    "cooking_time": 0,
    "servings": 0,
    "ingredients": [
      {"name": "", "status": "available or missing"}
    ],
    "instructions": []
  ]
]
""".strip()


@require_http_methods(["GET", "POST"])
def chef_view(request):
    global llm
    if request.method == "GET":
        return render(request, "chef/index.html")

    if llm is None:
        load_dotenv()
        llm = init_chat_model("gpt-4o-mini", temperature=0.7)

    # POST: stream model output, then parse JSON (string cleanup with simple replace, no extra helpers)
    data = json.loads(request.body)
    ingredients = (data.get("ingredients") or "").strip()
    if not ingredients:
        return JsonResponse(
            {"error": "Add at least one ingredient."},
            status=400,
        )

    text_block = (
        SYSTEM_PROMPT
        + "\n\nHere are the available ingredients: "
        + ingredients
    )
    message = HumanMessage(content=text_block)
    full_response = ""
    for chunk in llm.stream([message]):
        if chunk.content:
            full_response += chunk.content

    cleaned = full_response
    cleaned = cleaned.replace("```json", "")
    cleaned = cleaned.replace("```", "")
    cleaned = cleaned.strip()

    try:
        result = json.loads(cleaned)
    except json.JSONDecodeError:
        return JsonResponse(
            {
                "error": "The model did not return valid JSON. Try again.",
                "raw": full_response,
            },
            status=500,
        )

    return JsonResponse(result, safe=False)
