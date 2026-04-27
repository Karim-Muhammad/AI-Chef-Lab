from abc import ABC, abstractmethod
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

class LLMProviderStrategy(ABC):
    @abstractmethod
    def get_llm(self, temperature: float):
        pass

class GeminiProviderStrategy(LLMProviderStrategy):
    def get_llm(self, temperature: float):
        return ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=temperature)

class OpenAIProviderStrategy(LLMProviderStrategy):
    def get_llm(self, temperature: float):
        return ChatOpenAI(model="gpt-4o-mini", temperature=temperature)

class LLMService:
    def __init__(self, provider_name: str):
        self.strategy = self._get_strategy(provider_name)

    def _get_strategy(self, provider_name: str) -> LLMProviderStrategy:
        if provider_name == "openai":
            return OpenAIProviderStrategy()
        return GeminiProviderStrategy()

    def get_llm(self, temperature: float):
        return self.strategy.get_llm(temperature)

    def reconstruct_messages(self, history: list, detail_level: str):
        langchain_messages = [SystemMessage(content=self.get_system_prompt(detail_level))]
        for msg in history:
            if msg["role"] == "user":
                langchain_messages.append(HumanMessage(content=msg["content"]))
            elif msg["role"] == "ai":
                langchain_messages.append(AIMessage(content=msg["content"]))
        return langchain_messages

    @staticmethod
    def get_system_prompt(detail_level: str) -> str:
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
