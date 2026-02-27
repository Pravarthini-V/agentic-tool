



!pip install langchain langgraph langchain-groq

from google.colab import userdata
import os

groq_api_key = userdata.get("GROQ_API_KEY")
os.environ["GROQ_API_KEY"] = groq_api_key

print("API Key loaded successfully!")

from langchain.chat_models import init_chat_model
from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_core.tools import tool
from langgraph.prebuilt import ToolNode, tools_condition
from datetime import datetime

class State(TypedDict):
    messages: Annotated[list, add_messages]

@tool
def get_weather(city: str) -> str:
    '''Get current weather for a city
    :param city: Name of the city
    :return: Weather description
    '''
    weather = {
        "london": "15°C, cloudy",
        "paris": "18°C, sunny",
        "new york": "22°C, clear",
        "tokyo": "20°C, rainy",
        "mumbai": "32°C, humid",
        "delhi": "28°C, hazy",
        "berlin": "14°C, partly cloudy"
    }
    return weather.get(city.lower(), f"Weather data not available for {city}")

@tool
def convert_currency(amount: float, from_curr: str, to_curr: str) -> str:
    '''Convert currency from one to another
    :param amount: Amount to convert
    :param from_curr: Source currency (USD, EUR, GBP, INR, JPY)
    :param to_curr: Target currency
    :return: Converted amount
    '''
    rates = {"USD": 1.0, "EUR": 0.92, "GBP": 0.79, "INR": 83.12, "JPY": 151.23}

    if from_curr.upper() in rates and to_curr.upper() in rates:
        converted = amount * rates[to_curr.upper()] / rates[from_curr.upper()]
        return f"{amount} {from_curr.upper()} = {converted:.2f} {to_curr.upper()}"
    return "Currency not supported"

@tool
def calculate_bmi(weight: float, height: float) -> str:
    '''Calculate BMI from weight (kg) and height (m)
    :param weight: Weight in kilograms
    :param height: Height in meters
    :return: BMI value and category
    '''
    bmi = weight / (height * height)

    if bmi < 18.5:
        category = "Underweight"
    elif bmi < 25:
        category = "Normal weight"
    elif bmi < 30:
        category = "Overweight"
    else:
        category = "Obese"

    return f"BMI: {bmi:.1f} - {category}"


@tool
def translate_word(word: str, language: str) -> str:

    translations = {
        "hello": {"spanish": "hola", "french": "bonjour", "german": "hallo", "hindi": "namaste"},
        "thank you": {"spanish": "gracias", "french": "merci", "german": "danke", "hindi": "dhanyavaad"},
        "goodbye": {"spanish": "adiós", "french": "au revoir", "german": "auf wiedersehen", "hindi": "alvida"},
        "good morning": {"spanish": "buenos días", "french": "bonjour", "german": "guten morgen", "hindi": "suprabhat"}
    }

    word_lower = word.lower()
    if word_lower in translations and language.lower() in translations[word_lower]:
        return translations[word_lower][language.lower()]
    return f"Translation not available for '{word}' in {language}"


@tool
def get_age(birth_year: int) -> str:
    '''Calculate age from birth year
    :param birth_year: Year of birth
    :return: Current age
    '''
    current_year = datetime.now().year
    age = current_year - birth_year

    if age < 0:
        return "Invalid birth year"
    elif age == 0:
        return "Less than 1 year old"
    else:
        return f"{age} years old"

tools = [get_weather, convert_currency, calculate_bmi, translate_word, get_age]

print("Initializing LLM...")
llm = init_chat_model("groq:qwen/qwen3-32b")
llm_with_tools = llm.bind_tools(tools)
print("LLM initialized successfully!")

def chatbot(state: State):
    return {"messages": [llm_with_tools.invoke(state["messages"])]}

print("Building graph...")
graph_builder = StateGraph(State)
graph_builder.add_node("chatbot", chatbot)
graph_builder.add_node("tools", ToolNode(tools=tools))
graph_builder.add_conditional_edges("chatbot", tools_condition)
graph_builder.add_edge("tools", "chatbot")
graph_builder.add_edge(START, "chatbot")

graph = graph_builder.compile()
print("Graph built successfully!")
print("=" * 50)
print("✅ All tools are ready!")
print("Tools available: Weather, Currency, BMI, Translator, Age")
print("=" * 50)

test_queries = [
    "What's the weather in London?",
    "Convert 100 USD to EUR",
    "Calculate BMI for weight 70kg and height 1.75m",
    "Translate 'hello' to spanish",
    "Calculate age for birth year 1990"
]

print("🔧 TESTING ALL 5 TOOLS")
print("=" * 50)

for query in test_queries:
    print(f"\n Question: {query}")
    result = graph.invoke({"messages": [{"role": "user", "content": query}]})
    print(f" Answer: {result['messages'][-1].content}")
    print("-" * 40)
