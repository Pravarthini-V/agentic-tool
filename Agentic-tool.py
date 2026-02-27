

import numpy as np
import IPython.display as display
from matplotlib import pyplot as plt
import io
import base64

ys = 200 + np.random.randn(100)
x = [x for x in range(len(ys))]

fig = plt.figure(figsize=(4, 3), facecolor='w')
plt.plot(x, ys, '-')
plt.fill_between(x, ys, 195, where=(ys > 195), facecolor='g', alpha=0.6)
plt.title("Sample Visualization", fontsize=10)

data = io.BytesIO()
plt.savefig(data)
image = F"data:image/png;base64,{base64.b64encode(data.getvalue()).decode()}"
alt = "Sample Visualization"
display.display(display.Markdown(F"""![{alt}]({image})"""))
plt.close(fig)

"""Colab notebooks execute code on Google's cloud servers, meaning that you can leverage the power of Google hardware, including <a href="#using-accelerated-hardware">GPUs and TPUs</a>, regardless of the power of your machine. All you need is a browser.

For example, if you find yourself waiting for <strong>pandas</strong> code to finish running and want to go faster, you can switch to a GPU runtime and use libraries like <a href="https://rapids.ai/cudf-pandas">RAPIDS cuDF</a> that provide zero-code-change acceleration.

To learn more about accelerating pandas on Colab, see the <a href="https://colab.research.google.com/github/rapidsai-community/showcase/blob/main/getting_started_tutorials/cudf_pandas_colab_demo.ipynb">10-minute guide</a> or
 <a href="https://colab.research.google.com/github/rapidsai-community/showcase/blob/main/getting_started_tutorials/cudf_pandas_stocks_demo.ipynb">US stock market data analysis demo</a>.

<div class="markdown-google-sans">

## Machine learning
</div>

With Colab you can import an image dataset, train an image classifier on it and evaluate the model, all in just <a href="https://colab.research.google.com/github/tensorflow/docs/blob/master/site/en/tutorials/quickstart/beginner.ipynb">a few lines of code</a>.

Colab is used extensively in the machine learning community with applications including:
- Getting started with TensorFlow
- Developing and training neural networks
- Experimenting with TPUs
- Disseminating AI research
- Creating tutorials

To see sample Colab notebooks that demonstrate machine learning applications, see the <a href="#machine-learning-examples">machine learning examples</a> below.

<div class="markdown-google-sans">

## More resources

### Working with notebooks in Colab

</div>

- [Overview of Colab](/notebooks/basic_features_overview.ipynb)
- [Guide to markdown](/notebooks/markdown_guide.ipynb)
- [Importing libraries and installing dependencies](/notebooks/snippets/importing_libraries.ipynb)
- [Saving and loading notebooks in GitHub](https://colab.research.google.com/github/googlecolab/colabtools/blob/main/notebooks/colab-github-demo.ipynb)
- [Interactive forms](/notebooks/forms.ipynb)
- [Interactive widgets](/notebooks/widgets.ipynb)

<div class="markdown-google-sans">

<a name="working-with-data"></a>
### Working with data
</div>

- [Loading data: Drive, Sheets and Google Cloud Storage](/notebooks/io.ipynb)
- [Charts: visualising data](/notebooks/charts.ipynb)
- [Getting started with BigQuery](/notebooks/bigquery.ipynb)

<div class="markdown-google-sans">

### Machine learning

<div>

These are a few of the notebooks related to machine learning, including Google's online machine learning course. See the <a href="https://developers.google.com/machine-learning/crash-course/">full course website</a> for more.
- [Intro to Pandas DataFrame](https://colab.research.google.com/github/google/eng-edu/blob/main/ml/cc/exercises/pandas_dataframe_ultraquick_tutorial.ipynb)
- [Intro to RAPIDS cuDF to accelerate pandas](https://nvda.ws/rapids-cudf)
- [Getting started with cuML's accelerator mode](https://colab.research.google.com/github/rapidsai-community/showcase/blob/main/getting_started_tutorials/cuml_sklearn_colab_demo.ipynb)

<div class="markdown-google-sans">

<a name="using-accelerated-hardware"></a>
### Using accelerated hardware
</div>

- [Train a CNN to classify handwritten digits on the MNIST dataset using Flax NNX API](https://colab.research.google.com/github/google/flax/blob/main/docs_nnx/mnist_tutorial.ipynb)
- [Train a Vision Transformer &#40;ViT&#41; for image classification with JAX](https://colab.research.google.com/github/jax-ml/jax-ai-stack/blob/main/docs/source/JAX_Vision_transformer.ipynb)
- [Text classification with a transformer language model using JAX](https://colab.research.google.com/github/jax-ml/jax-ai-stack/blob/main/docs/source/JAX_transformer_text_classification.ipynb)

<div class="markdown-google-sans">

<a name="machine-learning-examples"></a>

### Featured examples

</div>

- <a href="https://docs.jaxstack.ai/en/latest/JAX_for_LLM_pretraining.html">Train a miniGPT language model with JAX AI stack</a>
- <a href="https://github.com/google/tunix/blob/main/examples/qlora_gemma.ipynb">LoRA/QLoRA finetuning for LLM using Tunix</a>
- <a href="https://keras.io/examples/keras_recipes/parameter_efficient_finetuning_of_gemma_with_lora_and_qlora/">Parameter-efficient fine-tuning of Gemma with LoRA and QLoRA</a>
- <a href="https://keras.io/keras_hub/guides/hugging_face_keras_integration/">Loading Hugging Face transformers checkpoints</a>
- <a href="https://keras.io/guides/int8_quantization_in_keras/">8-bit integer quantisation in Keras</a>
- <a href="https://keras.io/examples/keras_recipes/float8_training_and_inference_with_transformer/">Float8 training and inference with a simple transformer model</a>
- <a href="https://keras.io/keras_hub/guides/transformer_pretraining/">Pretraining a transformer from scratch with KerasHub</a>
- <a href="https://keras.io/examples/vision/mnist_convnet/">Simple MNIST convnet</a>
- <a href="https://keras.io/examples/vision/image_classification_from_scratch/">Image classification from scratch using Keras 3</a>
- <a href="https://keras.io/keras_hub/guides/classification_with_keras_hub/">Image classification with KerasHub</a>
"""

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
