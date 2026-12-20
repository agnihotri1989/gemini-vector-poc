from typing import Literal
from dotenv import load_dotenv
from google import genai
from google.genai import types

# .env se GEMINI_API_KEY automatic load hogi
load_dotenv()

EMBEDDING_MODEL = "gemini-embedding-001"

# Matryoshka (MRL) dimensions: 3072 ke bajaye 768 use karne se storage 4x kam hoti hai
EMBEDDING_DIM = 768


client = genai.Client()

TaskType = Literal["RETRIEVAL_DOCUMENT", "RETRIEVAL_QUERY"]


def get_embedding(text: str, task_type: TaskType = "RETRIEVAL_DOCUMENT") -> list[float]:
    """Text ko Gemini Cloud se 768-dimensional vector mein convert karta hai."""
    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=text,
        config=types.EmbedContentConfig(
            task_type=task_type,
            output_dimensionality=EMBEDDING_DIM,
        ),
    )
    return list(response.embeddings[0].values)


