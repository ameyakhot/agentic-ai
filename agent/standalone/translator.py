import os

from langchain_core.messages import HumanMessage
from langchain_groq import ChatGroq
from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv()

llm = ChatGroq(model="openai/gpt-oss-120b")

class LanguageDetectionSchema(BaseModel):
    language: str = Field(description="The detected language of the given text.")
    confidence: float = Field(
        description="The confidence score that represents how certain the detection is, between 0 and 1."
    )


schema = LanguageDetectionSchema

response = llm.with_structured_output(schema, method="json_schema").invoke(
    [HumanMessage(content="what language is this? مرحبا بالعالم.")]
)
print(response)
