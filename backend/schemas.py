from pydantic import BaseModel


class GenerateRequest(BaseModel):
    prompt: str
    duration: int = 15
    genre: str = "auto"
    language: str = "en"
