from fastapi import FastAPI
from pydantic import BaseModel
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(override=True)
client = OpenAI()

print("Valid key prefix:", client.api_key.startswith("sk-"))

app = FastAPI()


@app.get("/")
def home():
    return {"message": "Welcome to AI Tutor"}

class AskRequest(BaseModel):
    question: str

class QuestionRequest(BaseModel):
    topic: str


class EvaluateRequest(BaseModel):
    question: str
    answer: str

class Eval(BaseModel):
    score: int
    feedback: str
    correct_answer: str | None

@app.post("/ask")
def ask(request: AskRequest):
    response = client.responses.create(
        model="gpt-4o",
        input=request.question,
        instructions="You are a programming teacher. Answer only programming questions."
    )

    return {"answer": response.output_text}

@app.post("/question")
def question(request: QuestionRequest):
    response = client.responses.create(
        model="gpt-4o",
        input=request.topic,
        instructions="You are a programming teacher. Generate one programming practice question about the given topic. Do not provide the answer."
    )

    return {"question": response.output_text}

@app.post("/evaluate")
def evaluate(request: EvaluateRequest):
    response = client.responses.parse(
        model="gpt-4o",
        input=f"Question: {request.question}\nAnswer: {request.answer}",
        instructions="Evaluate programming answers only. Give a score from 0 to 100 and feedback. If the score is below 80, provide the correct answer. Otherwise, set correct_answer to null.",
        text_format=Eval
    )

    return response.output_parsed