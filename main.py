
from fastapi import FastAPI
from pydantic import BaseModel, Field

# Create FastAPI application
app = FastAPI(
    title="Enterprise AI Platform",
    description="AI Knowledge and Workflow Automation Platform",
    version="1.0.0"
)

# Request validation model
class QuestionRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=5,
        max_length=500,
        description="Enter a question between 5 and 500 characters"
    )

# Home API
@app.get("/")
def home():
    return {
        "message": "Enterprise AI Platform is running!",
        "status": "success"
    }

# Health check API
@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "AI Backend"
    }

# Request validation model
class QuestionRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=5,
        max_length=500,
        description="Enter a question between 5 and 500 characters"
    )


# Home API
@app.get("/")
def home():
    return {
        "message": "Enterprise AI Platform is running!",
        "status": "success"
    }
# Health check API
@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "AI Backend"
    }
# Question submission API
@app.post("/ask")
def ask_question(request: QuestionRequest):
    return {
        "received_question": request.question,
        "message": "Your question was received successfully!",
        "status": "success"
    }
