from fastapi import FastAPI

app = FastAPI(
    title="Smart Personal Assistant API",
    description="Backend API for our AI personal assistant",
    version="0.1.0",
)


@app.get("/")
def health_check():
    return {
        "status": "success",
        "message": "Smart Personal Assistant API is running",
    }
