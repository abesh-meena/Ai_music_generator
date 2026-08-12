from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from api import router as pipeline_router
from modules.lyrics.router import router as lyrics_router
from modules.vocals.router import router as vocals_router
from modules.instrumental.router import router as instrumental_router
from modules.mixing.router import router as mixing_router

# Initialize FastAPI app
app = FastAPI(
    title="AI Music Generator API — Modular Studio",
    description="Modular AI Music Generation Platform with independent services for Lyrics (Qwen 2.5), Vocals (Bark/TTS), Instrumental (MusicGen), and Studio Mixing (Pedalboard).",
    version="2.0.0"
)

# Add CORS middleware to allow requests from any frontend origin
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_origin_regex=".*",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API routes (Unified Swagger UI)
app.include_router(pipeline_router)
app.include_router(lyrics_router)
app.include_router(vocals_router)
app.include_router(instrumental_router)
app.include_router(mixing_router)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8001, reload=True)


