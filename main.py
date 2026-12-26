"""Single entrypoint: python main.py -> FastAPI (/health, /extract) + Gradio UI (/)."""
from src.api import main

if __name__ == "__main__":
    main()
