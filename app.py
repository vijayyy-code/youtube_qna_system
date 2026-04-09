import os

os.environ.setdefault("STREAMLIT_SERVER_FILE_WATCHER_TYPE", "auto")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from src.ui import run_app


if __name__ == "__main__":
    run_app()
