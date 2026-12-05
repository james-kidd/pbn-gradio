from pathlib import Path

from ui import build_ui

# Gradio 6 moved `css` off the Blocks constructor and onto launch().
CSS = (Path(__file__).parent / "style.css").read_text()

demo = build_ui()

if __name__ == "__main__":
    # No server_name or server_port here: Gradio reads GRADIO_SERVER_NAME and GRADIO_SERVER_PORT itself.
    # Unset, it listens on 127.0.0.1:7860 (this machine only). Hugging Face Spaces sets its own values.
    demo.launch(css=CSS)
