from pathlib import Path

from ui import build_ui

# Gradio 6 moved `css` off the Blocks constructor and onto launch().
CSS = (Path(__file__).parent / "style.css").read_text()

demo = build_ui()

if __name__ == "__main__":
    demo.launch(css=CSS, server_name="0.0.0.0", server_port=7860)
