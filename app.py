"""Gradio demo. Run locally with ``python app.py`` or deploy as a
Hugging Face Space (this file plus requirements.txt is all it needs)."""

import gradio as gr

from jazbaat import analyze

EXAMPLES = [
    "یہ فون بہت اچھا ہے، بیٹری بھی زبردست ہے",
    "khana bilkul acha nahi tha, bohat mayoosi hui",
    "service theek thi, delivery time pe aa gayi",
    "Kya bakwas movie thi yaar 😡",
    "mashallah team ne kamaal kar diya 🔥",
]


def run(text: str):
    result = analyze(text)
    scores = {
        "positive": max(result.score, 0.0),
        "negative": max(-result.score, 0.0),
        "neutral": 1.0 - abs(result.score),
    }
    hits = [[h.token, round(h.value, 2), "yes" if h.negated else ""] for h in result.hits]
    return scores, result.script, hits


demo = gr.Interface(
    fn=run,
    inputs=gr.Textbox(lines=3, label="Urdu / Roman Urdu text", rtl=False),
    outputs=[
        gr.Label(label="Sentiment"),
        gr.Textbox(label="Detected script"),
        gr.Dataframe(headers=["word", "value", "negated"], label="Why"),
    ],
    examples=EXAMPLES,
    title="Jazbaat · جذبات",
    description="Sentiment analysis for Urdu and Roman Urdu, with negation handling.",
)

if __name__ == "__main__":
    demo.launch()
