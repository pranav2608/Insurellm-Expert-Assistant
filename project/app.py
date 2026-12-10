# Chat UI for the Insurellm assistant. This file only draws the page and
# forwards questions to answer_question, which does retrieval and the model call.
import gradio as gr
from dotenv import load_dotenv

from answer import answer_question

# Load API keys from .env, replacing any already set in the environment.
load_dotenv(override=True)


def format_context(context):
    """Turn retrieved documents into HTML for the right-hand panel."""
    result = "<h2 style='color: #ff7800;'>Relevant Context</h2>\n\n"
    # Each doc has page_content (the chunk) and metadata["source"] (the file).
    for doc in context:
        result += f"<span style='color: #ff7800;'>Source: {doc.metadata['source']}</span>\n\n"
        result += doc.page_content + "\n\n"
    return result


def chat(history):
    """Answer the newest user message and return the updated chat plus sources."""
    # history is a list of {"role": ..., "content": ...}. The last item is the new question.
    last_message = history[-1]["content"]
    prior = history[:-1]
    answer, context = answer_question(last_message, prior)
    history.append({"role": "assistant", "content": answer})
    return history, format_context(context)


def main():
    def put_message_in_chatbot(message, history):
        # Show the question immediately and clear the text box (the "" return).
        return "", history + [{"role": "user", "content": message}]

    theme = gr.themes.Soft(font=["Inter", "system-ui", "sans-serif"])

    # Two equal columns: conversation on the left, retrieved sources on the right.
    with gr.Blocks(title="Insurellm Expert Assistant", theme=theme) as ui:
        gr.Markdown("# 🏢 Insurellm Expert Assistant\nAsk me anything about Insurellm!")

        with gr.Row():
            with gr.Column(scale=1):
                # type="messages" stores history as {"role", "content"} dicts.
                chatbot = gr.Chatbot(
                    label="💬 Conversation", height=600, type="messages", show_copy_button=True
                )
                message = gr.Textbox(
                    label="Your Question",
                    placeholder="Ask anything about Insurellm...",
                    show_label=False,
                )

            with gr.Column(scale=1):
                context_markdown = gr.Markdown(
                    label="📚 Retrieved Context",
                    value="*Retrieved context will appear here*",
                    container=True,
                    height=600,
                )

        # Enter runs two steps. inputs are read into the function; outputs are written back.
        # 1. put_message_in_chatbot: add the question to the chat and clear the box.
        # 2. chat: read that updated chat, then fill the reply and the source panel.
        message.submit(
            put_message_in_chatbot, inputs=[message, chatbot], outputs=[message, chatbot]
        ).then(chat, inputs=chatbot, outputs=[chatbot, context_markdown])

    ui.launch(inbrowser=True)


# Start the server only when this file is run directly, not when it is imported.
if __name__ == "__main__":
    main()
