import os
import gradio as gr
from inference import generate_response, getInferenceEngine

physicsEngine = getInferenceEngine()


def handleChatMessage(
    userMessage: str,
    chatHistory: list,
    maxNewTokens: int,
    temperatureValue: float,
) -> str:
    if not physicsEngine.isReady:
        return physicsEngine.loadError or "PhysicsGPT engine is not ready."
    if not userMessage or not userMessage.strip():
        return "Please enter a physics question."
    return generate_response(
        question=userMessage,
        history=chatHistory,
        max_new_tokens=maxNewTokens,
        temperature=temperatureValue,
    )


sampleQuestions = [
    ["State Heisenberg's uncertainty principle and write its mathematical relation."],
    ["Explain Newton's second law of motion and relate force, mass, and acceleration."],
    ["A 2 kg block accelerates at 3 m/s^2 on a frictionless surface. Find the net force."],
    ["What is the physical meaning of a wavefunction in quantum mechanics?"],
]

with gr.Blocks(title="PhysicsGPT") as demo:
    gr.Markdown(
        "# PhysicsGPT\n"
        "Physics-focused AI assistant powered by `Qwen/Qwen2.5-0.5B-Instruct` and a trained LoRA adapter."
    )

    if not physicsEngine.isReady:
        gr.Markdown(f"**Warning:** {physicsEngine.loadError}")

    with gr.Row():
        with gr.Column(scale=3):
            gr.ChatInterface(
                fn=handleChatMessage,
                additional_inputs=[
                    gr.Slider(
                        minimum=64,
                        maximum=1024,
                        value=400,
                        step=16,
                        label="Max New Tokens",
                    ),
                    gr.Slider(
                        minimum=0.0,
                        maximum=1.0,
                        value=0.3,
                        step=0.05,
                        label="Temperature",
                    ),
                ],
                examples=sampleQuestions,
            )
        with gr.Column(scale=1):
            gr.Markdown("### Model & Session Info")
            gr.Markdown(
                f"- **Base Model:** `{physicsEngine.modelId}`\n"
                f"- **Adapter:** `{physicsEngine.adapterPath}`\n"
                f"- **Device:** `{physicsEngine.device}`\n"
                f"- **Precision:** `{physicsEngine.dtype}`\n"
                f"- **Status:** `{'Ready' if physicsEngine.isReady else 'Error'}`"
            )
            gr.Markdown(
                "**Note:** PhysicsGPT is an AI tutor assist. Always verify critical formulas, "
                "units, and derivations against standard physics references."
            )

if __name__ == "__main__":
    shareEnabled = os.getenv("GRADIO_SHARE", "false").lower() in ("1", "true", "yes")
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=shareEnabled,
    )
