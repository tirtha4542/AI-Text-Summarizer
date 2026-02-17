🤖 AI Dialogue Summarizer (BART-Large)
This project features a fine-tuned BART-large-cnn model specifically optimized for summarizing informal, multi-turn messenger conversations. It was trained on the SAMSum dataset to transform long, messy chats into concise and structured summaries.

🚀 Live Demo
You can interact with the model here: https://huggingface.co/spaces/tirtha4542/textSummerizerApp

📝 Project Overview
In everyday life, messenger chats are often long and filled with informal language, making it hard to extract key information quickly. This project provides an AI-powered solution that:

Identifies key speakers and their main points.

Ignores "noise" (greetings, fillers).

Produces a coherent, human-like summary.

🛠️ Technical Stack
Base Model: facebook/bart-large-cnn

Framework: PyTorch Lightning

Library: Hugging Face Transformers

Dataset: SAMSum (14k+ messenger-style dialogues)

Deployment: Gradio hosted on Hugging Face Spaces

⚙️ Engineering Highlights
Linear Learning Rate Scheduler: Implemented with warmup steps to stabilize training and prevent gradient explosion during the initial epochs.

Dual-Repo Strategy: Solved the Hugging Face Space storage limit (1GB) by hosting the 1.6GB .pth model weights in a separate Model Repository and fetching them via hf_hub_download at runtime.

Inference Optimization: Configured Beam Search (num_beams=4) and length penalties to ensure the model produces summaries that are neither too short nor repetitive.

📊 Dataset Example
Input Dialogue:

Hannah: Hey, has anyone seen my keys?

Mark: I was just in the kitchen, didn't see them.

Sarah: I saw them near the fruit bowl! I'll put them by the door.

Hannah: Thanks Sarah!

Model Summary:

Hannah is looking for her keys. Sarah found them near the fruit bowl and will leave them by the door.

📖 How to Use Locally
Clone the repo:

Bash
git clone https://github.com/tirtha4542/AI-Text-Summarizer.git
Install dependencies:

Bash
pip install torch transformers gradio
Run the app:

Bash
python app.py
👨‍💻 Author
Tirtha Bepary B.Sc. in Computer Science & Engineering LinkedIn | GitHub | Hugging Face
