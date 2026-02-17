import os
import torch
import gradio as gr
import pytorch_lightning as pl
from torch.utils.data import Dataset, DataLoader
from transformers import BartTokenizer, BartForConditionalGeneration, get_linear_schedule_with_warmup
from datasets import load_dataset
from torch.optim import AdamW

import utils.transport
import utils.session
# 1. Setup & Data
device = torch.device("cuda" if torch.cuda.is_available() else 'cpu')
dataset = load_dataset("knkarthick/samsum")
model_id = 'facebook/bart-large-cnn'
tokenizer = BartTokenizer.from_pretrained(model_id)
base_model = BartForConditionalGeneration.from_pretrained(model_id)

# 2. Dataset Class
class SummarizationDataset(Dataset):
    def __init__(self, hf_ds, tokenizer):
        self.hf_ds = hf_ds
        self.tokenizer = tokenizer
    def __len__(self): return len(self.hf_ds)
    def __getitem__(self, idx):
        ex = self.hf_ds[idx]
        inputs = self.tokenizer(ex['dialogue'], max_length=512, truncation=True, padding='max_length', return_tensors="pt")
        targets = self.tokenizer(ex["summary"], max_length=128, truncation=True, padding='max_length', return_tensors='pt')
        labels = targets["input_ids"].squeeze(0)
        labels[labels == self.tokenizer.pad_token_id] = -100
        return {"input_ids": inputs['input_ids'].squeeze(0), "attention_mask": inputs["attention_mask"].squeeze(0), "labels": labels}

# 3. DataModule
class SummarizationDataModule(pl.LightningDataModule):
    def __init__(self, tokenizer, batch_size=4):
        super().__init__()
        self.tokenizer = tokenizer
        self.batch_size = batch_size
    def setup(self, stage=None):
        self.train_set = SummarizationDataset(dataset['train'], self.tokenizer)
        self.val_set = SummarizationDataset(dataset['validation'], self.tokenizer)
    def train_dataloader(self): return DataLoader(self.train_set, batch_size=self.batch_size, shuffle=True)
    def val_dataloader(self): return DataLoader(self.val_set, batch_size=self.batch_size)

# 4. Lightning Model
class SummarizationModel(pl.LightningModule):
    def __init__(self, model):
        super().__init__()
        self.model = model
    def forward(self, input_ids, attention_mask, labels=None):
        return self.model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
    def training_step(self, batch, batch_idx):
        loss = self(batch['input_ids'], batch['attention_mask'], batch['labels']).loss
        self.log("train_loss", loss, prog_bar=True)
        return loss
    def configure_optimizers(self):
        optimizer = AdamW(self.parameters(), lr=5e-5)
        scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=100, num_training_steps=self.trainer.estimated_stepping_batches)
        return [optimizer], [{"scheduler": scheduler, "interval": "step"}]

# 5. Training
data_module = SummarizationDataModule(tokenizer)
lightning_model = SummarizationModel(base_model)
trainer = pl.Trainer(max_epochs=3, accelerator="auto", devices=1, precision="16-mixed")
trainer.fit(lightning_model, datamodule=data_module)

# --- 6. SAVE AS .PTH ---
PTH_FILE = "bart_summarizer.pth"
# We save only the weights (state_dict)
torch.save(lightning_model.model.state_dict(), PTH_FILE)
tokenizer.save_pretrained("./tokenizer_files")
print(f"Model saved successfully as {PTH_FILE}")

# --- 7. GRADIO APP (Loading from .pth) ---
def summarize_from_pth(text):
    # 1. Re-initialize the model structure
    inference_model = BartForConditionalGeneration.from_pretrained(model_id)
    # 2. Load the .pth weights
    inference_model.load_state_dict(torch.load(PTH_FILE, map_location=device))
    inference_model.to(device)
    inference_model.eval()

    # 3. Generate
    inputs = tokenizer(text, max_length=1024, truncation=True, return_tensors="pt").to(device)
    summary_ids = inference_model.generate(
        inputs["input_ids"],
        num_beams=4,
        max_length=150,
        min_length=40,
        length_penalty=2.0
    )
    return tokenizer.decode(summary_ids[0], skip_special_tokens=True)

# Launch Interface
demo = gr.Interface(
    fn=summarize_from_pth,
    inputs=gr.Textbox(lines=5, placeholder="Paste dialogue here..."),
    outputs="text",
    title="BART Summarizer (Loaded from .pth)"
)

demo.launch(share=True)