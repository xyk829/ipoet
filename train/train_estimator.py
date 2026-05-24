import torch
import torch.nn as nn
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer, AutoModel, Trainer, TrainingArguments, TrainerCallback, set_seed
)
from dataclasses import dataclass
import numpy as np
import os
import argparse
import jsonlines

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_file", type=str, required=True)
    parser.add_argument("--val_file", type=str, default=None)
    parser.add_argument("--model_name_or_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="./output")
    parser.add_argument("--num_epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--max_length", type=int, default=4096)
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--save_steps", type=int, default=500)
    parser.add_argument("--bf16", action="store_true", default=True)
    parser.add_argument("--local_rank", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--deepspeed", type=str, default=None)
    return parser.parse_args()

class LlamaForSequenceClassification(nn.Module):
    def __init__(self, model_name_or_path, model_dtype):
        super().__init__()
        self.model_dtype = model_dtype
        self.backbone = AutoModel.from_pretrained(
            "path/to/Qwen3-8B-Base",
            torch_dtype=self.model_dtype,
            trust_remote_code=True,
            attn_implementation="flash_attention_2"
        )
        if self.backbone.config.pad_token_id is None:
            self.backbone.config.pad_token_id = self.backbone.config.eos_token_id
            
        self.backbone.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}    
        )
        self.classifier = nn.Linear(self.backbone.config.hidden_size, 1).to(self.model_dtype)
        self.config = self.backbone.config
        
        safetensors_path = os.path.join(model_name_or_path, "model.safetensors")
        if os.path.exists(safetensors_path):
            from safetensors.torch import load_file
            full_state_dict = load_file(safetensors_path)
            self.load_state_dict(full_state_dict, strict=True)
        else:
            print(f"[WARNING]")
        
    def forward(self, input_ids, attention_mask=None, labels=None):
        outputs = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True
        )
        
        last_hidden_state = outputs.last_hidden_state
        batch_size = last_hidden_state.shape[0]
        seq_len = last_hidden_state.shape[1]
        
        position_indices = torch.arange(seq_len, device=last_hidden_state.device).unsqueeze(0).expand(batch_size, -1)
        valid_indices = position_indices * attention_mask.long()
        seq_lengths = valid_indices.argmax(dim=1)
        sequence_output = last_hidden_state[torch.arange(batch_size, device=last_hidden_state.device), seq_lengths]
        
        logits = self.classifier(sequence_output)
        
        loss = None
        if labels is not None:
            loss = nn.MSELoss()(logits.view(-1).float(), labels.view(-1).float())

        return {'loss': loss, 'logits': logits}

class ClassificationDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
        
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]
        
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding=True,
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.float)
        }

@dataclass
class DataCollatorForSequenceClassification:
    def __call__(self, features):
        return {
            'input_ids': torch.stack([f['input_ids'] for f in features]),
            'attention_mask': torch.stack([f['attention_mask'] for f in features]),
            'labels': torch.stack([f['labels'] for f in features])
        }

class MSETrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs['logits']
        loss_fct = nn.MSELoss()
        loss = loss_fct(logits.view(-1).float(), labels.view(-1).float())
        return (loss, outputs) if return_outputs else loss

def load_dataset(data_fpath):
    texts, labels = [], []
    with jsonlines.open(data_fpath) as reader:
        for line in reader:
            texts.append(line["text"])
            labels.append(line["label"])
    return texts, labels

def main():
    args = parse_args()
    set_seed(args.seed)
    
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        
    train_texts, train_labels = load_dataset(args.train_file)
    train_dataset = ClassificationDataset(train_texts, train_labels, tokenizer, args.max_length)
    
    val_dataset = None
    if args.val_file and os.path.exists(args.val_file):
        val_texts, val_labels = load_dataset(args.val_file)
        val_dataset = ClassificationDataset(val_texts, val_labels, tokenizer, args.max_length)

    model_dtype = torch.bfloat16 if args.bf16 else torch.float32
    model = LlamaForSequenceClassification(args.model_name_or_path, model_dtype)

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.num_epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        deepspeed=args.deepspeed,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        eval_strategy="steps" if val_dataset else "no",
        save_strategy="steps",
        bf16=args.bf16,
        dataloader_pin_memory=False,
        local_rank=args.local_rank,
        ddp_find_unused_parameters=False,
        optim="adamw_torch",
        report_to=["tensorboard"],
        logging_dir=os.path.join(args.output_dir, "logs"),
        seed=args.seed,
        data_seed=args.seed,
    )
    
    trainer = MSETrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=DataCollatorForSequenceClassification(),
    )
    
    trainer.train()
    
    if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
        from safetensors.torch import save_file
        
        os.makedirs(args.output_dir, exist_ok=True)
        
        model.backbone.config.save_pretrained(args.output_dir)
        
        tokenizer.save_pretrained(args.output_dir)
        
        full_state_dict = model.state_dict()
        
        save_path = os.path.join(args.output_dir, "model.safetensors")
        save_file(full_state_dict, save_path)

if __name__ == "__main__":
    main()