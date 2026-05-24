import pandas as pd
from datasets import load_dataset
from transformers import AutoTokenizer
import os

MODEL_PATH = "path/to/model"  # Replace with the actual path to model checkpoint
DATA_PATH = "path/to/data"  # Replace with the actual path to input data
OUTPUT_DIR = "path/to/output"  # Replace with the desired output directory

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)

sys_prompt = (
    "A conversation between User and Assistant. The user asks a question, and the Assistant solves it. The assistant "
    "first thinks about the reasoning process in the mind and then provides the user with the answer. The reasoning "
    "process and answer are enclosed within <reason> </reason> and <answer> </answer> tags, respectively, i.e., "
    "<reason> reasoning process here </reason><answer> answer here </answer>"
)

def make_generation_conversation(example):
    if 'question' in example.keys():
        user_format = f"\n\nPROBLEM: {example['question']}\n\n"
    else:
        user_format = f"\n\nPROBLEM: {example['problem']}\n\n"
        
    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_format},
    ]
    
    ground_truth = example.get('answer', "")
    
    return {
        "prompt": messages,
        "reward_model": {
            "ground_truth": ground_truth,
        },
        "data_source": "hotpot"
    }

print("Loading dataset...")
dataset = load_dataset(DATA_PATH)
print(len(dataset))
print(f"Dataset loaded. Available splits: {list(dataset.keys())}")

os.makedirs(OUTPUT_DIR, exist_ok=True)
print(f"Output directory is set to: {OUTPUT_DIR}")

for split_name in dataset.keys():
    print(f"\nProcessing split: {split_name}...")
    
    processed_dataset = dataset[split_name].map(make_generation_conversation)
    # print(len(processed_dataset))
    
    columns_to_keep = ["prompt", "reward_model", "data_source"]
    columns_to_remove = [col for col in processed_dataset.column_names if col not in columns_to_keep]
    processed_dataset = processed_dataset.remove_columns(columns_to_remove)
    
    output_filename = os.path.join(OUTPUT_DIR, f"{split_name}_{len(processed_dataset)}.parquet")
    processed_dataset.to_parquet(output_filename)
    
    print(f"✅ Successfully saved {output_filename} with {len(processed_dataset)} rows.")

print("\n🎉 All parquet files have been generated and saved to the new folder!")