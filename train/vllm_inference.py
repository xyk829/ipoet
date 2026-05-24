import os
import json
import re
import string
import pandas as pd
from datasets import load_dataset 
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from tqdm import tqdm

model_name = "path/to/model"  # Replace with the actual path to model checkpoint
DATA_PATH = "path/to/data"  # Replace with the actual path to input data
OUTPUT_FILE = "path/to/output.jsonl"  # Replace with the desired output file path

BATCH_SIZE = 1000

GEN_PROMPT = (
    "A conversation between User and Assistant. The user asks a question, and the Assistant solves it. The assistant "
    "first thinks about the reasoning process in the mind and then provides the user with the answer. The reasoning "
    "process and answer are enclosed within <reason> </reason> and <answer> </answer> tags, respectively, i.e., "
    "<reason> reasoning process here </reason><answer> answer here </answer>"
)

def normalize_answer(s):
    def remove_articles(text):
        return re.sub(r'\b(a|an|the)\b', ' ', text)
    def white_space_fix(text):
        return ' '.join(text.split())
    def remove_punc(text):
        exclude = set(string.punctuation)
        return ''.join(ch for ch in text if ch not in exclude)
    def lower(text):
        return text.lower()
    return white_space_fix(remove_articles(remove_punc(lower(s))))

def exact_match_score(prediction, ground_truth):
    return (normalize_answer(prediction) == normalize_answer(ground_truth))

def check_format(output_text):
    pattern = r"^<reason>(.*?)</reason>\s*<answer>(.*?)</answer>$"
    match = re.search(pattern, output_text, re.DOTALL | re.MULTILINE)
    answer = match.group(2).strip() if match else ""
    return bool(match), answer

def main():
    print(f"Loading tokenizer from {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    
    print(f"Loading dataset from {DATA_PATH}...")
    dataset = load_dataset(DATA_PATH)
    raw_data = list(dataset['train'])
    
    print("Initializing vLLM Engine...")
    llm = LLM(
        model=model_name,
        tensor_parallel_size=1, 
        trust_remote_code=True,
        gpu_memory_utilization=0.9, 
        max_model_len=8192, 
    )

    sampling_params = SamplingParams(
        temperature=0.7,
        n=1,
        seed=42,
        max_tokens=4096, 
        stop=["<|im_end|>", "<|endoftext|>"] 
    )

    print("Starting chunked inference and real-time saving...")
    
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)

    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f_out:
        pbar = tqdm(total=len(raw_data), desc="Processing & Saving")
        
        for i in range(0, len(raw_data), BATCH_SIZE):
            batch_data = raw_data[i : i + BATCH_SIZE]
            prompts = []
            
            for data in batch_data:
                question = data.get('problem', data.get('question', ''))
                user_format = f"\n\nPROBLEM: {question}\n\n"
                messages = [
                    {"role": "system", "content": GEN_PROMPT},
                    {"role": "user", "content": user_format},
                ]
                prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                prompts.append(prompt_text)

            outputs = llm.generate(prompts, sampling_params, use_tqdm=False)
            
            for idx, output_item in enumerate(outputs):
                original_data = batch_data[idx]
                question = original_data.get('problem', original_data.get('question', ''))
                answer = original_data.get('answer', '')
                user_format = f"\n\nPROBLEM: {question}\n\n"
                
                for gen_output in output_item.outputs:
                    output_text = gen_output.text
                    full_messages = [
                        {"role": "system", "content": GEN_PROMPT},
                        {"role": "user", "content": user_format},
                        {"role": "assistant", "content": output_text}
                    ]
                    final_text = tokenizer.apply_chat_template(full_messages, tokenize=False, add_generation_prompt=False)
                    
                    format_score, pred_answer = check_format(output_text)
                    is_correct = exact_match_score(pred_answer, answer) if format_score else False
                    label = 1.0 if is_correct else 0.0
                    
                    item_to_save = {
                        "text": final_text,
                        "label": label
                    }
                    
                    f_out.write(json.dumps(item_to_save, ensure_ascii=False) + "\n")
            
            f_out.flush()
            pbar.update(len(batch_data))
            
        pbar.close()

    print(f"\n✅ Inference completed. Dataset successfully saved to: {OUTPUT_FILE}")

if __name__ == "__main__":
    main()