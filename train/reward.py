import re
import string
import json
import os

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

def compute_score(data_source: str, solution_str: str, ground_truth: str, extra_info: dict=None):
    pattern = r".*?</reason>\s*<answer>.*?</answer>\s*\Z"
    ans_pattern = r"<answer>(.*?)</answer>"

    fr_score = 0.0
    match = re.match(pattern, solution_str, re.DOTALL | re.MULTILINE)
    
    if match:
        fr_score = 1.0

    acc_score = 0.0
    if fr_score != 0.0:
        ans_matches = re.findall(ans_pattern, solution_str, re.DOTALL | re.MULTILINE)
        last_answer = ans_matches[-1] if ans_matches else ""
        
        acc_score = float(exact_match_score(last_answer, ground_truth))

    total_reward = (0.5 * fr_score) + (0.5 * acc_score)

    return {
        "score": float(total_reward),
        "correctness": float(acc_score),
        "reward/format": float(fr_score),
        "reward/accuracy": float(acc_score)
    }