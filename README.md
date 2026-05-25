# When Words Fall Short: Iterative Synergy Between Verbalized Reasoning and Hidden Features for LLM Confidence Estimation

This repository contains the code for *When Words Fall Short: Iterative Synergy Between Verbalized Reasoning and Hidden Features for LLM Confidence Estimation*.

## Overview

The repository contains the following files:

- `data_process.py`: Converts raw datasets into parquet files for reinforcement learning training.
- `main_co_training.py`: Entry point for policy training with the confidence estimator.
- `ray_co_trainer.py`: Implements the customized VERL trainer with confidence-based Brier reward.
- `dp_estimator.py`: Implements the data-parallel confidence estimator used during policy training.
- `reward.py`: Implements the format reward and exact-match accuracy reward.
- `train.sh`: Example script for running GRPO-based policy training with the confidence estimator.
- `vllm_inference.py`: Generates model rollouts with vLLM and constructs labeled data for estimator training.
- `vllm_inference_parquet.py`: Generates estimator training data from parquet-format prompts.
- `train_estimator.py`: Trains the hidden-state confidence estimator with an MSE objective.
- `train_sft.sh`: Example script for training the confidence estimator.
- `ds_config.json`: DeepSpeed configuration for estimator training.

## Dependencies

This implementation uses [VERL](https://github.com/verl-project/verl) for GRPO-based policy training. Our experiments were conducted with VERL `0.8.0.dev0`. Please install VERL before running the training pipeline.

## Datasets

The training data is built from the following Hugging Face datasets:

- [mehuldamani/hotpot_qa](https://huggingface.co/datasets/mehuldamani/hotpot_qa) for HotpotQA training.
- [mehuldamani/big-math-digits](https://huggingface.co/datasets/mehuldamani/big-math-digits) for Big-Math training.

Before preprocessing, set `DATA_PATH` in `data_process.py` to the corresponding dataset path.

## Evaluation

Our evaluation code is adapted from [RLCR](https://github.com/damanimehul/RLCR), which is released under the MIT License.