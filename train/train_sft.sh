set -x

export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export TOKENIZERS_PARALLELISM=false

MODEL_PATH="path/to/model"  # Replace with the actual path to model checkpoint
TRAIN_FILE="path/to/train_file.json"  # Replace with the actual path to training data file
OUTPUT_DIR="path/to/output_dir"  # Replace with the desired output directory for the trained model

mkdir -p $OUTPUT_DIR

torchrun --nproc_per_node=8 train_classifier.py \
    --model_name_or_path $MODEL_PATH \
    --train_file $TRAIN_FILE \
    --output_dir $OUTPUT_DIR \
    --num_epochs 1 \
    --batch_size 1 \
    --gradient_accumulation_steps 8 \
    --learning_rate 5e-6 \
    --max_length 5120 \
    --logging_steps 5 \
    --save_steps 450 \
    --bf16 \
    --deepspeed "./ds_config.json"