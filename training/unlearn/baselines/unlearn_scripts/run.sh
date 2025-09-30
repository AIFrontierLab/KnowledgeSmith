#!/bin/bash
master_port=28131
set -e

data_subset="biology"
subset_sizes=(1 10 100 1000 10000)  # list of subset sizes

forget_data_path="/mnt/nvme1n1/yinyi/data/forget_data.json"
retain_data_path="/mnt/nvme1n1/yinyi/data/retain_data.json"

idonknow_file_path="../../dataset/idontknow.txt"

model_family="kud-llama3-8b"
model_path="/mnt/nvme1n1/yinyi/EasyEdit/hugging_cache/llama-3-8b-instruct"
lr=2e-5
num_epochs=20
ds_config="../config/ds_z3_config.json"
loss_types=("relearn_klr_gdr")
max_length=512

for subset_size in "${subset_sizes[@]}"; do
    echo "Processing subset_size = $subset_size"

    tmp_forget_data="/tmp/forget_data_subset_${subset_size}.json"
    tmp_retain_data="/tmp/retain_data_subset_${subset_size}.json"

    count=$((subset_size + 1))
    jq ".[:$count]" "$forget_data_path" > "$tmp_forget_data"
    jq ".[:$count]" "$retain_data_path" > "$tmp_retain_data"


    for loss_type in "${loss_types[@]}"; do
        save_dir="../../memory/${model_family}_${loss_type}_${data_subset}_${subset_size}_${max_length}_${lr}"
        echo "Training -> $save_dir"

        python ../unlearn.py \
            +num_processes=1 \
            batch_size=1 \
            gradient_accumulation_steps=4 \
            model_family=${model_family} \
            lr=${lr} \
            model_path=${model_path} \
            forget_data_path=${tmp_forget_data} \
            retain_data_path=${tmp_retain_data} \
            idonknow_file_path=${idonknow_file_path} \
            loss_type=${loss_type} \
            max_length=${max_length} \
            save_dir=${save_dir} \
            num_epochs=${num_epochs}

        echo "Cleaning intermediate checkpoints in $save_dir"
        last_ckpt=$(ls -d ${save_dir}/checkpoint-* | sort -V | tail -n 1)
        for ckpt in ${save_dir}/checkpoint-*; do
            if [[ "$ckpt" != "$last_ckpt" ]]; then
                rm -rf "$ckpt"
            fi
        done
        echo "Kept only: $last_ckpt"
    done
done
