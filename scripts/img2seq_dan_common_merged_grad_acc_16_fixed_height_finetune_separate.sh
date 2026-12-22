#!/bin/bash

# Fine-tunes the merged DAN model (trained by img2seq_dan_common_merged_grad_acc_16_fixed_height.sh)
# on each dataset separately (Adam, constant lr 1e-5, gradient accumulation 16) and evaluates it.
#
# The pretrained checkpoint is taken from the results dir of scripts/img2seq_dan_common_merged_grad_acc_16_fixed_height.sh

set -eu

# Datasets for experiments - format: dataset_name;encoding;config_path
# Each model is fine-tuned on each dataset individually
# GregoSynth is last - its epochs are very long (96k train / 18k validation samples).
# path is relative to the dir where the script will be executed (root dir of the repository)
datasets_info="Solesmes_staffLevel;common-gabc;configs/Solesmes/Solesmes_common_dedup_fixed_height.json
Einsiedeln_staffLevel;common-gabc;configs/Einsiedeln/Einsiedeln_common_dedup_fixed_height.json
Salzinnes_staffLevel;common-gabc;configs/Salzinnes/Salzinnes_common_dedup_fixed_height.json
GregoSynth_staffLevel;common-gabc;configs/GregoSynth/GregoSynth_common_dedup_fixed_height.json"

base_dir="$( pwd )"
output_base_dir="$base_dir/out/training"
model="dan_merged_grad_acc_16_finetune"
suffix="common_fixed_height"
learning_rate="1e-5"
gradient_accumulation=16

pretrained_ckpt="$base_dir/out/training/common_fixed_height/dan_grad_acc_16/weights/common_merged_fixed_height/common_merged_fixed_height_DAN.ckpt"
if [ ! -f "$pretrained_ckpt" ]; then
    echo "Pretrained checkpoint '$pretrained_ckpt' does not exist (set PRETRAINED_CHECKPOINT)" >&2
    exit 1
fi
pretrained_ckpt="$(realpath "$pretrained_ckpt")"

while IFS= read -r LINE; do
    if [ -z "$LINE" ]; then
        continue
    fi

    name="$(echo "$LINE" | cut -d';' -f1)"
    encoding="$(echo "$LINE" | cut -d';' -f2)"
    config_path="$(echo "$LINE" | cut -d';' -f3)"

    experiment_dir="$output_base_dir/${name}_${suffix}/$model"
    mkdir -p "$experiment_dir" && cd "$experiment_dir"

    config_exp_name="$(jq .name -r "$base_dir/$config_path")"
    dataset_name="$(jq ".data[0].dataset_name" -r "$base_dir/$config_path")"

    mkdir -p "weights/common_merged_fixed_height/"

    cp "$pretrained_ckpt" ./weights/common_merged_fixed_height/common_merged_fixed_height_DAN.ckpt

    PYTHONPATH="$base_dir" python -m src.smt_dan.finetune_dan_common_grad_acc --config_path "$base_dir/$config_path" --checkpoint_path "$pretrained_ckpt" --lr "$learning_rate" --gradient_accumulation "$gradient_accumulation"
    PYTHONPATH="$base_dir" python -m src.smt_dan.test_dan_common --config_path "$base_dir/$config_path" --checkpoint_path "weights/${config_exp_name}_finetune/${config_exp_name}_finetune_DAN.ckpt"
    python "$base_dir/AMNLT_original_models/AMNLT/scripts/compute_amnlt_metrics.py" --encoding "$encoding" "$dataset_name" predictions.txt > metrics.txt

done <<EOF
$datasets_info
EOF
