PROMPT_VERSION="vicuna_v1"
RUN_NAME="llava_pinpoint"
PREV_STAGE_CHECKPOINT="liuhaotian/llava-v1.6-vicuna-7b"

deepspeed PinPoint-LLaVA/llava/train/train_mem.py \
    --deepspeed PinPoint-LLaVA/scripts/zero2_offload.json \
    --model_name_or_path $PREV_STAGE_CHECKPOINT \
    --version $PROMPT_VERSION \
    --data_path PinPoint-Dataset/InfoVQA/pinpoint_info_train_format.json \
    --image_folder PinPoint-Dataset/InfoVQA/images \
    --vision_tower openai/clip-vit-large-patch14-336 \
    --mm_vision_select_layer -2 \
    --mm_projector_type mlp2x_gelu \
    --mm_use_im_start_end False \
    --mm_use_im_patch_token False \
    --group_by_modality_length True \
    --image_aspect_ratio anyres \
    --image_grid_pinpoints "[(336, 672), (672, 336), (672, 672), (1008, 336), (336, 1008)]" \
    --mm_patch_merge_type spatial_unpad \
    --bf16 True \
    --output_dir PinPoint-LLaVA/llava/ckpt/$RUN_NAME \
    --num_train_epochs 1 \
    --per_device_train_batch_size 32 \
    --per_device_eval_batch_size 4 \
    --gradient_accumulation_steps 2 \
    --evaluation_strategy "no" \
    --save_strategy "steps" \
    --save_steps 10000 \
    --save_total_limit 1 \
    --learning_rate 2e-5 \
    --weight_decay 0. \
    --warmup_ratio 0.03 \
    --lr_scheduler_type "cosine" \
    --logging_steps 1 \
    --tf32 True \
    --model_max_length 4096 \
    --gradient_checkpointing True \
    --dataloader_num_workers 4 \
    --train_pinpoint True