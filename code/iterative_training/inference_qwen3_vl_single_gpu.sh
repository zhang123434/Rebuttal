#!/bin/bash
export NPU_COMPILE_TYPE=static  
export ASCEND_GLOBAL_LOG_LEVEL=3

LOG_DIR="./logs"

mkdir -p "$LOG_DIR"

# Launch 16 tasks, with every two tasks sharing one NPU.
for id in {0..15}
do
    npu_id=$((id / 2)) 
    ASCEND_RT_VISIBLE_DEVICES=$npu_id python qwen3_vl_single_gpu.py $id > "$LOG_DIR/log_$id.txt" 2>&1 &
done


wait
