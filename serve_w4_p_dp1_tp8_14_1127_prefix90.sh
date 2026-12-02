#!/usr/bin/env bash
set -euo pipefail
unset ftp_proxy FTP_PROXY http_proxy HTTP_PROXY https_proxy HTTPS_PROXY
nic_name=data0.3001
local_ip=172.27.25.14
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000 IP_ADDRESS="$local_ip" NETWORK_CARD_NAME="$nic_name"
export HCCL_IF_IP="$local_ip" GLOO_SOCKET_IFNAME="$nic_name" HCCL_SOCKET_IFNAME="$nic_name"
export VLLM_HOST_IP="$local_ip" TP_SOCKET_IFNAME="$nic_name" HCCL_BUFFSIZE=1024 HCCL_OP_EXPANSION_MODE=AIV
export VLLM_USE_FASTOKENS=1 ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
export LD_LIBRARY_PATH="/usr/local/Ascend/ascend-toolkit/latest/python/site-packages/mooncake:${LD_LIBRARY_PATH:-}"
vllm serve /mnt/share/l00887672/Qwen35_397B_w4a8c8 \
  --host 0.0.0.0 --port 30160 --data-parallel-size 1 --data-parallel-size-local 1 \
  --tensor-parallel-size 8 --enable-expert-parallel --seed 1024 --served-model-name qwen3.5-w4 \
  --max-model-len 133120 --max-num-batched-tokens 20480 --max-num-seqs 64 --enforce-eager \
  --trust-remote-code --allowed-local-media-path / \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 --gpu-memory-utilization 0.95 \
  --mamba-ssm-cache-dtype bfloat16 \
  --quantization ascend --kv-cache-dtype mxfp8 --enable-prefix-caching --async-scheduling \
  --mm-processor-cache-gb 0 --mm-encoder-tp-mode data --distributed-executor-backend mp \
  --no-disable-hybrid-kv-cache-manager \
  --speculative-config '{"method":"qwen3_5_mtp","num_speculative_tokens":3,"enforce_eager":true}' \
  --additional-config '{"enable_flashcomm1":true,"ascend_compilation_config":{"enable_npugraph_ex":false,"enable_static_kernel":false},"weight_nz_mode":1,"enable_cpu_binding":true,"enable_fused_mc2":0,"enable_prefill_mc2":false,"enable_shared_expert_dp":true,"multistream_overlap_shared_expert":false,"scheduler_config":{"recompute_scheduler_enable":false}}' \
  --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_buffer_device":"npu","kv_role":"kv_producer","kv_port":"55320","engine_id":"0","kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":8},"decode":{"dp_size":4,"tp_size":2}}}'
