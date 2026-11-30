#!/bin/bash
set -e

# 必须同时配置 MOONCAKE_RPC_PORT 和 MOONCAKE_HTTP_PORT 才启动 mooncake
if [ -n "${MOONCAKE_RPC_PORT}" ] && [ -n "${MOONCAKE_HTTP_PORT}" ]; then
    echo "[entrypoint] Starting mooncake_master (rpc=${MOONCAKE_RPC_PORT}, http=${MOONCAKE_HTTP_PORT})"

    nohup mooncake_master \
        --rpc_port="${MOONCAKE_RPC_PORT}" \
        --enable_http_metadata_server=true \
        --http_metadata_server_port="${MOONCAKE_HTTP_PORT}" \
        > /var/lib/gpustack/log/kvcachepool.log 2>&1 &

    echo "[entrypoint] mooncake_master pid=$!"
else
    echo "[entrypoint] MOONCAKE_RPC_PORT or MOONCAKE_HTTP_PORT not set, skip mooncake_master"
fi

# 前台执行 GPUStack 传入的 sglang 命令
exec "$@"