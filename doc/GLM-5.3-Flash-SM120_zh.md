# 在 SM120 上运行 GLM-5.3-Flash

本仓库已有 GLM-5.3-Flash 模型、KDA 线性注意力、KT FP8 专家卸载和
FlashInfer `GLM53_NOPE` 稀疏 MLA 内核。本次补齐 SGLang 的 SM120 默认后端
选择及目标模型、NextN 草稿模型的后端准入。
GLM 的 `index_kpool=4` 尾部索引通过现有持久缓冲区补齐到 64 列的倍数，
新增列填充 `-1`，保留每行有效长度，用于 FlashInfer prefill/decode。

以下是待实机验收的启动基线。配置与接口适配检查不等同于整模推理或性能验收。

## 与 DeepSeek-V4.1-Flash 的区别

| 项目 | DeepSeek-V4.1-Flash | GLM-5.3-Flash |
| --- | --- | --- |
| 模型入口 | `DeepseekV4ForCausalLM` | `Glm5NextForConditionalGeneration` |
| 注意力 | `dsv4` | KDA 线性注意力与 DSA 混合 |
| SM120 稀疏注意力 | DeepSeek V4/V4.1 的缓存格式 | `GLM53_NOPE`，512 维查询，无 RoPE |
| FP8 KV 布局 | V4.1 的 UE8M0 分组缩放 | 512 个 FP8 值 + 4 个 FP32 scale，共 528 字节/行 |
| 官方权重的 KT 方法 | `MXFP4` | `FP8` |

当 GLM-5.3-Flash 使用 NVIDIA SM120/SM121 和 FP8 KV cache 时，未指定的
`dsa_prefill_backend`、`dsa_decode_backend` 自动选择 `flashinfer_sparse_mla`。
KDA 使用独立的线性注意力后端。不能套用 DeepSeek 的 `--attention-backend dsv4`、
`--moe-runner-backend flashinfer_mxfp4` 或 DSPARK 参数。

需从本仓库源码安装 SGLang 和配套的 `third_party/custom_flashinfer`；
此处依赖后者已有的 `GLM53_NOPE` 支持，不能只更新 SGLang。
参考仓库根目录的 `install.sh` 和 [GLM 教程](zh/GLM-5.3-Flash-Tutorial_zh.md)。

## 四卡 GPU 基线

以下按 4×96 GB RTX PRO 6000 编写，使用较小上下文开始验收。能否完全放入显存
仍需看 checkpoint、运行时工作区及 KV cache 的实际分配。

```bash
MODEL_PATH=/path/to/GLM-5.3-Flash

CUDA_VISIBLE_DEVICES=0,1,2,3 \
python -m sglang.launch_server \
  --model-path "$MODEL_PATH" \
  --served-model-name glm-5.3-flash \
  --trust-remote-code \
  --tp-size 4 \
  --attention-backend dsa \
  --kv-cache-dtype fp8_e4m3 \
  --dsa-prefill-backend flashinfer_sparse_mla \
  --dsa-decode-backend flashinfer_sparse_mla \
  --linear-attn-backend triton \
  --moe-runner-backend triton \
  --context-length 32768 \
  --chunked-prefill-size 2048 \
  --mem-fraction-static 0.85 \
  --max-running-requests 4 \
  --cuda-graph-bs 1 2 4 \
  --tool-call-parser glm47 \
  --reasoning-parser glm45 \
  --host 0.0.0.0 \
  --port 8010
```

DSA 后端和 KV dtype 参数在此显式列出，便于检查启动日志；本次补齐后，SM120 上
保留默认值也会选中同一路径。MoE 先使用已有的 Triton FP8 路径。

## CPU 专家卸载

在上面的命令中加入以下参数即可走已有 KT FP8 路径。单卡或双卡时相应调整
`CUDA_VISIBLE_DEVICES` 和 `--tp-size`；CPU 线程数按实际机器配置。
系统内存容量参考现有 GLM 教程。

```bash
  --kt-weight-path "$MODEL_PATH" \
  --kt-method FP8 \
  --kt-cpuinfer 64 \
  --kt-threadpool-count 2 \
  --kt-num-gpu-experts 0 \
  --kt-gpu-prefill-token-threshold 2048
```

## 启动时报 KDA 状态缓存显存不足

如果初始化时报 `max_mamba_cache_size` 为负数且 `total_rest_memory` 为负数，
说明缓存预算已经耗尽，不能通过强制设置一个正的状态槽数解决。
这里的 `mamba/linear-attention` 指 GLM 的 KDA 状态缓存。

预算由加载模型后各 TP rank 中最小的空闲显存，减去运行时预留、多模态缓存
及其他延迟分配空间得出。错误中的 `70.39 MB/request` 等数值是状态槽的估算，
不是全部显存占用；实际每个请求还可能需要额外跟踪槽和投机状态。

先从较小的 GPU 专家驻留量和并发启动，再逐步提高。KT 基线可以先使用
`--kt-num-gpu-experts 0 --max-running-requests 1`；同时去掉
`--kt-expert-gpu-slots` 和 `--kt-gpu-experts-ratio`，因为它们的优先级更高，
并去掉 `--kt-num-gpu-layers`，避免前几层仍有整层专家驻留。
投机解码先关闭，单独验收后再开启。

如果空闲显存足够而静态预算比例偏低，可以提高 `--mem-fraction-static`；
例如从 `0.85` 调整到 `0.90`，以加载前空闲 96 GiB 为例，静态预算增加约
4.8 GiB。该参数会减少运行时余量，需要继续验证 prefill 和图捕获。

混合模型在启用 post-capture KV 扩容时还会保留激活空间：
当前实现对大于 60 GiB 的 GPU 至少预留 10 GiB，并可能随 prefill chunk 增大。
如果模型加载后的空闲显存已经小于这项预留加其他固定预留，
提高 `--mem-fraction-static` 也无法恢复缓存预算，应先减少 GPU 常驻权重。
仅减少 `--context-length` 或强制 `--max-mamba-cache-size` 不能修复负的基础预算。

### ARM + 双 RTX PRO 6000 96 GB：调整 GPU 层数

`--kt-num-gpu-layers 25` 的含义是前 25 层的 routed experts 全部在 GPU 上执行，
这部分绕过 KT；`--kt-num-gpu-experts 0` 只控制剩余层。

对用户使用的
[官方 revision 690b705 的配置](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/690b705278a3a58e538fcb37c2ca8b5f9511213c/config.json)，
前 3 层为 dense，routed experts 为 288，hidden size 为 4096，
MoE intermediate size 为 2048。按三组 FP8 专家主权重、TP2 估算，
每个 MoE 层每卡约 `3 × 4096 × 2048 × 288 / 2 = 3.375 GiB`，
不含 scale、shared expert 及运行时开销。GPU 层数从 25 降到 20，
预计每卡可释放约 16.875 GiB 主权重空间。

当原配置在 `--mem-fraction-static 0.85` 下报剩余预算 `-2.87 GB` 时，
可先只将 GPU 层数改为 20，保留 TP2、10 并发及 1M 上下文目标：

```bash
MODEL_PATH=/data/models/models--zai-org--GLM-5.3-Flash/snapshots/690b705278a3a58e538fcb37c2ca8b5f9511213c

numactl --interleave=all sglang serve \
  --model "$MODEL_PATH" \
  --port 40001 \
  --host 192.168.50.211 \
  --served-model-name glm-5.3-flash-arm-211 \
  --mem-fraction-static 0.85 \
  --trust-remote-code \
  --tool-call-parser glm47 \
  --reasoning-parser glm45 \
  --tp 2 \
  --max-running-requests 10 \
  --kt-method FP8 \
  --kt-cpuinfer 168 \
  --kt-threadpool-count 1 \
  --disable-custom-all-reduce \
  --kt-weight-path "$MODEL_PATH" \
  --chunked-prefill-size 2048 \
  --max-total-tokens 1048576 \
  --enable-cache-report \
  --context-length 1048576 \
  --kv-cache-dtype fp8_e4m3 \
  --kt-num-gpu-layers 20 \
  --kt-num-gpu-experts 0
```

这是根据权重布局推导的待验收配置。检查启动日志中的实际 token capacity；
`--max-total-tokens` 是全服务 token 池上限，实际容量仍会按显存估算值裁剪。
10 并发共用这个池，并不表示可以同时容纳 10 个 1M-token 请求。
更多 MoE 层进入 CPU 会增加主机权重和 CPU 计算需求，吞吐需实测。

## Decode CUDA Graph 报 stream capture unsupported

若日志已经显示 KV/state 缓存分配成功，随后在图捕获中的 `torch.empty()` 处
报 `CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED`，并出现 `cuMemAlloc_v2`，
先检查进程环境是否包含 `PYTORCH_NO_CUDA_MEMORY_CACHING=1`。
该调试变量会绕过 PyTorch caching allocator，使张量创建走直接显存分配，
与此处的图捕获冲突。

从 GPUStack 工作负载环境中移除该变量，然后重建服务进程。
若变量由容器继承且界面不能修改，可在完整启动命令前加：

```bash
env -u PYTORCH_NO_CUDA_MEMORY_CACHING \
    -u CUDA_LAUNCH_BLOCKING \
    -u SGLANG_DEBUG_MEMORY_POOL \
    numactl --interleave=all sglang serve \
    ...
```

将省略号替换为原有模型及服务参数。解决本次分配错误的关键是移除
`PYTORCH_NO_CUDA_MEMORY_CACHING`；另外两项为同步执行和内存池调试开关，
正常推理时可一并移除。必须在新进程启动前处理，不能在已经初始化的
PyTorch 进程中临时修改环境来恢复分配器。

用户的双卡日志中，20 个 GPU 层的配置已经分配了 1,048,576 个 KV token
（每卡约 6.03 GiB）、95 个 KDA 状态槽，捕获前仍有约 15 GiB 空闲显存。
这说明本次失败点已经转到图捕获；先修复环境冲突，保留 `--mem-fraction-static 0.85`
和 `--kt-num-gpu-layers 20` 再启动。上述分配结果不代表实际 1M 请求已验收。

## 为什么同机 DeepSeek prefill 可能快很多

应对齐实际执行路径，不能只比较模型总参数和 GPU 型号。用户的 DeepSeek 命令启用了
`--enable-decoder-swa-bounded-replay`，该
[1017 revision 配置](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/1bae0e1088993b9b82de08f59de5be5a34e42170/config.json)
的 `kv_source_layer_ids=[2,8,14,20]`、`sliding_window=128`。
当前 `models/deepseek_v4.py` 从最后一个 KV source（第 20 层，0-based）开始，
把后续主要层计算收缩为每个请求最多 128 行；source KV 写入等工作仍需保留。
prompt logprobs 等需要所有行的请求会保留完整计算。

以单请求 2048-token chunk、普通文本生成、未要求 prompt logprobs 为例：

| 对比项 | 用户的 DeepSeek 配置 | 用户的 GLM 配置 |
| --- | --- | --- |
| GPU 全驻留层数 | 前 18 层 | 前 20 层 |
| 后续层专家位置 | 未知是否另有驻留专家；粘贴命令末尾缺少数值 | 后 25 层 routed experts 全在 CPU |
| 后续主要层 prefill 行数 | 第 18、19 层 2048 行，第 20～39 层最多 128 行 | 第 20～44 层各 2048 行 |
| 专家格式 | MXFP4 | FP8 |
| 投机解码 | DSPARK block size 3 | 普通 decode 或单独启用 MTP |

若 DeepSeek 的后续层同样由 CPU 执行，CPU MoE 输入行数约为
`2×2048 + 20×128 = 6656`，GLM 为 `25×2048 = 51200`，约相差 7.7 倍。
这不是整模加速倍数的预测，只是说明 bounded replay 已经显著改变了工作量。
DeepSeek 的命令帮助明确说明该模式与 full prefill 不数值等价；GLM 没有可直接
套用的同名加速路径。

CPU 内核也不同：ARM FP8 在寄存器中展开为 BF16，再用 BFDOT（构建启用 BF16 时）
或 FP32 FMA 累积；MXFP4 路径使用打包权重与整数点积。GLM 的大 batch 仍走 CPU
时，当前 FP8 内核的权重复用与分块效率也需要单独测量。不能仅按 FP8/FP4 的
存储位数推导实际速度，更不能据此直接解释全部性能差距。

用户上次 GLM 日志显示 `kt_gpu_prefill_token_threshold=None`，因此后 25 层在
prefill 阶段也走 CPU。可先关闭 MTP，保留 20 个 GPU 层和 2048-token chunk，
加入以下参数做现有 GPU layerwise prefill 路径的 A/B：

```bash
  --kt-gpu-prefill-token-threshold 1024
```

阈值按每次实际进入 MoE 的 token 数判断，小于 1024 的 chunk 仍走混合路径。
检查日志是否出现后续层的 `KT layerwise prefill: layer ...`，确认路径确实切换。
该路径会额外分配共享的整层专家 GPU 缓冲：GLM TP2 下每卡主权重约 3.375 GiB，
另有 scale、workspace、Host staging 和 H2D 开销；它仍需逐层搬运专家，
不能承诺达到 DeepSeek bounded replay 的 1800 token/s。
先验证一个完整 chunk 的峰值显存和输出，再连续测量多个 chunk。

decode 的 CPU 主权重读取量也值得关注：按 25 个 CPU 层、每 token 8 个专家、
每专家 24 MiB 估算，无权重缓存复用时约 4.69 GiB/token；20 token/s 对应
约 100.7 GB/s 主权重流量。这只是带宽需求估算，不能代替 DRAM 或 CPU 计时。
若 GPU prefill 改善而 decode 变化很小，就应继续看 CPU 专家驻留比例、
CPU 内核及 MTP 的接受长度，而不是继续增大 prefill 阈值。

## 双卡 KT 混合推理开启 MTP 投机解码

该 checkpoint 声明了 1 个 NextN/MTP 草稿层，SGLang 使用 `EAGLE` 入口反复调用
这个草稿头，不需要另行下载小模型。当前版本应显式将草稿路径指向同一模型目录，
模型配置加载器会选择 `Glm5NextForConditionalGenerationNextN`。

在上面的双卡命令中，将 `--max-running-requests 10` 替换为
`--max-running-requests 4`，并加入：

```bash
  --speculative-algorithm EAGLE \
  --speculative-draft-model-path "$MODEL_PATH" \
  --speculative-num-steps 3 \
  --speculative-eagle-topk 1 \
  --speculative-num-draft-tokens 4 \
  --speculative-moe-runner-backend triton \
  --linear-attn-verify-backend triton
```

以上为 SM120 + KT 的待实机验证起点：3 个串行草稿步骤、单分支、4-token 验证窗口。
继续保留 `flashinfer_sparse_mla` 作为 DSA 后端和 Triton 作为 KDA 后端。
SM100/H200 上的深度或内核选择不能直接作为 SM120 的已验收配置。
图捕获保持开启，并在启动前清除上节列出的调试环境变量。

目标模型仍沿用 KT 的 CPU/GPU 专家分配；草稿构建会绕过 KT CPU wrapper，
所以草稿头的专家权重运行在 GPU 上。除草稿权重外，还需额外 KV、KDA 验证中间状态
和图捕获空间。先保留 `--kt-num-gpu-layers 20 --mem-fraction-static 0.85`。
如果新增权重导致显存不足或实际 token 池无法保持 1M，再把 GPU 层数降至 18；
按主权重估算，可释放每卡约 6.75 GiB，但会增加目标模型的 CPU 计算量。

用相同提示词、生成长度、采样参数分别对比关闭投机和开启投机后的单请求速度，
再测试并发 4。日志会显示 `accept len` 和 `accept rate`：`accept len` 接近 1
说明每轮几乎没有额外草稿 token 被接受，此时加深草稿通常不能改善速度。
即使接受长度较高，仍应以实际 token/s 和每 token 延迟判断是否值得开启。

| 配置 | `speculative-num-steps` | `speculative-eagle-topk` | `speculative-num-draft-tokens` |
| --- | --- | --- | --- |
| 初次验证 | 3 | 1 | 4 |
| 草稿开销偏大时比较 | 2 | 1 | 3 |
| 初次配置确有提速后比较 | 5 | 1 | 6 |

一层 MTP 头可以重复执行多个步骤，`num_nextn_predict_layers=1` 不代表只能配置一步。
KT 的 CPU 专家计算和 CPU/GPU 传输仍会影响收益，不预先承诺提速倍数。

## 实机验收

服务就绪后，先检查模型列表和短文本生成：

```bash
curl http://127.0.0.1:8010/v1/models

curl http://127.0.0.1:8010/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"glm-5.3-flash","temperature":0,"max_tokens":128,
       "chat_template_kwargs":{"enable_thinking":false},
       "messages":[{"role":"user","content":"What is 19 + 23? Reply only with the number."}]}'
```

随后验证分块 prefill、相同前缀的重复请求、并发 decode，以及工具调用和图片输入。
逐步扩大上下文并记录显存、首 token 延迟和生成速度。投机解码应单独验收，
上述 MTP 配置尚未完成 SM120 + KT 的整模验证。

对应回归用例位于 SGLang 的 `test_flashinfer_sparse_mla.py` 和
`test_model_overrides.py`；底层 GPU 正确性用例在 custom_flashinfer 的
`tests/attention/test_sparse_mla_sm120.py`，包含 GLM53 NoPE decode、prefill
以及紧凑 KV 行布局的检查。

在已安装本仓库依赖的 Linux 环境中，可从 `third_party/sglang` 运行配置和适配层回归：

```bash
python -m pytest -q \
  test/registered/unit/test_flashinfer_sparse_mla.py \
  test/registered/unit/test_model_overrides.py::TestGoldenModelOverrides::test_dsa_split_backend_resolution_pass
```

在 SM120 GPU 上，从 `third_party/custom_flashinfer` 运行内核回归：

```bash
python -m pytest -q tests/attention/test_sparse_mla_sm120.py -k glm53_nope
```
