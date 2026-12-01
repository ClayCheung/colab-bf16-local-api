# 用 Colab 显卡跑自己的 9B 模型，接入本地 API

把 [xtools-at 的 Heretic 9B 检查点](https://huggingface.co/xtools-at/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic/tree/fbccdc6adf70a1981e8f40e91a8370e428e4f998) 加载到 Colab GPU，通过仅监听本机的 SSH 转发给 Codex CLI 和 Claude Code。模型推理和请求内容在 Google Colab 虚拟机上处理。本仓库是针对文本交互的部署示例，模型权重从 Hugging Face 获取，适用模型卡所列许可证。

## 必须同时支持的两个接口

**每次部署必须同时提供 OpenAI 兼容接口和 Anthropic 兼容接口。** 两个本地地址共用同一台 GPU、同一份模型和同一把本机密钥。交付时应提供两个 Base URL、模型 ID 和密钥文件位置。两个接口均通过 `python3 verify.py` 验收后，部署才算完成。

| 必须支持的协议 | 默认 Base URL | 支持的端点 | 使用方式 |
| --- | --- | --- | --- |
| OpenAI 兼容 | `http://127.0.0.1:18100/v1` | `GET /v1/models`、`POST /v1/chat/completions`、`POST /v1/responses`、`POST /v1/responses/input_tokens` | Codex CLI 使用 Responses。普通程序可用 Chat Completions。鉴权使用 `Authorization: Bearer <key>`。 |
| Anthropic 兼容 | `http://127.0.0.1:18101` | `POST /v1/messages` | Claude Code 或 Agent SDK 使用 Messages。原生 HTTP 请求可使用 `x-api-key: <key>` 和 `anthropic-version: 2023-06-01`。 |

## 前置条件

- 本机使用 macOS 或 Linux、Bash、Git、Python 3、OpenSSH、curl 和 [uv](https://docs.astral.sh/uv/getting-started/installation/)。本次客户端验收在 macOS 上完成。要验收哪个客户端，就先安装哪个客户端：`codex --version`、`claude --version`。命令行工具需要能访问 Google 登录与 Colab，云端 VM 需要能访问 PyPI 和 Hugging Face。
- 用订阅 Gemini 时的 Google 账号登录。符合地区和付费档位条件的 Google AI 会员每月包含 Colab 计算单元，也可以使用已有的 Colab 付费余额。对本文的 SSH 连线先确认余额为正。免费笔记本可能获得 T4，分配随供给变化。账号已有权益时可以直接使用。[Google AI 权益](https://one.google.com/intl/en/about/google-ai-plans/?gl=US&hl=en) · [Colab FAQ](https://research.google.com/colaboratory/faq.html)
- Colab CLI 验证版本 0.8.0。首次登录时在自己的浏览器完成授权，并按终端提示粘贴授权码。已登录的安装可直接复用。

```bash
# 仅在尚未安装时运行
uv tool install --python 3.12 'google-colab-cli==0.8.0'
export PATH="$(uv tool dir --bin):$PATH"
colab version
colab usage
colab sessions
```

## 按显存选精度

同一款 9B 模型，L4 24 GB 上已实测原始 BF16，约 94 亿个参数占 17.53 GiB。T4 16 GB 放不下完整 BF16 权重。下面按权重文件大小估算常见选择。长上下文、并发和推理缓存都会额外占用显存，下载文件看磁盘，加载运行看 GPU。

| 格式 | 选定发布版本的下载量 | 怎么选 |
| --- | ---: | --- |
| GGUF Q4_K_M | 5.78 GB | T4 上优先预留较多空间给上下文 |
| GGUF Q5_K_M | 6.64 GB | T4 的折中选项 |
| GGUF Q6_K | 7.56 GB | T4 可估选，给权重分配更多空间 |
| GGUF Q8_0 | 9.79 GB | T4 可估选，先按自己的上下文检查余量 |
| 原始 BF16 Safetensors | 19.31 GB | L4 可直接使用；A100、H100、G4 按显存估算也能容纳 |

GGUF 数字是同一转换者发布的**文本权重文件**，不含独立的视觉投影文件；BF16 是官方检查点五个文件的下载总量（包含 MTP 分片）。仓库部署脚本使用 Transformers，`bf16` 直接加载原始权重，`int4` / `int8` 使用 bitsandbytes 加载时量化，同样需要下载原始文件。若选择表中具体的 GGUF 文件，应配合支持该模型的 llama.cpp 类后端；本文双接口脚本使用的是前述 Transformers 路径。T4 与高端卡的选型属于容量估算。[GGUF 文件清单](https://huggingface.co/mradermacher/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic-GGUF/tree/a713868aa6cd2df2225dee8f77d1b8b07414d742) · [原始检查点](https://huggingface.co/xtools-at/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic/tree/fbccdc6adf70a1981e8f40e91a8370e428e4f998)

如果想下载表中某个 GGUF 文本文件，在有磁盘空间的目标机器上执行下例，把文件名末尾换成对应的量化名即可。下文的 Transformers 部署会自动取得原始权重，可直接跳过这条命令。

```bash
uvx --from huggingface_hub hf download mradermacher/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic-GGUF \
  DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic.Q5_K_M.gguf \
  --revision a713868aa6cd2df2225dee8f77d1b8b07414d742 --local-dir ./weights
```

## 复用或新建

**已经有可用 API。** 向机主确认本地地址、服务对应的 GPU 和密钥文件。将 `D` 设为原来的私有目录（其中有 `api-key`），按原配置导出 `OPENAI_PORT` 和 `ANTHROPIC_PORT`，直接跳到「在本机使用」。无需重新加载模型或再次打开 SSH。若后续要维护该服务，沿用原始会话名 `S` 和状态文件。

**只有运行时，或需要新开。** 先执行 `git clone https://github.com/ClayCheung/colab-bf16-local-api.git` 和 `cd colab-bf16-local-api`，再在根目录执行下面的准备命令。有从教程传来的固定提交时先 checkout 该提交。将 `D`、`S`、仓库绝对路径和自定义端口记到本任务的私有记录；第二个终端要恢复相同值。

```bash
umask 077
mkdir -p "$HOME/.local/state/colab-bf16"
export D="$(mktemp -d "$HOME/.local/state/colab-bf16/run-XXXXXX")"
export S="$(basename "$D")"
uv venv --python 3.12 "$D/gateway"
uv pip install --python "$D/gateway/bin/python" 'litellm[proxy]==1.111.1'
```

**复用已获准的运行时。** 用 `SOURCE` 指向已有的 CLI 状态文件（默认位置通常是 `~/.config/colab-cli/sessions.json`）；`ORIGINAL` 是其中获准的会话名。通过下面的命令仅绑定这个运行时，再对照机主提供的 endpoint、GPU 和内核。Drive 笔记本链接只能定位文件。

```bash
python3 bind_session.py "$SOURCE" "$ORIGINAL" "$D/sessions.json" "$S"
colab --config "$D/sessions.json" sessions
colab --config "$D/sessions.json" status -s "$S"
```

**新开运行时。** 先用 `colab usage` 查余额，读不到或余额不足就停下来问机主。T4、L4 按任务选；A100、H100、G4 和高内存在机主明确批准后才能申请。禁止购买单元。以下命令按需求**只选一条**，并保留任务的所有权记录。

```bash
python3 vm.py new --gpu L4
# 或：python3 vm.py new --gpu T4
# 机主已同意该型号时：python3 vm.py new --gpu A100 --approved-premium
```

高端型号同理可填 H100 或 G4；本例不申请高内存宿主。若 Colab 当时没有机型或配额，保留错误信息并询问机主。不要擅自升级或释放其他会话。

## 加载模型并启动 API

在同一个 shell 选择精度。L4、A100、H100、G4 默认使用 `bf16`。T4 需要机主同意量化，可选 `int4` 或 `int8`。云端预留至少 25 GB 可用磁盘。模型始终来自相同的源检查点。

```bash
export MODEL_PRECISION=bf16    # T4 选择 int4 或 int8
./remote.sh load
./remote.sh serve
./local.sh
```

第一步安装固定依赖，检查同一修订的原始张量与实际加载精度。BF16 核对原生支持及 CUDA 上的参数；INT4/INT8 核对量化层与设备。先生成一个 token，再用中文短问答验收。同一个 Jupyter 内核会保留 model 和 tokenizer。若机主已经加载相同修订并验证过，可跳过 load 复用；serve 会再次检查修订、设备与精度。不要为换依赖重启他人内核。若要保存为笔记本，可把 load_bf16.py 的代码放入自己的 .ipynb，或用 colab log 导出执行记录。

第二步生成随机本地密钥并上传到专用路径。第三步以前台方式保持 SSH 和本地 LiteLLM 运行，另开终端做验收。Agent 可以保留这个进程并把进程号、日志路径交给机主。SSH 只转发回环地址，两个 API 均使用 D/api-key。脚本不创建公网入口。若端口已占用，先判断是否正是机主的服务；需要并行时挑选空闲的 OPENAI_PORT、ANTHROPIC_PORT，远端可在 serve 和 local 两步一致设置 BF16_PORT。同一运行时的 SSH 可能只能连接一次，出现 429 时复用现有转发或与机主协调。

## 在本机使用

在新的终端进入同一代码目录，重新导出相同 D、S 和自定义端口，运行 `python3 verify.py`。如需两个真实客户端验收，运行 `python3 verify.py --clients codex claude`。安装 Python Claude Agent SDK 后可加 `sdk`（用安装它的 Python 运行验收脚本）。验收脚本向两个入口分别发送请求，并检查以下结果。

- **OpenAI**。无密钥访问模型列表返回 401，有密钥时列表包含目标模型。Chat Completions 流返回正文，以 `finish_reason: "stop"` 和 `[DONE]` 结束。Responses 能处理带 Codex 元数据的短问答。
- **Anthropic**。Messages 流返回正文，以 `stop_reason: "end_turn"` 和 `message_stop` 事件结束。

```bash
# OpenAI 兼容接口，密钥通过 stdin 传给 curl
printf 'Authorization: Bearer %s\n' "$(cat "$D/api-key")" |
  curl --noproxy '*' -fsS -H @- -H 'Content-Type: application/json' \
  "http://127.0.0.1:${OPENAI_PORT:-18100}/v1/chat/completions" \
  -d '{"model":"xtools-at/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic","messages":[{"role":"user","content":"只回答城市名：中国的首都是哪里？"}],"max_tokens":32}'

# Anthropic 兼容接口，同一个模型和密钥，使用 Messages 格式
printf 'x-api-key: %s\n' "$(cat "$D/api-key")" |
  curl --noproxy '*' -fsS -H @- -H 'anthropic-version: 2023-06-01' \
  -H 'Content-Type: application/json' \
  "http://127.0.0.1:${ANTHROPIC_PORT:-18101}/v1/messages" \
  -d '{"model":"xtools-at/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic","messages":[{"role":"user","content":"只回答城市名：中国的首都是哪里？"}],"max_tokens":32}'

# Codex CLI，独立的轻量设置，仅本次调用生效
./codex-local.sh --skip-git-repo-check 'Do not use tools. Reply with only the digit for 6 + 3.'

# Claude Code，进交互会话；也可只发一问
./claude-local.sh
./claude-local.sh -p '只回复一个数字：四加五等于几？' --tools "" --no-session-persistence
```

Codex 接口走 `wire_api="responses"`，使用 `COLAB_MODEL_KEY` 鉴权。脚本默认只读、关闭本次调用的插件等扩展，以控制单张 L4 的显存开销。需要更换工作目录可传 `-C /path/to/project`；需要读写或更多工具时，单独验证该工作负载。Claude Code 使用的 base URL 结尾不带 /v1。SDK 启动 Claude Code 的子进程时传入相同的环境变量；排查工具可用性可要求它用 Read 读取一个含随机短串的临时文件，核对调用、工具结果和最终回复三个事件。

如要让裸 `claude` 持久默认使用本地模型，先备份 `~/.claude/settings.json`，再将下列字段合并进其 `env` 对象并保留其他设置。将 token 占位符替换成 D/api-key 中的实际值，模型字段都写完整 ID。私有配置文件设为 0600，不提交到仓库。恢复默认时还原备份。

```json
{
  "env": {
    "ANTHROPIC_BASE_URL": "http://127.0.0.1:18101",
    "ANTHROPIC_AUTH_TOKEN": "<本机 D/api-key 的内容>",
    "ANTHROPIC_MODEL": "xtools-at/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic",
    "ANTHROPIC_DEFAULT_HAIKU_MODEL": "xtools-at/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic",
    "ANTHROPIC_DEFAULT_SONNET_MODEL": "xtools-at/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic",
    "ANTHROPIC_DEFAULT_OPUS_MODEL": "xtools-at/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic",
    "CLAUDE_CODE_SUBAGENT_MODEL": "xtools-at/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic"
  }
}
```

本次在现有 L4 上实测 Codex CLI 0.165.0、Claude Code 2.1.333、Python Claude Agent SDK 0.2.189。三者分别调用本机工具，读取临时文件中的随机内容并在最终回答中返回；同一模型的 OpenAI 和 Anthropic 流都正常停止。要复测 SDK，可在上面的本地私有环境运行：

```bash
uv pip install --python "$D/gateway/bin/python" 'claude-agent-sdk==0.2.189'
"$D/gateway/bin/python" verify.py --clients sdk
```

两个接口也可供能设置 Base URL、模型 ID、密钥，且使用上表所列协议的其他本机工具。云端服务里的 `127.0.0.1` 指向该服务自己的机器；托管在别处的应用无法直接访问你电脑上的回环地址。若丢失隧道，先用已知的 D、S 查询会话，再重新启动本任务的 `local.sh` 并验收。如果云端 VM 已被回收，按新任务重新申请、加载和验收。

## 结束与交接

- 持续交互使用期间，交付地址、密钥文件位置、D、S、停止方法，和谁承担计算单元消耗。只要运行时仍分配，就可能继续消耗余额。
- 完成或出错后，结束本任务的 local.sh（前台 Ctrl+C）。如果本任务启动了远端 API，运行 `./remote.sh stop`。仅复用别人的服务时不执行该命令。
- **新开机器**运行 `python3 vm.py release`。按所有权记录核对 endpoint 后，它调用 `colab stop`、`colab sessions`，并等待十分钟后记录 `colab usage`。即使可选的 API 清理失败，也要继续回收自己开的 VM。**借用机器**按机主要求保留，不执行 VM release。

## 参考

[Colab CLI 源码和安装](https://github.com/googlecolab/google-colab-cli) · [Colab 的使用条件](https://research.google.com/colaboratory/faq.html) · [参考项目的 SSH 本地转发方案](https://github.com/alesha-pro/tools/tree/main/colab-g4-glm53) · [Claude Code 网关配置](https://code.claude.com/docs/en/llm-gateway) · [Codex 配置参考](https://developers.openai.com/codex/config-reference/)。参考项目使用 G4 和 GLM；本仓库的 L4 BF16 和客户端实测对应本文指定的 9B 权重。
