# 用 Colab 显卡跑自己的 9B 模型，接入本地 API

把 [xtools-at 的 Heretic 9B 检查点](https://huggingface.co/xtools-at/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic/tree/fbccdc6adf70a1981e8f40e91a8370e428e4f998) 加载到 Colab GPU，通过仅监听本机的 SSH 转发给 Codex CLI 和 Claude Code。模型推理和请求内容在 Google Colab 虚拟机上处理。本仓库是针对文本交互的部署示例，模型权重从 Hugging Face 获取，适用模型卡所列许可证。

**第一次用 Colab？** 准备好 Google 账号和本机终端就能开始。首次 Google 登录要在浏览器里授权；之后由 Agent 在终端选显卡、开机、连接和验收。你可以从零开始，不用准备 `.ipynb` 文件，也不用到 Colab 网站选运行时或点「连接」。

## 必须同时支持的两个接口

**每次部署必须同时提供 OpenAI 兼容接口和 Anthropic 兼容接口。** 两个本地地址共用同一台 GPU、同一份模型和同一把本机密钥。交付时应提供两个 Base URL、模型 ID 和密钥文件位置。两个接口均通过 `python3 verify.py` 验收后，部署才算完成。

| 必须支持的协议 | 默认 Base URL | 支持的端点 | 使用方式 |
| --- | --- | --- | --- |
| OpenAI 兼容 | `http://127.0.0.1:18100/v1` | `GET /v1/models`、`POST /v1/chat/completions`、`POST /v1/responses`、`POST /v1/responses/input_tokens` | Codex CLI 使用 Responses。普通程序可用 Chat Completions。鉴权使用 `Authorization: Bearer <key>`。 |
| Anthropic 兼容 | `http://127.0.0.1:18101` | `POST /v1/messages` | Claude Code 或 Agent SDK 使用 Messages。原生 HTTP 请求可使用 `x-api-key: <key>` 和 `anthropic-version: 2023-06-01`。 |

## 前置条件

- 本机使用 macOS 或 Linux、Bash、Git、Python 3.12 或更高版本、OpenSSH、curl 和 [uv](https://docs.astral.sh/uv/getting-started/installation/)。本次客户端验收在 macOS 上完成。要验收哪个客户端，就先安装哪个客户端：`codex --version`、`claude --version`。命令行工具需要能访问 Google 登录与 Colab，云端 VM 需要能访问 PyPI 和 Hugging Face。
- 用订阅 Gemini 时的 Google 账号登录。符合地区和付费档位条件的 Google AI 会员每月包含 Colab 计算单元，也可以使用已有的 Colab 付费余额。对本文的 SSH 连线先确认余额为正。免费笔记本可能获得 T4，分配随供给变化。账号已有权益时可以直接使用。[Google AI 权益](https://one.google.com/about/google-ai-plans/) · [Colab FAQ](https://research.google.com/colaboratory/faq.html)
- 首次安装可用下面的官方命令。本文验证时使用 Colab CLI 0.8.0。已经装好的用户从 `colab version` 开始，若版本有差异，用 `colab new --help` 和 `colab exec --help` 核对参数后沿用。首次登录时在自己的浏览器完成 Google 授权，并按终端提示粘贴授权码。已登录的安装可直接复用。[官方安装说明](https://github.com/googlecolab/google-colab-cli#installation)

```bash
# 仅在尚未安装时运行
uv tool install google-colab-cli
export PATH="$(uv tool dir --bin):$PATH"
colab version
colab usage
colab sessions
```

## 按显存选精度

T4（16 GB）有四个 GGUF 量化档可选。Agent 先检查实际空闲显存，把能放下的档位和文件大小告诉机主。机主已经指定就直接使用。尚未指定就等机主选择，再下载对应文件并用 llama.cpp 启动。L4（24 GB）原生支持 BF16，至少空余 20 GiB 时可使用原始精度。本次记录的 L4 可用 22.03 GiB，模型参数占用 17.53 GiB。已获准的 A100、H100、G4 在满足 BF16 和空余显存条件时也走原始精度路径。

| 版本 | 权重下载量 | 适用场景 |
| --- | ---: | --- |
| GGUF Q4_K_M | 5.78 GB | 四档中文件最小，能给上下文和推理缓存留出更多显存 |
| GGUF Q5_K_M | 6.64 GB | 想在文件大小和权重精度间折中时指定 |
| GGUF Q6_K | 7.56 GB | 有更多显存余量时指定 |
| GGUF Q8_0 | 9.79 GB | 四种量化中文件最大，长输入要实测 |
| 原始 BF16 Safetensors | 19.31 GB | L4 实测。A100、H100、G4 按显存估算也能容纳 |

GGUF 数字只计所选文本文件，BF16 是固定修订中五个权重文件的大小之和，均以十进制 GB 表示。磁盘要容纳下载文件，显存还要为推理和上下文预留空间。T4 路径只取一个预量化 GGUF 文件，BF16 路径下载原始 Safetensors。T4 预检按「所选文件大小（GiB）加 3 GiB」估算显存需求。若选定的档位超出当前预算，脚本会停止，Agent 应报告原因并让机主重新选择。实测记录和硬件估算分别标在上表。[固定 GGUF 文件清单](https://huggingface.co/mradermacher/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic-GGUF/tree/a713868aa6cd2df2225dee8f77d1b8b07414d742) · [原始权重](https://huggingface.co/xtools-at/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic/tree/fbccdc6adf70a1981e8f40e91a8370e428e4f998)

## 复用或新建

**已经有可用 API。** 向机主确认本地地址、服务对应的 GPU 和密钥文件。将 `D` 设为原来的私有目录（其中有 `api-key`），按原配置导出 `OPENAI_PORT` 和 `ANTHROPIC_PORT`，直接跳到「在本机使用」。无需重新加载模型或再次打开 SSH。若后续要维护该服务，沿用原始会话名 `S` 和状态文件。

**还没有可用 API。** 新开机器和借用现有机器都先准备一个私有任务目录。在 Bash 中运行以下命令；若教程给了固定提交，进入仓库后先 checkout 该提交。有现成代码目录就直接进入该目录。

```bash
git clone https://github.com/ClayCheung/colab-bf16-local-api.git
cd colab-bf16-local-api

umask 077
mkdir -p "$HOME/.local/state/colab-bf16"
export D="$(mktemp -d "$HOME/.local/state/colab-bf16/run-XXXXXX")"
export S="$(basename "$D")"
uv venv --python 3.12 "$D/gateway"
uv pip install --python "$D/gateway/bin/python" 'litellm[proxy]==1.111.1'
printf '第二个 Bash 终端用这行恢复任务：\ncd %q && export D=%q S=%q\n' "$PWD" "$D" "$S"
```

`S` 是本地会话名，`D/sessions.json` 是 Colab CLI 通过 `--config` 读写的本地运行时记录，内含连接凭据。它由开机或绑定步骤创建，留在这台电脑的私有目录。Google Drive 里的 `.ipynb` 用于保存笔记本内容，和会话记录各有用途。第二个终端沿用原任务目录、会话名和自定义端口。

### 新用户用 CLI 开机

已经有机主指定的运行时时，请跳到「复用已有运行时」。从零部署时先查余额，读不到余额或余额不足就停下来问机主。T4、L4 可按任务选择；A100、H100、G4 和高内存须先获机主明确批准。禁止购买单元。首次按原始 BF16 部署时选 L4，只执行下面第一行。

```bash
python3 vm.py new --gpu L4
# 如已选择 T4 和量化版本，改用：python3 vm.py new --gpu T4
# 机主明确批准 A100 后可改用：python3 vm.py new --gpu A100 --approved-premium
```

`vm.py` 会把开机前的 `colab usage` 写入任务目录，然后调用 `colab --config "$D/sessions.json" new -s "$S" --gpu L4`（或所选型号）。只运行一次 `vm.py` 即可。CLI 向 Google 申请机器并记录新 endpoint，`vm.py` 另外记录归属，供停机时核对。没有配额或指定型号不可用时，记录错误并询问机主。高端型号同理可填 H100 或 G4。开机脚本默认不传 `--high-mem`。L4 只有 Colab 提供的一种宿主内存规格，实际以分配结果为准。

用同一份会话记录检查运行时：

```bash
colab --config "$D/sessions.json" status -s "$S"
colab --config "$D/sessions.json" exec -s "$S" --timeout 900 <<'PYGPU'
import torch
print(torch.cuda.get_device_name(0), f"空闲显存 {torch.cuda.mem_get_info(0)[0] / 2**30:.2f} GiB")
PYGPU
```

第一条应显示任务会话、endpoint 和所选 GPU，第二条会连接远端 Python 内核，并打印实际卡名和空闲显存。核对成功后直接进入「加载模型并启动 API」。选卡、连接和后续请求都在 CLI 中完成。

### 复用已有运行时

先请机主明确指定要借哪台机器、结束时是否保留。用 `colab sessions` 查看账号分配；用机主提供的 endpoint 和显卡核对。仅有一个 Google Drive 笔记本链接时，链接能定位文件，不能说明它目前连接哪个运行时。若没有能匹配该 endpoint 和内核的本地 CLI 记录，先向机主确认；需要新开时另走上面的开机路径。即使账号只列出一台同型号机器，也要先确认就是机主授权的那台。

已有对应 CLI 记录时，令 `SOURCE` 指向它的状态文件（默认通常是 `$HOME/.config/colab-cli/sessions.json`），`ORIGINAL` 为该记录的会话名。先检查来源，再仅复制获准的会话。第二个 `status` 应显示同一 endpoint 和 GPU。

```bash
colab --config "$SOURCE" status -s "$ORIGINAL"
python3 bind_session.py "$SOURCE" "$ORIGINAL" "$D/sessions.json" "$S"
colab --config "$D/sessions.json" status -s "$S"
```

首次开机和绑定已有机器是两条独立路径。只有本任务通过 `vm.py new` 新开的机器才会有本任务的 `owned.json`。

## 加载模型并启动 API

在已绑定会话的仓库目录先确定精度。使用 L4 等 GPU 跑原始权重时，设置 `export MODEL_PRECISION=bf16`。机主明确要求 BF16 时，显存不足就报告原因。

使用 T4 时，在 `Q4_K_M`、`Q5_K_M`、`Q6_K` 和 `Q8_0` 中选一档。Agent 将机主选定的完整档名赋给 `MODEL_PRECISION` 并导出。亲自在 Bash 里操作，也可以输入：

```bash
read -r -p '请输入选定的 GGUF 档名：' MODEL_PRECISION
export MODEL_PRECISION
```

如果 T4 上尚未选档，直接运行 `./remote.sh load`（未设置精度或使用 `auto`）会在下载前停止，并列出符合当前显存预算的档位。确认精度后再运行：

```bash
./remote.sh load && ./remote.sh serve && ./local.sh
```

BF16 路径使用 Transformers 检查已加载参数的精度和设备。GGUF 路径校验所选文件的 SHA256，默认单路请求、16,384 token 上下文，使用固定版本的 CUDA 版 [llama.cpp](https://github.com/ggml-org/llama.cpp/releases/tag/b12900)。脚本先探测发行版的 CUDA 程序，必要时在运行时使用 Git、CMake 和 nvcc 编译。首次编译较慢，可在原任务目录复用构建缓存。先用极短请求检查生成，再验收下文的两个接口和客户端。机主已有在线服务时，先复用它及其密钥；需要使用已经加载的 BF16 内核时，先核对模型修订和精度。

`remote.sh load` 和 `remote.sh serve` 通过 `colab exec` 将仓库脚本送入已选内核，第二步还会创建密钥并上传到该会话。`local.sh` 使用官方 `colab ssh --proxy-mode` 作为 OpenSSH 的连接通道，并启动本地 LiteLLM 网关。等终端显示 `Both local listeners are ready` 后保持它运行，在第二个终端恢复任务环境并验收。Agent 可以保留这个进程并把进程号、日志路径交给机主。SSH 只转发回环地址，两个 API 均使用 D/api-key。脚本不创建公网入口。若端口已占用，先判断是否正是机主的服务；需要并行时挑选空闲的 OPENAI_PORT、ANTHROPIC_PORT，远端可在 serve 和 local 两步一致设置 BF16_PORT。同一运行时的 SSH 可能只能连接一次，出现 429 时复用现有转发或与机主协调。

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

本次实测先在 Colab 网页选卡并连接了一台 L4，随后复用这台机器，验证原始 BF16 和本机的 Codex CLI 0.165.0、Claude Code 2.1.333、Python Claude Agent SDK 0.2.189。三个客户端都调用了本机工具，读取临时文件中的随机内容并在最终回答中返回。同一模型的 OpenAI 和 Anthropic 流均正常停止。从零开机的命令已按 [Colab CLI 0.8.0 源码](https://github.com/googlecolab/google-colab-cli/blob/v0.8.0/src/colab_cli/commands/session.py)核对，本次 GPU 实测使用的是上述已有 L4。要复测 SDK，可在上面的本地私有环境运行：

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
