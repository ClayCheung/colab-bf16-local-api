# 用 Colab L4 跑 9B BF16，同时提供 OpenAI 和 Anthropic 兼容 API

把 [xtools-at 的 Heretic 9B 检查点](https://huggingface.co/xtools-at/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic/tree/fbccdc6adf70a1981e8f40e91a8370e428e4f998) 加载到 Colab GPU，通过仅监听本机的 SSH 转发给 Codex CLI 和 Claude Code。模型推理和请求内容在 Google Colab 虚拟机上处理。本仓库是针对文本交互的部署示例，模型权重从 Hugging Face 获取，适用模型卡所列许可证。

## 必须同时支持的两个接口

**每次部署必须同时提供 OpenAI 兼容接口和 Anthropic 兼容接口。** 两个本地地址共用同一台 L4 上的同一份 BF16 模型。交付时应提供两个 Base URL、模型 ID 和密钥文件位置。两个接口均通过 `python3 verify.py` 验收后，部署才算完成。

| 必须支持的协议 | 默认 Base URL | 支持的端点 | 使用方式 |
| --- | --- | --- | --- |
| OpenAI 兼容 | `http://127.0.0.1:18100/v1` | `GET /v1/models`、`POST /v1/chat/completions`、`POST /v1/responses`、`POST /v1/responses/input_tokens` | Codex CLI 使用 Responses。普通程序可用 Chat Completions。鉴权使用 `Authorization: Bearer <key>`。 |
| Anthropic 兼容 | `http://127.0.0.1:18101` | `POST /v1/messages` | Claude Code 或 Agent SDK 使用 Messages。原生 HTTP 请求可使用 `x-api-key: <key>` 和 `anthropic-version: 2023-06-01`。 |

## 先准备

- Google 账号和浏览器授权。免费 Colab 笔记本有机会分配 GPU，型号随资源变化。本文使用官方 SSH 通道，准备付费方案及正数 Compute Units 余额，推荐 Colab Pro。个人交互实验期间保持余额可用，虚拟机可能被回收。[Colab 官方 FAQ](https://research.google.com/colaboratory/faq.html)
- 本例固定原始 BF16、整模型单 GPU。实测 L4 可用 22.03 GiB，加载 9,409,813,744 个参数占 17.53 GiB。单张 T4 的标称显存为 16 GB，不适合本例；如果只有 T4，暂停并请机主决定。A100、G4、H100、高内存必须先获准。禁止自动购买计算单元。
- macOS 上验证过。以下命令按 Bash 编写，使用 `git`、`uv`、Python 3.12+、OpenSSH、`curl`。显卡在云端，模型下载需要远端约 20 GB 以上可用磁盘，宜预留 25 GB 或更多。本地可按需安装 Codex CLI 或 Claude Code。机器需要能够访问 Google 登录和 Colab，虚拟机需要能下载 PyPI 包和 Hugging Face 权重。
- 已验证版本为 Colab CLI 0.8.0、Transformers 5.22.1、Accelerate 1.15.0、LiteLLM 1.111.1、Codex CLI 0.165.0、Claude Code 2.1.333。

## 安装 CLI 与建立私有任务目录

在仓库根目录运行。若已经安装 CLI 且 `colab usage` 可以读出余额，可沿用该安装和登录。首次运行在本人的浏览器里按 Google 提示完成 OAuth。选择 ADC 的环境请按 CLI 提示配置，并保持每个步骤使用同一认证方式。

```bash
uv tool install --python 3.12 'google-colab-cli==0.8.0'
export PATH="$HOME/.local/bin:$PATH"
colab version
colab usage
colab sessions

umask 077
mkdir -p "$HOME/.local/state/colab-bf16"
export D="$(mktemp -d "$HOME/.local/state/colab-bf16/run-XXXXXX")"
export S="$(basename "$D")"
uv venv --python 3.12 "$D/gateway"
uv pip install --python "$D/gateway/bin/python" 'litellm[proxy]==1.111.1'
```

记录 D 与 S；后续终端复用这两个值。私有状态留在仓库外。宿主机使用代理时，把 localhost 和 127.0.0.1 加进 NO_PROXY。CLI 官方操作提示可通过 `colab skill` 查看。

## 选择一台已授权的 L4

**本任务新开。** `python3 vm.py new` 会先读取并记录余额、列出现有分配，再创建以 S 命名的标准 L4，并在 D 内写下所有权记录。不能读取正余额、返回意外硬件或没有配额时停止。创建成功后，只要测试或服务任务结束（包括部署失败），必须执行末尾的 release。

**机主已有。** 第一次确认机主指定的是哪个运行时、谁负责关机。若它已注册在本机 CLI 中，设置 SOURCE 为原状态文件的绝对路径、ORIGINAL 为其中获准的会话名，然后执行：

```bash
python3 bind_session.py "$SOURCE" "$ORIGINAL" "$D/sessions.json" "$S"
colab --config "$D/sessions.json" sessions
colab --config "$D/sessions.json" status -s "$S"
```

核对同一 endpoint 与 L4。纯 Drive 笔记本链接只定位文件；CLI 无法定位对应内核时先请机主提供已注册的会话，或在新建 CLI 会话后运行 `colab --config "$D/sessions.json" url -s "$S"` 打开对应笔记本。已运行本服务可直接复用现有地址和密钥。只关本任务自己开的机器。

## 加载模型并启动 API

```bash
./remote.sh load
./remote.sh serve
./local.sh
```

第一步安装推理依赖，检查原生 BF16、5 个权重分片及全部 775 个张量，验证参数均在 CUDA 上，先生成一个 token，再用中文短问答验收。同一个 Jupyter 内核会保留 model 和 tokenizer。若机主已经加载相同修订并验证过，可跳过 load 复用；serve 会再次检查修订、设备与精度。不要为换依赖重启他人内核。若要保存为笔记本，可把 load_bf16.py 的代码放入自己的 .ipynb，或用 colab log 导出执行记录。

第二步生成随机本地密钥并上传到专用路径。第三步以前台方式保持 SSH 和本地 LiteLLM 运行，另开终端做验收。Agent 可以保留这个进程并把进程号、日志路径交给机主。SSH 只转发回环地址，两个 API 均使用 D/api-key。脚本不创建公网入口。若端口已占用，先判断是否正是机主的服务；需要并行时挑选空闲的 OPENAI_PORT、ANTHROPIC_PORT，远端可在 serve 和 local 两步一致设置 BF16_PORT。同一运行时的 SSH 可能只能连接一次，出现 429 时复用现有转发或与机主协调。

## 在本机使用

在新的终端进入同一代码目录，重新导出相同 D、S 和自定义端口，运行 `python3 verify.py`。验收脚本向两个入口分别发送请求，并检查以下结果。

- **OpenAI**：无密钥访问模型列表返回 401，有密钥时列表包含目标模型。Chat Completions 流返回正文，以 `finish_reason: "stop"` 和 `[DONE]` 结束。Responses 能处理带 Codex 元数据的短问答。
- **Anthropic**：Messages 流返回正文，以 `stop_reason: "end_turn"` 和 `message_stop` 事件结束。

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

## 结束与交接

- 持续交互使用期间，交付地址、密钥文件位置、D、S、停止方法，和谁承担计算单元消耗。只要运行时仍分配，就可能继续消耗余额。
- 完成或出错后，结束本任务的 local.sh（前台 Ctrl+C）。如果本任务启动了远端 API，运行 `./remote.sh stop`。仅复用别人的服务时不执行该命令。
- **新开机器**运行 `python3 vm.py release`。按所有权记录核对 endpoint 后，它调用 `colab stop`、`colab sessions`，并等待十分钟后记录 `colab usage`。即使可选的 API 清理失败，也要继续回收自己开的 VM。**借用机器**按机主要求保留，不执行 VM release。

## 参考

[Colab CLI 源码和安装](https://github.com/googlecolab/google-colab-cli) · [Colab 的使用条件](https://research.google.com/colaboratory/faq.html) · [参考项目的 SSH 本地转发方案](https://github.com/alesha-pro/tools/tree/main/colab-g4-glm53) · [Claude Code 网关配置](https://code.claude.com/docs/en/llm-gateway) · [Codex 配置参考](https://developers.openai.com/codex/config-reference/)。参考项目使用 G4 和 GLM；本仓库的 BF16、L4 显存和客户端测试对应本文指定的 9B 权重。
