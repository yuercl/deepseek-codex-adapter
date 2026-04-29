# DeepSeek Codex Adapter

[English README](README.md)

`DeepSeek Codex Adapter` 是一个本地代理，用来把 Codex CLI 使用的 OpenAI 兼容 `/v1/responses` 接口转换成 DeepSeek 的 Chat Completions 接口。

请求链路：

```text
Codex CLI -> CPA (本地适配器) -> DeepSeek API
```

这个适配器负责：

- OpenAI Responses API -> DeepSeek Chat Completions 协议转换
- 流式 SSE 输出
- Function / tool calling
- DeepSeek thinking / reasoning 模式
- 本地持久化 `reasoning_content` 缓存
- 基于 Codex `session_id` 的会话级缓存隔离

## 功能特性

- 支持 `deepseek-v4-pro`
- 支持 `deepseek-v4-flash`
- 将 reasoning 状态持久化到 `.cpa_state.json`
- 进程重启后仍可恢复 tool turn 的 reasoning
- 使用 `session_id` 为缓存做命名空间，避免不同会话串缓存
- 暴露 `/health` 和 `/v1/models` 端点，便于快速验证

## 环境要求

- Python 3.10+
- 可用的 DeepSeek API key
- Codex CLI

## 安装

克隆仓库后，创建虚拟环境并安装依赖：

```bash
python3 -m venv .venv
./.venv/bin/pip install -U pip
./.venv/bin/pip install -r requirements.txt
```

## 配置

配置读取顺序如下：

1. 适配器目录中的 `.env`
2. 进程环境变量

必需：

```bash
export DEEPSEEK_API_BALANCE_KEY="你的-deepseek-key"
```

可选：

```bash
export CPA_HOST="0.0.0.0"
export CPA_PORT="8080"
export CPA_STATE_PATH=".cpa_state.json"
export CPA_DEBUG="0"
export DEEPSEEK_BASE="https://api.deepseek.com/v1"
```

说明：

- `.env` 中的值优先于 shell 中导出的环境变量
- 适配器会在 `cpa.py` 同目录查找 `.env`
- 将 [.env.example](/data/deepseek-codex-adapter/.env.example) 复制为 `.env` 后再填写实际配置
- `CPA_STATE_PATH` 用于指定 reasoning 缓存文件路径
- `CPA_DEBUG=1` 会打印更详细的流式日志

示例初始化：

```bash
cp .env.example .env
```

## 启动适配器

```bash
./start_cpa.sh
```

指定端口：

```bash
./start_cpa.sh 8080
```

默认监听：

```text
http://0.0.0.0:8080
```

如果缺少 `.venv`，启动脚本会直接提示需要执行的初始化命令并退出。

## 验证服务是否正常

健康检查：

```bash
curl http://127.0.0.1:8080/health
```

查看模型列表：

```bash
curl http://127.0.0.1:8080/v1/models
```

## 在 Codex CLI 中使用

把 Codex CLI 的 OpenAI 兼容接口指向本地适配器。

典型配置：

- `base_url`: `http://127.0.0.1:8080/v1`
- `api_key`: 任意非空占位字符串
- model:
  - `deepseek-v4-pro`
  - `deepseek-v4-flash`

如果你通过环境变量配置 Codex，常见写法如下：

```bash
export OPENAI_BASE_URL="http://127.0.0.1:8080/v1"
export OPENAI_API_KEY="dummy"
```

如果你通过 Codex 的配置文件接入，只需要把 API base URL 指向同一个本地地址。

## 直接请求测试

可以先不经过 Codex，直接向本地适配器发送一个 OpenAI Responses 风格请求：

```bash
curl -N http://127.0.0.1:8080/v1/responses \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer dummy" \
  -d '{
    "model": "deepseek-v4-flash",
    "stream": true,
    "input": [
      {
        "type": "message",
        "role": "user",
        "content": [
          {
            "type": "input_text",
            "text": "9.11 and 9.8, which is greater?"
          }
        ]
      }
    ]
  }'
```

## 测试

运行请求转换相关测试：

```bash
./.venv/bin/pytest -q test_request_conversion.py
```

语法检查：

```bash
python3 -m py_compile cpa.py
```

## Reasoning 缓存

适配器会把 reasoning 状态存到：

```text
.cpa_state.json
```

当前缓存策略：

- Tool reasoning 按 `session_id::call_id` 持久化
- Message reasoning 按 `session_id::content_text` 持久化

这样既保留了重启恢复能力，也降低了不同 Codex 会话之间的缓存碰撞风险。

## 常见问题

### DeepSeek 返回 400：`reasoning_content` must be passed back

这通常表示 thinking 模式下，历史 tool turn 被重放了，但对应的 reasoning 上下文没有带回。

建议优先检查：

1. 适配器是否运行的是最新代码
2. 请求头里是否带了可用的 `session_id`
3. `.cpa_state.json` 是否存在且可写
4. 是否在新的 Codex 会话里复用了旧的工具调用历史

### `start_cpa.sh` 提示 `.venv/bin/python` 不存在

先创建虚拟环境并安装依赖：

```bash
python3 -m venv .venv
./.venv/bin/pip install -r requirements.txt
```

## 仓库主要文件

- `cpa.py`
- `start_cpa.sh`
- `requirements.txt`
- `test_request_conversion.py`
- `test_cpa.py`
