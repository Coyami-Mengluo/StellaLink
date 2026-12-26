# 用局域网设备调用手机上的模型

StellaLink 0.7.0 提供 [Chat Completions](https://platform.openai.com/docs/api-reference/chat/create)、原生 OpenAI 函数调用和[模型列表](https://platform.openai.com/docs/api-reference/models/list)。客户端连接手机，推理和模型文件留在手机。使用手机生成的密钥即可，无需向外部推理平台申请密钥。

要让电脑直接提供聊天服务，请参阅 [Windows API 与 Agent 连接说明](windows-api.md)。

## Windows 分层协同

0.8.0 起可在手机端把局域网端口切换为分层协同模式。普通聊天 API 和分层服务互斥。请在 **设备 → 局域网 API** 打开 **Windows 分层协同**，在模型列表里指定兼容的 GGUF，选择手机 CPU 或 Vulkan 后启动。该模式单独建立 StellaLink 后段会话，保留原有聊天引擎设置。Windows 端选择 **分层协同** 和相同文件，核对服务地址、证书 SHA-256 指纹和密钥，再点 **验证连接和分层**。

分层连接只用 HTTPS。Windows 在发送密钥前校验本次服务的证书指纹、IP 与有效期。双方核对单文件 SHA-256、层数、分界点、隐藏维度和上下文配置。握手完成后使用 `/v1/stella/layers` 的专用升级协议。电脑传输每批 FP32 隐藏向量，手机按位置连续运行后段层。需要预测时手机只返回最后一行，电脑执行输出投影和采样。中间向量具有隐私敏感性，请只连接可信设备。

每个请求独立建立会话。模型或位置不匹配、非有限值、证书校验失败或生成中断线时，当前请求停止。手机端关闭服务会释放对应缓存。两端配置方法和限制见 [Windows 说明](../windows/README.md)。

## 普通聊天 API 连接步骤

1. 手机和客户端连接同一私人网络，确认能直接访问彼此。手机端支持有内网 IPv4 的 Wi-Fi 和有线网络。访客网络或路由器的设备隔离可能阻止连接。
2. 在手机上进入 **模型 → 本地模型**，加载需要的模型。在 **设备 → 局域网 API → 设置局域网 API** 里检查端口并点 **开启服务**。服务默认关闭，端口预填 8080，可改为 1024 至 65535 中未占用的端口。
3. 在客户端选择 OpenAI 兼容的 Chat Completions 模式，使用手机 **连接信息** 中的三项。下面的地址只作示例。

| 客户端字段 | 在手机上复制 | 示例或说明 |
| --- | --- | --- |
| Base URL | 服务地址 | `https://192.168.1.23:8080/v1`，包含一次 `/v1` |
| API Key | 访问密钥 | 仅填密钥本身，形如 `sk-sl-…` |
| Model | 模型 ID | `Qwen3-0.6B-Q8_0`，以当前手机显示为准 |

4. 默认 HTTPS 模式下，点 **导出本次服务证书**，通过可信方式把公开的 `StellaLink.pem` 交给客户端，用它校验此连接。可核对手机显示的 SHA-256 指纹。证书只适用于本次开启时的手机 IP。无需把证书安装成系统全局信任根。客户端如果提供的是完整请求 URL 字段，可在服务地址后加 `/chat/completions`。
5. 在客户端发一条短消息。手机显示推理进度和完成次数。客户端看到正常回答后即可开始多轮对话。对于大型 MoE，建议启用流式模式并适当延长超时。

访问密钥为 256 位随机密钥，首次生成后固定保存在应用私有目录（不参与 Android 备份），重启服务或应用后无需重新配置；可在连接信息页按需查看、复制或手动 **重置**（重置后旧密钥立即失效，已认证但尚未执行的旧请求返回 401，活动旧请求停止并清理）。HTTPS 证书仍按每次开启服务重新生成。只向可信设备提供密钥。

**仅支持 HTTP 的客户端** 可以在开启前关闭 HTTPS 并确认风险。HTTP 会以明文传送密钥、问题和回答。仅在可信、受控的私人网络内使用。请勿把手机端口映射到公网，也不要把密钥放进 URL、截图、共享配置或日志。默认 HTTPS 的密钥使用方法参考 [RFC 6750 的令牌保护建议](https://www.rfc-editor.org/rfc/rfc6750#section-5.2)。

## 最小客户端

以下示例使用 Python 3 标准库。在客户端将公开证书放到当前目录，运行时粘贴手机显示的 HTTPS 服务地址和密钥。脚本直接连接手机，读取当前模型并流式显示回答。

```python
import getpass
import http.client
import json
import ssl
from urllib.parse import urlsplit

url = urlsplit(input("手机 HTTPS 服务地址 ").strip())
if url.scheme != "https" or url.path.rstrip("/") != "/v1":
    raise ValueError("请粘贴包含 /v1 的 HTTPS 服务地址")
key = getpass.getpass("本次访问密钥 ").strip()
ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
ctx.load_verify_locations(cafile="StellaLink.pem")
headers = {"Authorization": "Bearer " + key, "Content-Type": "application/json"}

def request(method, path, body=None):
    conn = http.client.HTTPSConnection(url.hostname, url.port, context=ctx, timeout=600)
    data = None if body is None else json.dumps(body).encode()
    conn.request(method, "/v1" + path, data, headers)
    reply = conn.getresponse()
    if reply.status != 200:
        raise RuntimeError(reply.status, reply.read().decode())
    return reply

with request("GET", "/models") as reply:
    model = json.load(reply)["data"][0]["id"]

payload = {
    "model": model,
    "messages": [{"role": "user", "content": "中国的首都是哪里？"}],
    "max_tokens": 64,
    "temperature": 0,
    "stream": True,
    "stream_options": {"include_usage": True},
}
with request("POST", "/chat/completions", payload) as reply:
    for line in reply:
        if not line.startswith(b"data: "):
            continue
        if line.strip() == b"data: [DONE]":
            break
        chunk = json.loads(line[6:])
        if "error" in chunk:
            raise RuntimeError(chunk["error"])
        for choice in chunk["choices"]:
            print(choice["delta"].get("content", ""), end="", flush=True)
print()
```

如果希望一次接收完整结果，把 `stream` 设为 `false` 并删除 `stream_options`。读取 JSON 中的 `choices[0].message.content`。客户端无需 USB、ADB 或模型权重。

## 接口约定

按 HTTP/1.1 发送，每个连接处理一个请求。两个端点都要求 `Authorization: Bearer <本次访问密钥>`。地址使用手机展示的 IP 和端口，直接连接。浏览器跨来源请求、转发代理头、分块上传与压缩请求体不在支持范围内。POST 采用 UTF-8 JSON，带正确的 `Content-Length`，正文最多 8 MiB。

| 方法和路径 | 行为 |
| --- | --- |
| `GET /v1/models` | 返回包含一个当前模型的 `data` 列表。不会枚举手机文件或未加载的模型。 |
| `POST /v1/chat/completions` | 普通 JSON 回复或 `text/event-stream`。服务不提供远程文件管理、下载、换模或历史记录访问。 |

| 字段 | 行为 |
| --- | --- |
| `model` | 必填，与模型列表返回的 ID 一致 |
| `messages` | 必填，1 至 4096 条。开头可有 `system`、`developer`，后接 `user`、`assistant`、`tool`；最后一条为 `user` 或完整工具结果的 `tool`。普通内容支持字符串及 `type=text` 的纯文本数组 |
| `tools` | 最多 128 个 `type: "function"` 工具。function 包含 name、可选 description 和 parameters JSON Schema；省略 parameters 表示无参数。parameters 必须是 JSON 对象，可以用 anyOf / oneOf / $defs 等组合关键词，不要求根 type 为 object |
| `tool_choice` | 默认有工具时 auto、否则 none。支持 auto、none、required、`{"type":"function","function":{"name":"函数名"}}`；指定名称必须已定义 |
| `parallel_tool_calls` | 可选布尔值，默认 true；false 限制本轮最多一个调用 |
| `max_tokens` 或 `max_completion_tokens` | 可选，正整数。两者选其一，还受手机输出上限和模型剩余上下文限制 |
| `temperature` | 0 至 2，省略时沿用手机设置。0 使用贪心解码 |
| `top_p`、`seed` | 前者为 0 至 1，默认 0.9，在最多 40 个候选中采样。后者为可选 32 位有符号整数 |
| `stop` | 字符串或最多 4 个字符串组成的数组，单个长度为 1 至 256 个 UTF-16 代码单元。跨输出片段生效，停止词从正文中移除 |
| `stream`、`stream_options.include_usage` | 流式开关默认关闭。打开后可额外请求结束前的用量事件 |

每次调用都由客户端发送本轮需要的完整历史。请求使用当前模型实际加载的计算路径和上下文。远端无法切换手机模型、驱动或持久化偏好。支持思考开关的模板使用直接回答模式。模型自行生成的开头 `<think>…</think>` 会在发送 JSON 或 SSE 前过滤，词元仍计入生成额度。若额度在思考结束前用完，正文可能为空。每次只生成一条回答。当前不支持图像、结构化输出、Responses API 或嵌入向量接口。未列出的参数没有兼容性保证。

流式回复先给角色，再给 `delta.content` 或带 index 的 `delta.tool_calls`。完整工具调用校验后一起发送 name 和 JSON arguments；普通文本仍逐段发送，半截工具标记不会混进正文。客户端应按 index 累积字段，不依赖固定分块。结束原因为 tool_calls、stop 或 length。请求用量统计时，结束原因之后追加 choices 为空的统计事件，最后是 `data: [DONE]`。没有新内容时每约 8 秒发送 SSE 注释保活。流开始后收到 error，应将本次结果视为未完成，不执行已收到的调用。用量按实际编码和生成的词元统计，可能包含被移除的停止词及工具标记。

## Agent / Tool Calling

OpenAI SDK 使用 `client.chat.completions.create`。OpenCode、LangChain 等需选 **OpenAI-compatible Chat Completions** 后端，不是 Responses 后端。MCP 工具由客户端 Agent 转成 function 定义并自行执行；本服务不是 MCP Server，不连接任意 MCP 地址，也不在手机上执行模型输出。

### 工具历史与校验

- assistant.tool_calls 的每项包含唯一 id、`type: "function"`、function.name 和**字符串形式**的 function.arguments（有效 JSON 对象）。有调用时 assistant.content 可省略、为空或 null。
- 执行后为每个 ID 添加 `{"role":"tool","tool_call_id":"call_…","content":"结果文本"}`。必须补齐全部结果再继续 user/assistant 消息；可以乱序提交，模板会按原调用顺序排列。孤立、重复、遗漏 ID 返回 400。
- 函数名为 1–128 位 ASCII 字母、数字及 `_ . / : -`，例如 `mcp.weather/lookup:current.v1`；描述最多 8192 字符；单个 schema / 参数 JSON 最多 65536 字符；每条历史及每轮输出最多 64 个调用。JSON 最多 64 层、262144 个值、8 MiB 请求体，并拒绝重复键、超过 100 字符的字段名和非法 UTF-8。输入仍受模型实际上下文限制，放宽 JSON 结构并不增加模型上下文容量。
- schema 仅作提示并校验基础结构，**没有 JSON Schema 约束解码**。`strict:true` 接受但作为普通提示工具处理，不保证严格模式；非布尔 strict 返回 400。支持 anyOf / oneOf / allOf、$defs、additionalProperties、布尔子 schema 等；本地引用可用于 XML 参数类型判断，远程 `$ref` 永不访问、下载或执行。客户端必须复核参数类型、范围、必填项和权限，禁止直接 eval/执行模型输出。
- tools 项、function 定义、历史 tool_calls 项及其 function 中未知的 cache_control 等扩展被忽略，不进入提示。此兼容放宽仅针对这些嵌套位置，不启用内置远程工具；tool_choice 的未知字段、旧版 functions/function_call 和其他未实现的高风险功能仍拒绝。
- auto 允许自然语言回答；none 不注入可用工具且关闭输出调用解析；required / 指定函数会提示并后置核验。没有合法调用时返回 502 `tool_choice_not_satisfied`，不会伪造调用。parallel_tool_calls:false 违反时也返回 502；这些并非语法约束。
- 非法、未结束、超长调用块、未知函数、非对象 arguments 安全保留为普通文本。auto 下可以返回该文本；required 下仍需上述后置核验。SSE 的 error + [DONE] 表示失败，不能只看 HTTP 200，必须等流完整结束后再决定是否执行。

### 模型模板

| 家族 | 模型侧格式 |
| --- | --- |
| Qwen3 / Qwen2.5 | system 中 tools，assistant 中 `<tool_call>{"name":…, "arguments":{…}}</tool_call>`，连续工具结果合并为 user 中多个 tool_response |
| Qwen3.5 / MoE | 同样有 tools / tool_call / tool_response，但调用内部是 `<function=…>` 和 `<parameter=…>`，**不是 Qwen3 的 JSON 内文**；按 schema 区分字符串和其他 JSON 类型 |
| Qwen4 / qwen4exp | 专用编码器：首条 system 含 reasoning effort 和 tools，紧凑 `<think></think>`，XML function/parameter 调用无额外分隔；结果使用独立 **tool 角色**，不沿用 Qwen3.5 的 user/tool_response。正文按官方 Unicode 正则预分词后交给字节 rank BPE，控制词元与用户文本分开。引擎与真机验证状态见 phone.md |
| DeepSeek V4.1 | 原生 `｜DSML｜ calls/invoke/parameter`，string 属性区分文本与 JSON；结果为 tool_result，system 使用模型控制词元 |
| Llama 3 系列 | Meta JSON 模式 `{"name":…, "parameters":{…}}`，结果角色 ipython；不启用 Python 执行。不同尺寸/微调版能力不等 |
| 其他已支持文本架构 | 保留家族聊天模板，加入明确的通用文本工具协议；不声称有原生工具训练支持 |

参考：[Qwen3](https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/tokenizer_config.json)、[Qwen2.5](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/tokenizer_config.json)、[Qwen3.5](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/chat_template.jinja)、[Qwen4 编码器](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/encoding_qwen4.py)、[DeepSeek V4.1](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/main/chat_template.jinja)、[Meta Llama](https://www.llama.com/docs/model-cards-and-prompt-formats/llama3_1/) 官方格式。这是适配范围，不等于每个模型都已在手机验证，实测见 [phone.md](phone.md)。XML 模板不支持参数名含对应标签分隔符；MCP 命名空间可体现在 function.name 中，但服务不实现远程 MCP 协议。

复杂 Agent 兼容回归夹具位于 `app/src/androidTest/assets/agent-complex-request.json`：3 个工具、34 层 JSON，含组合 schema、引用、strict 和 cache_control 等扩展。这是代表性合成请求，不是某个用户的私有对话或客户端抓包。可用 `tools/lan_agent_probe.py --complex` 通过真实 OpenAI SDK 验证 JSON/SSE 两轮调用，方法与设备限制见 phone.md。

Qwen4 保留文本 `content[]` 各片段的官方分词边界，包含 system、assistant 和 tool 历史；其它模型维持既有的纯文本拼接行为。Qwen3.5 / Qwen4 的 XML 工具输出若在参数值内包含字面 `</tool_call>` 等结束标记，当前文本流接口无法无损区分它与结构边界，可能安全退回普通文本；required 请求此时会失败，而非执行不完整调用。不要将任意含保留分隔符的参数值视为已经验证兼容。

工具定义的 JSON 文本保留 MCP 函数名中的斜线，反斜线与控制字符仍按 JSON 规则转义；Qwen4 与官方编码器的完整提示词和分词黄金数据对齐。服务不会将拼错或转义错误的函数名偷偷映射到允许列表。

复杂 Agent 真机夹具验证的是深层多工具 **Schema 载荷**、扩展字段和两轮闭环；模型实际返回的是 `city` 字符串参数，并非对每一种嵌套参数值或外部 Agent 框架的完整测试。

### 最小 Python 闭环

安装 openai、httpx，准备本次手机导出的公有证书。工具只返回本机固定演示数据，不查询真实天气、不执行模型生成的代码。

```python
import getpass
import json
import ssl
import httpx
from openai import OpenAI

client = OpenAI(
    base_url=input("手机 HTTPS 地址（含 /v1）: ").strip(),
    api_key=getpass.getpass("本次服务密钥: "),
    http_client=httpx.Client(verify=ssl.create_default_context(cafile="StellaLink.pem"),
                            trust_env=False, timeout=600),
    max_retries=0,
)
model = client.models.list().data[0].id
tools = [{"type": "function", "function": {
    "name": "lookup_weather", "description": "Read the demo weather and observation code",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                   "required": ["city"]}
}}]
messages = [{"role": "user", "content":
             "Call lookup_weather for Paris, then report its temperature and observation code."}]
for _ in range(4):  # Bound the loop; only execute allowlisted functions.
    reply = client.chat.completions.create(model=model, messages=messages, tools=tools,
                                           tool_choice="auto", temperature=0, max_tokens=256)
    choice = reply.choices[0]
    message = choice.message
    if choice.finish_reason != "tool_calls":
        if choice.finish_reason == "length":
            raise RuntimeError("Truncated response; do not execute partial calls")
        print(message.content or "")
        break
    messages.append(message.model_dump(exclude_none=True))
    for call in message.tool_calls or []:
        args = json.loads(call.function.arguments)
        if (call.function.name != "lookup_weather" or not isinstance(args, dict)
                or set(args) != {"city"} or not isinstance(args["city"], str)):
            raise ValueError("Unexpected tool or invalid arguments")
        result = {"city": args["city"], "temperature_c": 29, "observation_code": "ZX-731"}
        messages.append({"role": "tool", "tool_call_id": call.id,
                         "content": json.dumps(result, ensure_ascii=False)})
else:
    raise RuntimeError("Agent exceeded its iteration limit")
client.close()
```

使用 stream=True 时，按 delta.tool_calls 的 index 拼接 id、function.name、function.arguments，保留 delta.content。收到 finish_reason == "tool_calls" 且流正常结束后再执行，不要边收参数边执行。可传 `stream_options={"include_usage": True}`。把完整 assistant 消息和对应工具结果追加到下一轮 messages。

## 控制和隐私

- 服务仅绑定当前选中的内网 IPv4，接受来源地址在该接口子网内的连接。地址失效、相应网络断开、切换或释放当前模型、应用任务结束都会停止服务。不会开机自启。前台服务负责在用户切去其他应用时继续推理。系统资源限制和厂商省电策略仍可能中断连接。
- 本机和局域网共用一个物理推理引擎，同时只执行一个请求。上一个 API 请求生成、取消或重置收尾时，后续请求进入 FIFO，最多 **4 个等待**，每个最多等待 **60 秒**。队列满或等待超时返回 `429 engine_busy`（`Retry-After: 2`）；本地加载、卸载或手动对话仍可直接返回 429，包括排队后遇到本地任务的情形。排队不执行模型，客户端主动断连立即移出；关闭服务时，等待连接返回 `503 unavailable`。HTTP 工作线程为 8 个，为模型列表等探测保留容量。认证、8 MiB 请求体、JSON 深度/节点/类型限制仍然有效，不无限排队。
- 只有原生推理和状态重置真正结束才移交下一请求，且在发送终结回复之前释放该请求的执行资格，避免 Agent 收到工具调用后立即回传结果时撞上旧请求的结束竞态。同一服务、同一来源 IP、同一密钥代次下的相邻请求可以自动复用 KV 前缀（`usage.prompt_tokens_details.cached_tokens` 返回实际复用的词元数，未命中为 0）。只有前次响应已经完整交付时才允许复用；若已排队后续请求抢在前次终结响应写完之前开始，会保守冷算。这是单会话前缀缓存，不是按客户端永久保存的提示数据库；同一 IP 上的不同应用不视为独立身份。Qwen4 / 混合递归模型仅在新输入严格完整延续已存词元时命中；修改前文、工具定义或 `tool_choice` 可能导致从头计算。普通注意力模型可复用公共前缀。切换本地生成、来源 IP、密钥代次及关闭服务均在单引擎工作线程清理旧状态，取消或生成/工具验证失败在移交前清理；若重置失败则释放模型。输出已完成后的网络写失败不会擦除后续有效会话。手机原有聊天记录、草稿和设置保持独立，API 不将远端消息写入会话历史。
- `StellaLinkLAN` 诊断日志仅记录进程内临时请求编号、排队/开始/取消/完成事件、时长和 token/前缀复用计数，不记录提示词、工具参数、密钥或客户端地址。真实长输入可能需要超过 60 秒处理，等待方仍按上限返回 429；客户端应减少并发并按提示重试，而不是无限堆积请求。
- 手机上的 **停止本次生成** 只取消当前请求。**关闭服务** 会终止连接并清除局域网上下文缓存（固定密钥保留，如需作废旧密钥请点 **重置**）。断开客户端时会请求取消生成，取消生效时间受正在执行的算子和存储读取影响。
- 用 Android 的连接设备前台服务保持用户开启的会话。应用按[前台服务类型说明](https://developer.android.com/develop/background-work/services/fgs/service-types#connected-device)声明相关权限，不切换网络或更改系统 Wi-Fi 设置。仅处理远端请求期间持有有超时保护的 CPU 唤醒锁。项目当前 target SDK 为 35，未来升级到 37 需按 [Android 局域网权限说明](https://developer.android.com/privacy-and-security/local-network-permission)接入新运行时权限。

## 常见故障

| 现象 | 检查方法 |
| --- | --- |
| 连接失败 | 重新查看地址、端口、服务状态与子网。关闭客户端针对该地址的代理，检查访客隔离或防火墙。 |
| 证书校验失败 | 重新导出本次服务证书，核对 IP、指纹及设备时间。不要关闭证书校验。 |
| 400 / 411 / 413 / 415 | 检查消息结构、剩余上下文、内容长度和类型。长输出建议流式读取。 |
| 401 / 403 | 检查 Bearer 密钥、直连地址及客户端是否发送浏览器来源或代理转发头。 |
| 404 / 405 | 确认客户端使用 Chat Completions，路径没有重复 `/v1`，模型 ID 与手机一致。 |
| 429 / 503 | 等待当前推理结束，检查温度、系统内存与模型状态。 |
