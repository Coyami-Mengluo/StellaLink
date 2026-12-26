# 在 Windows 上为 Agent 提供聊天 API

本机或同一私网的客户端可以调用电脑当前选定的文本模型。StellaLink 和 llama.cpp 引擎均可用。推理设置沿用主窗口当前选择。聊天及工具结果由客户端管理，不会加入桌面会话。

## 开启服务

1. 打开一个本地 GGUF，先在聊天窗口试一句话，确认模型和计算设备可用。进入 **API 服务**。
2. 同一电脑上的客户端选择 **仅本机**，默认端口 `8080`。其他设备需要选择 **局域网**、正确的有线或 Wi-Fi 私网 IPv4 地址，建议启用 **HTTPS 加密连接**。
3. 点击 **开启服务**。将 **服务地址**、**访问密钥**、**模型 ID** 填入客户端。选择 **OpenAI 兼容 / Chat Completions**，服务地址已经包含 `/v1`。使用原始 HTTP 客户端时发送 `Authorization: Bearer <访问密钥>`。
4. 使用 HTTPS 时通过可信方式把 **导出 PEM** 的证书交给客户端，核对 **复制指纹** 的值并只对该连接信任它。每次启动服务都会生成新证书。不要禁用证书验证。若客户端无法导入证书，可先在同一台电脑上用仅本机模式连接。
5. 服务运行时独占模型。需要更改模型、生成图片或重置密钥时先关闭服务。关闭应用也会停止监听。密钥由当前 Windows 账户加密保存在本机，重置会使旧密钥失效。

局域网只接受选定网卡同一子网的私网地址。请勿做公网端口映射。使用 HTTP 时密钥、对话和工具结果会明文传输。客户端无法连接时检查双方地址、端口、Wi-Fi 访客隔离和 Windows 专用网络的应用访问许可。服务不会主动更改防火墙。

## 最小连接示例

下面用 Python 标准库发起一次请求。粘贴界面显示的地址与密钥。HTTPS 连接还会提示输入导出的 PEM 文件路径。不会把密钥写入脚本或命令历史。

```python
import getpass
import json
import ssl
import urllib.request

base = input("Base URL: ").strip().rstrip("/")
key = getpass.getpass("API Key: ").strip()
handlers = [urllib.request.ProxyHandler({})]
if base.startswith("https://"):
    ctx = ssl.create_default_context(cafile=input("PEM: ").strip())
    handlers.append(urllib.request.HTTPSHandler(context=ctx))
client = urllib.request.build_opener(*handlers)

def call(path, body=None):
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(base + path, data=data)
    req.add_header("Content-Type", "application/json")
    req.add_unredirected_header("Authorization", "Bearer " + key)
    with client.open(req, timeout=600) as response:
        return json.load(response)

model = call("/models")["data"][0]["id"]
messages = [{"role": "user", "content": "用一句话介绍星云。"}]
reply = call("/chat/completions", {"model": model, "messages": messages, "max_tokens": 256})
print(reply["choices"][0]["message"]["content"])
```

## 工具调用

让客户端提供 `tools`，模型可以返回 `assistant.tool_calls`。客户端按函数白名单校验名称、参数与授权，再执行对应工具。每个结果都要带上匹配的 `tool_call_id`，与原始助手消息一起追加到历史。下一次请求携带完整历史。下面的示例接在上面的连接代码后，工具只读固定的演示数据。

```python
tools = [{"type": "function", "function": {
    "name": "lookup_weather", "description": "Read current weather and observation code for a city",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
}}]
history = [{"role": "user", "content":
            "Call lookup_weather for Paris with only the city argument. Then report its temperature and observation code. Do not guess."}]
first = call("/chat/completions", {
    "model": model, "messages": history, "tools": tools,
    "tool_choice": "required", "parallel_tool_calls": False, "temperature": 0, "max_tokens": 512
})["choices"][0]["message"]
history.append(first)
for item in first["tool_calls"]:
    fn = item["function"]
    if fn["name"] != "lookup_weather" or json.loads(fn["arguments"]) != {"city": "Paris"}:
        raise ValueError("Unexpected tool or arguments")
    history.append({"role": "tool", "tool_call_id": item["id"],
                    "content": json.dumps({"city": "Paris", "celsius": 23, "observation_code": "DEMO-42"})})
answer = call("/chat/completions", {
    "model": model, "messages": history, "tools": tools,
    "tool_choice": "none", "temperature": 0, "max_tokens": 512
})
print(answer["choices"][0]["message"]["content"])
```

- `tool_choice` 支持 `auto`、`none`、`required` 和指定函数的对象。支持 `parallel_tool_calls`，每轮的结果要完整、ID 不可重复。工具定义最多 128 个。`strict` 仅作为标注，客户端仍需校验参数。
- 工具能力取决于模型与聊天模板。指定必调时若没有产生有效调用，服务会报错。可换支持工具的指令模型，增加输出上限或简化工具描述。服务端不会运行模型生成的命令或主动访问工具。
- `stream: true` 返回 SSE。按索引拼接 `delta.tool_calls`，完整接收后再解析参数。可指定 `stream_options: {"include_usage": true}` 获取用量，流以 `[DONE]` 结束。

## 兼容范围

| 路由 | 能力 |
| --- | --- |
| `GET /v1/models` | 返回当前模型 ID，切换文件后请重新获取 |
| `POST /v1/chat/completions` | 文本聊天，JSON、SSE、函数调用，支持 `temperature`、`top_p`、`seed`、`stop`、`max_tokens` 或 `max_completion_tokens` |

一次生成一个回答。两种输出上限只填一个，受模型上下文和应用配置共同约束。单请求体最多 8 MiB，同时执行一个请求，最多四个排队。`401` 请检查密钥，`403` 检查来源与网络，`404` 检查接口和模型 ID，`429` 等待后重试。服务不开放浏览器跨域访问、远程文件管理、Responses API、图像生成 API 或后台工具执行。

已使用本机客户端验证两种推理引擎的工具调用和流式输出，并用 Android 客户端通过局域网 HTTPS 验证了鉴权、获取模型、工具结果回传与流式回答。
