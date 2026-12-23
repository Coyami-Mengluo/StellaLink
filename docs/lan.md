# 用局域网设备调用手机上的模型

StellaLink 0.4.0 提供 [Chat Completions](https://platform.openai.com/docs/api-reference/chat/create) 和[模型列表](https://platform.openai.com/docs/api-reference/models/list)的文本子集。客户端连接手机，推理和模型文件留在手机。使用手机生成的密钥即可，无需向外部推理平台申请密钥。

## 连接步骤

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

每次启动都会重新生成 256 位随机密钥，HTTPS 同时重新生成证书。停止后旧密钥失效。重新连接时请更新客户端设置。设置页支持按需查看或复制密钥。只向可信设备提供密钥。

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
| `messages` | 必填，1 至 4096 条。开头可有 `system`、`developer`，后接 `user` 和 `assistant`，最后一条为 `user`。内容支持字符串及 `type=text` 的纯文本数组 |
| `max_tokens` 或 `max_completion_tokens` | 可选，正整数。两者选其一，还受手机输出上限和模型剩余上下文限制 |
| `temperature` | 0 至 2，省略时沿用手机设置。0 使用贪心解码 |
| `top_p`、`seed` | 前者为 0 至 1，默认 0.9，在最多 40 个候选中采样。后者为可选 32 位有符号整数 |
| `stop` | 字符串或最多 4 个字符串组成的数组，单个长度为 1 至 256 个 UTF-16 代码单元。跨输出片段生效，停止词从正文中移除 |
| `stream`、`stream_options.include_usage` | 流式开关默认关闭。打开后可额外请求结束前的用量事件 |

每次调用都由客户端发送本轮需要的完整历史。请求使用当前模型实际加载的计算路径和上下文。远端无法切换手机模型、驱动或持久化偏好。支持思考开关的模板使用直接回答模式。模型自行生成的开头 `<think>…</think>` 会在发送 JSON 或 SSE 前过滤，词元仍计入生成额度。若额度在思考结束前用完，正文可能为空。每次只生成一条回答。当前不支持图像、工具调用、结构化输出、Responses API 或嵌入向量接口。未列出的参数没有兼容性保证。

流式回复先给角色，再给 `delta.content`。结束原因可能为 `stop` 或 `length`。请求了用量统计时，结束原因之后追加一条 `choices` 为空的统计事件，最后是 `data: [DONE]`。没有新内容时每约 8 秒发送 SSE 注释作为保活。流开始后如收到 `error` 对象，应将本次结果视为未完成。用量按引擎实际编码和生成的词元统计，可能包含被移除的停止词。

## 控制和隐私

- 服务仅绑定当前选中的内网 IPv4，接受来源地址在该接口子网内的连接。地址失效、相应网络断开、切换或释放当前模型、应用任务结束都会停止服务。不会开机自启。前台服务负责在用户切去其他应用时继续推理。系统资源限制和厂商省电策略仍可能中断连接。
- 本机和局域网共用同一个模型和生成队列。有任务时新请求会收到 HTTP 429。请求开始和结束时重置引擎对话状态，保留同模型的只读专家缓存。手机原有聊天记录、草稿和设置保持独立。API 不把远端消息写入会话历史。
- 手机上的 **停止本次生成** 只取消当前请求。**关闭服务** 会终止连接并使密钥失效。断开客户端时会请求取消生成，取消生效时间受正在执行的算子和存储读取影响。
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
