# 真机验证

以下记录来自 USB 连接的小米 18 Fold，玄戒 O3、标称 16 GB 内存、1 TB 存储。系统为 Android 17。模型推理、网络检索、文件校验和注意力对照均在手机执行。电脑负责 Android 构建、ADB 控制、记录日志和早先整模的 HTTPS 到 USB 流转。局域网验证时，电脑也充当一次请求的客户端。不同固件、温度、后台负载和闪存缓存状态会影响结果。

## 复测

### 0.7.1 混合存储、FIFO 与实时思考最终验收（2026-12-24）

在同一手机的隔离包执行，使用已有模型，不复制 GGUF，不改正式会话：

- 基础 **56/56 通过**：40项协议/队列/预算/更新，3项真实Qwen4 JNI存储，13项真实LAN与旧模型回归。涵盖单引擎串行、4个等待槽、断连立即释放、失败/取消收尾、关闭/卸载503、GET models可用、鉴权/8MiB限制、Qwen3与Qwen3.5 JSON/SSE工具闭环。
- 真实 Qwen4 / 自研 CPU / STORAGE，经 OpenAI Python SDK 3.76.1、不同 LAN IP、验证过的 TLS，3工具/34层复杂Schema完成 JSON 与 SSE 各两轮：required → 标准tool_calls/合法arguments → 对应tool_call_id回传 → 自然语言stop。手机确认4请求并关闭监听，无ADB转发。测试参数为4096上下文、4线程、256MiB缓存、非思考；不是所有Agent版本/复杂嵌套参数取值均经过验证。
- 追加 **18/18 通过**（包含重复回归，不与56简单相加为独立测试数）：真实TLS等待`stream:true`在关服时首行直接503，**没有先发送HTTP200或SSE头**；满队列及注入500ms期限均返回原始429/engine_busy，无SDK重试。生产期限仍为60秒；客户端自身更短超时/主动取消可能先断连。真实Qwen4卸载模型时，4个等待SSE连接也收到503。
- 实时思考修复同时覆盖原生与UI：Qwen4 forward末尾此前残留layer=39，文本回调被Studio误当纯进度，直到final才显示。现在完成forward清零，Studio对非空chunk不再因层进度跳过；思考中默认展开、实时字符计数，手动折叠不被新token强行重开，完成/历史默认收起。LAN仍默认直接回答，不新增reasoning_content协议。
- 真模型合成算术提示、思考开、STORAGE：生成128token期间，首个思考片段在4347ms到达（3字符），随后持续增长，50861ms为206字符；所有非空文本回调layer=0，且在Native.generate返回前已交付。实际KV分配3,567,616字节。这是有上限的分片功能测试，不是完整答案或稳定性能基准。
- 原生RAM/磁盘2053token数值对照、实际I/O和131072配置短输入烟测见[qwen4-native.md](qwen4-native.md)。不宣称131K完整输入已测，也不宣称短上下文磁盘模式明显省RSS/更快。

正式签名候选于01:53:41覆盖安装，安装文件SHA-256为`16308cbf01fffa9cef2851712337ffea8651309a0253173c200c87869a47752d`，原证书SHA-256仍为`cdb6f311d38fb0140095f834b5d675cd778111affa2252d1ff02253d7d19466c`。UID/初次安装时间不变，22,346,076,256字节原模型的大小/mtime不变，无卸载正式包或清数据。经用户许可只将该Qwen4的KV模式改为“内存+存储”，保留用户131072上下文、8线程、思考开和其余配置；其他模型/全局设置未改。

正式界面实测：01:55:01思考区默认可见63字符；手动折叠后01:55:54仍折叠但计数增长到505；01:55:56重新展开时已557字符、181token，均在生成中而非结束回填。另一次合成`1＋1`请求完成思考与正文、返回`1 + 1 = 2`（64token，一次首字2.90秒），不是持续速度基准。未改输入法设置；首个含英文的ADB输入被现有输入法转换，故该轮只验证显示/折叠/取消，不作为算术正确率。隔离测试包及测试服务已清理；用户恢复聊天后不再干预其生成。

最终离线clean release和lint通过（0错误、2条既有提示）；重做22个原生对象及静态链接成员审计，仅本仓自研推理和NDK运行库，未带外部推理运行时/submodule。正式APK使用原证书，versionName 0.7.1 / versionCode 8。原公开v0.7.0和本地归档均保留，不重写旧发行。

### 0.7.1 Agent 兼容性修订（2026-12-23）

在独立 `io.stellalink.app.tooltest` 包中验证，未覆盖正式应用或改动已有 GGUF：

- JSON/工具协议及 Qwen3 0.6B、Qwen3.5 0.8B 的 Agent 闭环首轮 **18/18 通过**。新增代表性复杂请求含 3 个工具、34 层 JSON、anyOf/oneOf/$defs、additionalProperties、strict:true、cache_control 和命名空间函数名；JSON 与 SSE 均完成工具调用、回传结果、自然语言回答。
- 真实 OpenAI Python SDK（3.76.1）经不同局域网 IP、TLS 证书校验运行复杂请求，JSON/SSE 两轮各通过；手机确认共 4 个请求并在测试后关闭监听。没有使用 ADB 转发或关闭证书验证。合成夹具不代表 OpenCode/LangChain 所有版本的完整兼容测试。
- 官方 Qwen4 `encoding_qwen4.py` 生成黄金夹具，核对独立 tool 角色、调用排序、紧凑 think 块、多调用无分隔、用户字面控制标记隔离；加既有工具和 0.7.0 → 0.7.1 更新检测，共 **14/14 通过**。黄金夹具记录官方编码器 SHA-256，生产格式化不依赖在线下载。
- 本记录只证明 Qwen4 **模板与解析**，不是 qwen4exp 引擎/大模型端到端验证。后端整合与 Qwen4 真模型 OpenAI 闭环须另行记录；不能把生成 XML 或通过索引检查算作完成工具调用。

### 0.7.1 自研 Qwen4 RAM 中间候选（2026-12-24）

上述首轮模板阶段之后，自研后端的 RAM 候选通过下列验收；没有将参考推理运行时带入构建。本节哈希、33项回归和链接审计是此前 RAM 中间候选的记录，不代替后续混合存储与 FIFO 的最终验收：

- 原有协议、更新校验及 Qwen3/Qwen3.5 回归，加 Qwen4 断开取消后新请求、密钥轮换、停止服务取消，共 **33/33 通过（71.892 秒）**。测试包的本机草稿/会话/历史在 LAN 请求前后不变；未把跳过模型计为通过。
- 手机实际 `Qwen4-35B-A3B-UD-IQ1_M.gguf`（22,346,076,256 字节），CPU 4 线程、4096 上下文、256 MiB 专家缓存，非思考、温度 0。真实 OpenAI SDK 经不同局域网 IP 和验证后的 HTTPS，使用同一 **3工具、34层复杂 Schema**，JSON 与 SSE 均完成 required → 标准 tool_calls / 唯一 ID / 合法 city 参数 → 对应 role:tool → 含 `29`、`ZX-731` 的自然语言 stop。手机确认四个请求并关闭监听，没有 ADB 端口转发。
- 复杂 MCP 名称最初暴露 Android JSON 把 `/` 转为 `\/` 的提示词差异，模型把反斜线照抄到 XML 函数名，触发 required 后置校验。修复引用序列化以匹配官方格式后，原请求原样通过；**未放宽函数名白名单、未补造调用**。完整模板 4 例的 UTF-8/边界及自研 C++ 的 **1038 个 token ID** 全部匹配官方编码器；覆盖斜线/真实反斜线/URL/控制字符和多段 content。
- 自研 C++ → JNI → Studio 实际执行标记为 `Stella Qwen4 CPU / CPU · DotProd / native HC+QSA+PLE (no MTP)`，不是只根据通用 CPU 标签推断。正式界面的实际生成也显示 DotProd/I8MM 自研路径。
- 测试使用独立包并保持前台；一次早期配对测试受厂商后台/Activity 启动等待影响，诊断记录保留，不计为模型性能。整批功能测试时间也不是吞吐基准。DeepSeek 先前工具首请求超时仍单独保留为未通过，不外推成功。
- 删除参考运行时工作目录后离线 clean release + lint 通过（0错误、2条目标API/ChromeOS ABI提示）。检查全部22个本仓原生对象及 LLD trace/map/静态库成员，审计重链接与正式引擎字节一致，仅链接 NDK 标准运行库，没有外部推理库或 gitlink。详细边界见 [qwen4-native.md](qwen4-native.md)。

RAM 中间候选以正式签名 0.7.1/code8 于同日覆盖升级，无卸载/清数据，但未向 GitHub 发布。安装前后应用 UID、初次安装时间及原 Qwen4 文件大小/mtime 不变。系统文件选择器直接授权已有下载，正式模型列表识别并成功加载该文件。仅为新 Qwen4 保存 4096 上下文/4线程/256MiB/非思考的独立设置，未改全局或其他模型配置；模型声明的 1M 上下文不代表此手机可用，该中间版本的 RAM 模式选“模型上限”会超过内存预算。

正式 UI 的最小新对话回答 `OK`，显示 1 token、首字 3.25秒。这是一次27输入token的短功能检查，不足以推断持续解码速度。正式 APK 的安装文件与候选 SHA-256 一致：`0730b0a860f25afaeeba3ce791819a259b781354db6e0d0b2fbe3d5ff96ca593`。复杂工具实际只调用标量 city，并非所有嵌套参数/框架或完整上下文长度都通过。

v0.7.0 的原 APK、更新清单、摘要、源码 ZIP、tag bundle 和公开发行说明已在本地 `dist/archive-v0.7.0-code7/` 留档；公开 v0.7.0 不修改。0.7.1 使用 versionCode 8；本段为中间候选的历史记录，最终验证见上方混合存储与实时思考小节。

以下命令用于独立的调试测试设备。已经安装正式签名包的手机不能直接覆盖安装其他密钥的调试包。请保留原应用，并使用签名匹配的测试构建或另一台测试设备。

```powershell
.\gradlew.bat :app:assembleDebug :app:assembleDebugAndroidTest
adb -d install -r app/build/outputs/apk/debug/app-debug.apk
adb -d install -r app/build/outputs/apk/androidTest/debug/app-debug-androidTest.apk
adb -d shell am instrument -w -r -e class io.stellalink.app.PhoneTest,io.stellalink.app.StoreTest,io.stellalink.app.MergeLayoutPhoneTest io.stellalink.app.test/androidx.test.runner.AndroidJUnitRunner
```

仅在测试机上操作，保留现有签名和用户数据。使用 `-e class` 点名测试，避免无意启动大流量或长时间任务。导入实际 GGUF 后再运行对应测试。没有导入测试所需模型时，部分测试会跳过，请核对 instrumentation 的单项状态。

| 测试类或方法 | 验证内容 |
| --- | --- |
| PhoneTest | 权限、模板、GGUF 检查、模型加载、停止与复用、内存预算 |
| LanPhoneTest | 真实局域网地址的 HTTPS 证书验证、鉴权、SSE、停止词、并发、断开、界面重建和各模型。跨设备方法需要明确启动 |
| LanToolsTest | 工具参数校验、历史调用关联、家族模板、多调用、JSON/UTF-8 任意分块边界、错误文本回退及 OpenAI 响应结构 |
| DensePhoneTest | 两个稠密模型的端到端 Vulkan、逐词元提交次数、思考流、前缀复用、中断、KV 扩容和迁移、CPU 选择器 |
| StoreTest | 仓库链接、分片分组、序列化与路径检查 |
| MergeLayoutPhoneTest | 仅含元数据的第一片、跨越 64 KiB 的索引、权重偏移、对齐填充、逐片摘要和异常输入 |
| StoreNetworkTest#publicSearchAndRange | 魔搭动态检索、排序翻页、仓库目录、读文件头 |
| StoreNetworkTest#deepSeekLiveIndex | 从五个远端分片读取索引，核对合并文件的头部摘要和总长度 |
| StoreNetworkTest#huggingFaceReachability | 单独验证当前网络能否到达 Hugging Face 官方接口 |
| DownloadPhoneTest | 在非计费 Wi-Fi 上下载一份约 639 MB 的临时 GGUF，检验中断、并发、恢复、校验和引擎读取 |
| SearchFlowPhoneTest | 任意关键词检索、仓库选择、文件筛选、前台服务恢复、自动入库与移除。需要先导入官方 0.6B Q8_0，且没有待完成的任务 |
| LongPhoneTest | 各模型的实际上下文、输出、临时 KV 文件及长输入测试。建议逐项执行 |
| DeepPhoneTest | 单文件 DeepSeek 的真实读取、取消与中文问答 |
| FoldTest | 在已解锁的手机上重建 Activity，核对单独配置、路径切换、加载状态、草稿和会话标识 |
| CompatibilityPhoneTest | 旧模型目录迁移、模板、驱动可选项、通用工作组、完整 1214 的两个输出层 |
| UpdatePhoneTest | 发布信息、版本、摘要、签名、重定向和安装授权范围 |
| UpgradePhoneTest / UpdateIntegrationTest | 显式启用的覆盖安装、脱机候选包检查与正式发行附件验证 |
| CorpusPhoneTest | 用明确指定的临时样本检查真实文件、分词、重置、混合注意力状态和多条计算路径 |

网络测试仅使用公开检索词及临时文件。运行前请确认网络、温度和可用空间。完整 DeepSeek 长输入可能持续很久。所有速度数字只对应记录的配置，不代表最大可达速度。

## 0.7.0 Tool Calling 验证（2026-12-23）

使用同一台 Android 17 / arm64 手机，在独立的 `io.stellalink.app.tooltest` 调试包中验证。原 `io.stellalink.app` 0.6.0 正式签名应用、其模型目录、会话和授权均未覆盖或清除。隔离测试通过显式 `tool_fixture=yes` 只读打开已有 GGUF；这不是正式应用申请所有文件访问权限。

| 范围 | 实际结果 |
| --- | --- |
| Qwen3 0.6B Q8_0 | 非流式 auto 与流式指定函数均完成多轮闭环；回传 `29°C` / `ZX-731` 后正确自然语言回答，最终 stop，无工具标签泄漏 |
| Qwen3.5 0.8B BF16 | 非流式与 SSE 的 required 闭环均通过；模型实际生成官方 XML 参数格式，服务端转换为 OpenAI JSON arguments |
| 官方 OpenAI Python SDK | Windows 电脑通过手机局域网 HTTPS、不同源 IP 完成非流式和 SSE 两轮闭环，共 4 次聊天请求；`openai 3.76.1`、`httpx 0.29.0`，证书、IP 主机名及指纹验证开启，无 ADB 端口转发 |
| 协议与回归 | LanToolsTest 9 项覆盖选择模式、非法输入、深度/大小/重复键、整数精度、历史关联、并行多调用、任意分块、异常回退及各家族模板；原有 HTTPS/HTTP、鉴权、SSE、停止/取消、界面重建、模型释放测试继续通过 |
| DeepSeek V4.1 Flash 1214 UD-IQ1_S | DSML 模板及分块解析测试通过；232,979,609,344 字节完整模型可读取、加载和启动服务，但非流式闭环在首轮请求的 120 秒客户端等待上限超时，未取得完整调用。**不计为端到端通过**；本轮没有取得 DeepSeek SSE 闭环结果 |
| Qwen2.5 / Llama 3 / 其他架构 | 模板和输出解析夹具覆盖；没有实际模型端到端结果，不代表所有微调版能可靠调用工具 |

上述 Qwen 测试使用 CPU 4 线程、上下文 4096、温度 0。工具由客户端返回固定演示数据，没有执行模型生成的程序或请求真实天气。每轮核对请求前后的本机草稿、会话和历史不变，关闭服务后监听、密钥和证书均失效。DeepSeek 超时仅说明该配置下未完成本次验证，不能据此判定模板错误或保证更长等待会成功。

最终合并验收为 17/17 通过（43.143 秒），另有官方 SDK 两轮跨设备闭环通过。可选 DeepSeek 1 项超时单独记录，不计入这 17 项成功数。arm64 release 构建及 lint 成功，lint 为 0 错误、8 项已有依赖版本 / target API / ChromeOS ABI 提示。

在单独测试设备导入对应模型后，可点名运行：

```powershell
adb -d shell am instrument -w -r -e class 'io.stellalink.app.LanToolsTest,io.stellalink.app.LanPhoneTest#qwenAgentNonStreaming,io.stellalink.app.LanPhoneTest#qwenAgentStreaming,io.stellalink.app.LanPhoneTest#qwen35AgentNonStreaming,io.stellalink.app.LanPhoneTest#qwen35AgentStreaming' io.stellalink.app.test/androidx.test.runner.AndroidJUnitRunner
python -m pip install openai httpx
python tools/lan_agent_probe.py --adb adb
```

`lan_agent_probe.py` 启动显式配对测试，在内存中读取本次临时证书和密钥，验证两轮调用及不同客户端 IP 后自动关闭服务，不打印配对材料。它要求电脑和手机位于同一可互访局域网；不能把仅编译成功或跳过模型的测试当作真实模型通过。`--isolated` 仅用于自行构建的 `.tooltest` 独立包，源码默认构建仍使用正式包名，不要将不同签名的包覆盖安装到主力应用上。

0.7.0 版本号为 7。本轮构建与验证不包含正式密钥签名、发布到 GitHub 或对用户正式应用的升级。

## 0.6.0 正式签名和应用更新

标准 arm64-v8a 发布包的 Android 版本代码为 6，大小为 23,268,956 字节。手机上已安装的 APK 和发布附件 SHA-256 均为 `8478c44b6053e69253429d1aeaa3f98c86ef2dd79440af9ebac39b915abb7bd6`。通过 APK v3 签名和 16 KiB 对齐校验。Android lint 报告 0 个错误、8 条关于目标 SDK、库版本和 ChromeOS ABI 的警告。此版的 `libstellalink.so` 与下方 0.5.0 记录对应的文件哈希相同。

- 先在安装了旧签名版本的手机内检查候选包。正式签名和轮换历史通过，改写缓存副本后校验失败。另一份摘要正确但使用无关密钥的测试包也被拒绝。
- 从 0.5.0 使用 ADB 覆盖安装 0.6.0。Android 记录了前后两张证书，当前证书已切换。对比应用 UID、推理设置、模型目录和会话文件摘要均一致。4 个模型的持久授权可以继续打开原文件，文件描述符报告的长度一致。未重新复制或计算全部模型权重的摘要。
- 升级检查和 6 项更新器用例共 **7/7** 通过。覆盖版本比较、草稿和预发布过滤、请求重定向、清单回退、签名历史、取消和损坏数据、安装文件的只读授权。安装动作仍需使用者在 Android 确认。
- 标准应用的基础、兼容性、GPU 上限与新会话测试 **20/20** 通过。Qwen3 在通用工作组回答“北京”，完整 DeepSeek 1214 在 Vulkan 和 ARM 计算图两种输出层下都答出 `1+1=2`。其中一次长时间停在后台，移回前台后继续完成。此轮只比较功能，不据此推算速度。
- 使用下文同一组 11 份 GGUF，在 CPU、Vulkan 自动选择、通用工作组和输出层分别复测，**44/44** 组通过。Qwen3.5 混合注意力另测了对话复用与超过 GPU 缓存后的转移，追问答出“巴黎”，353 个输入词元的用例转至 CPU 后答出“北京”。通用工作组是在上述小米手机上指定的，尚未使用 Adreno 830 实机验证。

维护者可以分别用 `UpgradePhoneTest#beforeUpgrade` 加 `-e upgrade record` 和 `UpgradePhoneTest#afterUpgrade` 加 `-e upgrade verify` 在已安装匹配签名测试包的手机上对比升级前后状态。轮换时可另加 `-e rotate yes`。请先在旧版本记录状态，再覆盖安装新版和签名匹配的测试包，最后核验。仅需要测试 APK、应用和已导入模型，摘要比较在手机上完成。

公开发布后，`UpdateIntegrationTest#publicRelease` 加 `-e upgrade public` 可以核对最新正式版和安装包。如果远端较新，会下载并验证后删除测试副本。另用 `UpdateIntegrationTest#publicAssets` 加 `-e upgrade assets` 可强制走备用清单，完整读取发行附件并核对 SHA-256。两项均需加 `-e version 0.6.0 -e sha256 <该版APK的SHA-256>`，按目标版本替换。两项都不会授权安装或更改系统设置。

## 0.5.0 模型和硬件兼容性复测

版本号 5，arm64-v8a，标准 release 构建，使用与这台测试机上一版相同的本机调试密钥签名。文件 SHA-256 为 `f0174e66fc6e2c264279ed63353abf44154ffcd1d8afed627dc0cfb281f7e90c`。ADB 读取的已安装包摘要与分发 APK 一致，签名与 16 KiB 对齐通过检查，libstellalink.so 的三个 LOAD 段均为 16 KiB 对齐。Android lint 报告 0 个错误、8 条警告，涉及目标 SDK、依赖更新和 ChromeOS ABI。源码不包含签名密钥，独立编译时需要自己的签名。

| 标准应用真机复测 | 通过 / 运行 | 内容 |
| --- | ---: | --- |
| 基础、合并和在线目录 | 18 / 18 | 导入、模型预算、模板、索引、分片、公开搜索和损坏词表拦截 |
| 推理和缓存 | 13 / 13 | 两个稠密模型全层计算、思考流、长输入、迁移、30B 与完整 DeepSeek |
| 局域网 API | 7 / 7 | 四个本地模型、HTTP、HTTPS、SSE、中止与释放 |
| 模型和设备兼容 | 6 / 6 | 新旧设置、不可用原因、手动通用工作组和 DeepSeek 的两个输出层 |
| 用户上下文选择 | 3 / 3 | 纯内存和存储辅助对照、输出上限、30B |
| 界面与生命周期 | 3 / 3 | 单模型配置与默认值隔离、路径切换、会话保留、后台服务 |
| 搜索和恢复下载 | 1 / 1 | 搜索真实仓库、临时文件续传、校验、自动入库和移除 |
| 合计 | 51 / 51 | 按不同测试方法计数，没有跳过项 |

额外的 7 份远端索引包含 Qwen3.5 35B A3B 和采用 Qwen2 MoE 布局的 Qwen1.5 MoE。均已通过兼容性预览。测试另行核对了文件名含源精度 F16 时能正确选出末尾的 Q3_K_M 等目标量化版本。

完整样本清单和实际计算路径见[模型与硬件兼容性](compatibility.md)。以下均为手机实测。通用工作组在当前手机强制选择，不能代表另一台手机的驱动或速度。

| 额外验证 | 结果 |
| --- | --- |
| 11 个样本，每个用 CPU、全层自动、全层通用、仅 Vulkan 输出层各运行两次 | 44 / 44 个模型和路径组合通过，重置后输出一致 |
| Qwen3.5 的混合注意力 | 3 种预算均通过追问、取消、重置和 353 词元输入。GPU 上限 272 时成功移交 CPU |
| 37 种张量解码 | 逐个比较固定输入的 FP32 结果摘要。参考值使用独立解码或数值转换在 Android 生成 |
| 23 种量化矩阵 | DotProd 路径 253 次、I8MM 路径 161 次，合计 414 次对照，无错误，最大相对 L2 误差 1.74 × 10⁻⁷ 以内 |
| 全层 Vulkan 着色器 | 对照 16 路子组、通用 INT8 点积、通用基础整数 3 种变体。每种完成 23 种格式和 162 次嵌入及投影检查，最大相对 L2 误差 2.57 × 10⁻⁷ 以内 |

最后一行的着色器对照采用特定激活值，减少激活量化舍入的影响。完整模型载入时会单独核对实际词表得分，不能混用这两类误差。原生验证程序额外把单缓冲区测试上限收紧至 128 MiB，在 Qwen3 0.6B 上用三种变体分别生成包含北京的答案。其中 INT8 通用模式设置总上下文 40,960、GPU 容量 8,192，实际输入 817 个词元。基础整数模式 GPU 容量 272，实际输入 365 个词元，超过预算后成功迁入内存。

应用内使用 Qwen3 0.6B Q8_0 处理 8,397 个输入词元，Vulkan 全层常驻，GPU 共提交 532 次。实际 KV 容量从初始值扩至 9,216，上限 12,288。首个词元等待 72.96 秒，后续平均 19.28 词元/秒，回答中含北京。另一项测试设置总上下文 40,960、GPU KV 上限 272、内存加存储模式，输入 457 个词元，实际先用 GPU 提交 17 次，再由 CPU 使用存储中的 KV 继续回答。两项测试均未把显示的上下文上限当成实际输入长度。

Qwen3 30B 和完整 1214 新建对话后均未复用历史词元。相同首轮请求的第二次调用中，30B 命中 528 次专家缓存，1214 命中 194 次。完整 1214 在第 4 层取消后重新推理，完成 40 层并正确回答北京。本次 CPU 对照禁用专家缓存，9 个输入、5 个输出，首词元等待约 12.69 秒，后续约 0.20 词元/秒。

内存与存储辅助各处理同一段 1,517 词元输入，两次生成的 7 个词元一致。存储辅助实际分配 175,185,920 字节。Qwen3 30B 设置总上下文 40,960、专家缓存 4,096 MiB，实际输入 17 个词元，输出 12 个。另有一次 9,212 词元输入只验证接受输入和主动取消，没有完成预填充。

完整 1214 还在用户可选择的两个输出层路径上分别执行了短算术题，均答对并记录到实际的加速器提交。对应输出仅一个词元，不能据此推断吞吐量或声称独立 NPU 加速。ARM 计算图缺失时会在设置里显示原因。

局域网测试由手机连接本机局域网地址，服务和推理也在手机上。四个既有模型均收到完整 SSE 响应。测试检查了令牌、证书、HTTP 和 HTTPS、停止词、达到输出上限、取消、连接关闭、端口停止监听，以及本地对话和草稿不变。本版未在第二台设备上重新测试。此前一次电脑作为客户端的记录在下方 0.4.0 章节。

### 重做兼容性检查

下列命令仅适用于已安装同签名 app 和 androidTest 包的授权测试机。目录检查仅读取索引。`fetch` 会在手机非计费 Wi-Fi 下读取指定文件并比对发布者摘要，示例只下载一个模型。在手机私有测试目录按完整 SHA-256 命名，每个文件上限 3 GiB。清理只作用于该测试目录。完整模型需要单独遵守发布者的许可。

```powershell
$testApp = 'io.stellalink.app.test/androidx.test.runner.AndroidJUnitRunner'
$repo = 'unsloth/Qwen3.5-0.8B-GGUF:Q4_K_M'
adb -d shell am instrument -w -r -e class io.stellalink.app.CorpusPhoneTest#remoteIndex -e source MS -e corpus $repo $testApp
adb -d shell am instrument -w -r -e class io.stellalink.app.CorpusPhoneTest#fetch -e source MS -e corpus $repo $testApp
foreach ($mode in 'generate','automatic','portable','outputLayer') {
    adb -d shell am instrument -w -r -e class "io.stellalink.app.CorpusPhoneTest#$mode" -e corpus all $testApp
}
adb -d shell am instrument -w -r -e class io.stellalink.app.CorpusPhoneTest#hybridState -e corpus bd258782 $testApp
adb -d shell am instrument -w -r -e class io.stellalink.app.CorpusPhoneTest#cleanup -e corpus clear-test-cache $testApp
```

如源站更新文件，先核对新摘要再指定 `hybridState` 的前缀。下载和索引检查的 `corpus` 参数接受逗号分隔的仓库与量化名。生成检查的参数是 `all` 或样本的 SHA-256 前缀。

本次从魔搭公开目录检索的样本如下。可按 `仓库名:量化` 单独复测所需文件，避免一次下载全部模型。测试目录独立于用户的模型库。

| 仓库名 | 量化参数 | 摘要前缀 |
| --- | --- | --- |
| unsloth/Qwen3-0.6B-GGUF | IQ3_XXS | `0ed6dab0` |
| bartowski/Qwen2.5-0.5B-Instruct-GGUF | IQ3_M | `0b2e1747` |
| bartowski/SmolLM2-135M-Instruct-GGUF | Q4_K_M | `2e8040ce` |
| unsloth/gemma-3-270m-it-GGUF | Q4_K_M | `b1baabd6` |
| TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF | Q3_K_M | `ec461c4d` |
| bartowski/Llama-3.2-1B-Instruct-GGUF | IQ4_XS | `69e85c87` |
| unsloth/Qwen3.5-0.8B-GGUF | Q4_K_M | `bd258782` |
| bartowski/Phi-3.1-mini-4k-instruct-GGUF | IQ3_M | `37d43807` |
| bartowski/gemma-2-2b-it-GGUF | IQ3_M | `0cf261fa` |
| bartowski/gemma-1.1-2b-it-GGUF | IQ3_S | `8d3de552` |
| unsloth/DeepSeek-R1-Distill-Qwen-1.5B-GGUF | Q4_K_M | `f3bdf9cf` |

## 0.4.0 标准版复测

安装包为 arm64，版本号 4，使用本机调试密钥签署 release 构建，签名与已装版本一致。手机端包文件和本地分发 APK 的 SHA-256 一致。签名、16 KiB 对齐和原生库检查通过。构建使用 SDK 35，Android lint 为 0 个错误、8 条警告，涉及目标 SDK、依赖更新和 ChromeOS x86_64 支持。当前发行包仅含 arm64-v8a。

| 最终版测试组 | 通过 / 执行 | 主要检查 |
| --- | ---: | --- |
| 局域网服务 | 7 / 7 | 四个实际模型、HTTPS 与 HTTP、鉴权、断开和结束条件 |
| 界面与后台 | 2 / 2 | 重建、草稿、后台接收流式回答 |
| 冷启动续传 | 1 / 1 | 实时搜索、四路续传、回读摘要、入库和移除临时项 |
| 基础功能、合并和在线目录 | 17 / 17 | 本地读权限、消息、预算、魔搭目录、合并头和偏移 |
| 计算与缓存 | 12 / 12 | 两个全层 GPU 模型、思考显示、8,397 个输入词元、KV 迁移、专家缓存和 DeepSeek |
| 上下文设置与内存 | 3 / 3 | RAM 和存储对照、输出限制、30B 使用模型上下文上限 |
| 合计 | 42 / 42 | 无跳过项 |

表中为按组最终复测的结果。独立的跨设备请求、原生算子对照及下方历史基准另计。开发中修正了证书生效时间，并将 4B 已达到生成上限的检查与命中停止词的检查分开。冷启动下载测试需要独立进程，测试模拟写入断点之前先打开主界面会导致超时。最终单独运行此组用时 3.99 秒。

本版再次以 0.6B 在全层 GPU 上处理 8,397 个输入词元，回答包含北京，首词元等待 71.99 秒，连续生成 18.87 词元/秒。CPU 的另一组 1,517 词元输入在内存和存储两种模式下都输出相同的 7 个词元。含打开模型的用时分别为 21.00 秒和 32.09 秒，存储模式实际分配 175,185,920 字节。30B 在容量 40,960、专家缓存上限 4,096 MiB 的设置下输入 17 个词元、输出 12 个，实际 KV 文件为 3,145,728 字节。配置容量仅是可用上限。

## 0.4.0 局域网验证

通过手机的真实内网地址使用临时 HTTPS 服务。客户端校验证书和 IP，检查身份验证、模型列表、JSON 对话、流式输出、结束原因、用量与错误码。跨片段 UTF-8、停止词以及开头思考块另有独立测试。服务关闭后检查旧地址、密钥及重新生成的证书。测试前后核对本地会话、草稿和历史记录。

跨设备测试使用已配对的 USB 调试通道把一次性的公开证书与测试密钥交给客户端，聊天数据通过局域网直连。第一次握手发现手机时钟快约 0.78 秒，证书尚未生效。修正证书起始时间后，TLS 1.3、主机 IP 和指纹验证通过。一条请求得到 HTTP 200，7 个含选项的 SSE 事件、1 个用量事件及 `[DONE]`。输入 17 个词元，输出 5 个词元，0.6B 返回“中国的首都是北京。”。手机另行确认连接来自不同地址。没有在电脑上加载模型，没有用 ADB 转发推理接口。

以下各项使用测试机上导入的原始 GGUF，手机端客户端和服务端走实际监听地址，未复用前一请求的聊天内容。

| 当前模型 | 流式输出词元 | 结束条件 | 校验 |
| --- | ---: | --- | --- |
| Qwen3 0.6B | 5 | 模型结束 | 普通 JSON 与 SSE 均答北京 |
| Qwen3 4B | 12 / 7 | 指定 12 个词元上限 / 指定句号停止 | 分别返回 `length`、`stop`，第二次过滤了停止词 |
| Qwen3 30B-A3B | 21 | 模型结束 | 回答包括北京，另附介绍 |
| DeepSeek 1214 | 5 | 模型结束 | 来自完整单文件，回答“中国的首都是北京。” |

单独的界面测试在开启 HTTPS 后重建 Activity，核对模型和密钥保持有效，随后在生成期间将界面移至后台，收到完整回答和终止事件。回到前台时仍可查看原模型。其他测试覆盖无密钥和错密钥拒绝、同一时间第二个请求返回 429、长输入期间断线取消、停止后轮换密钥与证书、卸载模型时关闭服务。明确测试了同一手机上的短时前后台切换，未测量任意时长锁屏待机的网络可达性。

已同时安装本机同签名的应用与测试包、导入官方 0.6B Q8_0，并且电脑和手机处于同一子网后，可以用 Python 3.10 及以上版本执行以下命令。程序只发一个对话请求，完成后测试端会关闭临时服务。请勿直接打印或保存配对测试的原始 instrumentation 输出，其中包含一次性凭据。

```powershell
python tools/lan_probe.py --adb adb
```

常规使用只需要标准版 APK。连接方法见[局域网 API 指南](lan.md)。下载恢复用例需要模拟冷启动。测试写入临时断点前，请避免手动启动主界面提前读取下载状态。将 `SearchFlowPhoneTest` 放在单独的 instrumentation 进程执行，等待它结束后再做 `FoldTest` 或界面测试。

## 0.3.0 计算与缓存验证

这里记录的是同一台设备上的本地测量。Android 命令行程序与应用共用引擎，应用另外通过文件选择器的持久权限访问模型。单项投影的数值对照、端到端问答、不同网络时段的下载测速分别记录。

### CPU 与计算图

- 真机特性与指令运行探针确认 DotProd、I8MM 和 SME2，流式向量宽度为 64 字节。覆盖 Q8_0、Q4_K、Q5_K、Q6_K、IQ1_S 和 IQ2_XXS。双词元专用路径和保护逻辑加入后，174 组合成对照和四个模型的 210 组实际权重对照均通过，最大相对 L2 误差约为 4.80×10⁻⁷。整数激活以解量化 FP32 为基准，连续值激活以现有 DotProd 为基准。
- 在完整 DeepSeek 第 39 层 Q5_K 查询投影和第 20 层 Q8_0 共享投影上，I8MM 的 4,800 次重复计算未观测到偏差。原始 SME2 路径在 Q5_K 的 2,096 次测试中有 22 次与参考不符，单线程也有 1/696 次。加入重复计算保护后，两个矩阵合计 4,400 次中触发 33 次整投影回退，最终均通过。因此 SME2 仅在原生实验工具中开放。
- 同一首层查询投影、批量 128、6 个 CPU 线程，0.6B 的自动 CPU 路径中位数 3.59 毫秒，ARM 计算图提交 11.54 毫秒、完整计算 32.26 毫秒。4B 对应 15.56、27.03、84.04 毫秒。完整计算包含激活量化、调整布局与分组求和，预先打包权重的耗时未计入。计算图输出与 CPU 相对 L2 误差均小于 8×10⁻⁸。

### 稠密 GPU 计算

在手机上运行 `stella-bench`，让 CPU、Vulkan、Vulkan、CPU 依次独立加载一次。每次加载后 0.6B 连跑 3 轮，4B 连跑 2 轮。6 个线程，输入批量上限 16，上下文 1,024，贪心采样。每次清空对话，无前缀复用。两款模型加上对话模板后均为 47 个输入词元。原始问题如下。

> 请用中文简明地介绍一下月球的起源、内部结构和表面特征，说明不同的月相是怎样产生的，最后告诉我人类第一次登月发生在哪一年。

| 模型与输出上限 | 路径 | 两次加载（秒） | 加载后首词元中位数（毫秒） | 连续生成中位数（词元/秒） |
| --- | --- | ---: | ---: | ---: |
| 0.6B Q8_0，48 | CPU 自动 | 0.171 / 0.181 | 334.4 | 23.19 |
| 0.6B Q8_0，48 | Vulkan 全层 | 1.839 / 1.919 | 195.8 | 36.62 |
| 4B Q4_K_M，32 | CPU 自动 | 0.199 / 0.180 | 1,943.0 | 5.63 |
| 4B Q4_K_M，32 | Vulkan 全层 | 6.936 / 6.949 | 1,129.8 | 14.97 |

以上中位数分别来自每条路径 6 次和 4 次推理。连续生成不计首词元。Vulkan 首次加载包括重排权重、上传和数值校验，只问一次短问题可能花费更多时间。0.6B 在两条路径的末尾有少量用词区别，4B 在本次输出范围内文本相同。两款模型都到达了指定的输出上限，未对回答完整性打分。

使用 GGUF 实际嵌入行、首层、中层、末层和词表投影，对比生产着色器与独立的 CPU 解量化 FP32 路径。输入包含零块以及能精确量化的整数块。0.6B 与 4B 各 67 项，最大相对 L2 误差分别为 2.51×10⁻⁷ 和 4.73×10⁻⁷ 以内。该误差仅针对这些嵌入与投影。端到端路径受归约次序和逐层重新量化影响，加载校验的两组词表得分最大相对 L2 误差分别约为 0.031 和 0.015。

4B 的模型上限测试将上下文设置为 0，解析得到 40,960 个位置。该次运行按可用内存把 GPU 容量限制在 17,165 个位置，初始分配为 256，17 个词元的提问回答正确。没有一次性分配全部 KV。

应用测试用同一个 457 词元提示检查容量切换。正常模式从 256 扩展到 512 个位置，生成后重置至 256。另一次将 GPU 预算压到 272 个位置，在 17 次完整批量提交后转到 CPU 和存储，回答中包含“北京”。匿名 KV 文件实际分配 53,444,608 字节。再次询问复用 456 个输入位置，重置后文件长度为 0。测试不会将这个预算写入用户设置。

思考模式用真实 0.6B 生成 229 个词元。测试在每次回调核对正文，关闭思考块之前未显示思考文字，最终正文为 `2`。

0.6B 全层路径另用 4,190 次“星空。”和末尾的首都问题，实际输入 8,397 个词元，输出 7 个词元后正常结束。上下文设置为 12,288，实际 KV 扩容至 9,216 个位置。全层计算提交 532 次，GPU 端统计约 1,649 MiB。两次都答北京。以下各为一次运行，短输出的生成速度易受负载影响。测试覆盖了长输入及结尾问答，未衡量模型从全文检索的准确性。

| 注意力计算 | 首词元（秒） | 继续生成（词元/秒） |
| --- | ---: | ---: |
| 顺序累加历史位置 | 102.76 | 4.23 |
| 分段并行累加后合并 | 72.73 | 18.27 |

### MoE 对话重置

同一模型新建对话后再次输入“你好”，两次均只生成一个词元。两种模型的第二次请求均显示复用前缀为 0，匿名 KV 已先归零，首个输出与第一次一致。统计的是应用请求的专家字节数，系统页缓存会影响物理闪存读取。

| 模型 | 首次读取 | 重置后读取 | 第二次专家命中 |
| --- | ---: | ---: | ---: |
| Qwen3 30B-A3B | 5,523,001,344 | 4,024,258,560 | 528 / 1,927 |
| DeepSeek 1214 | 5,818,429,440 | 4,372,807,680 | 194 / 778 |

### 完整 DeepSeek 端到端对照

使用 6 线程、批量上限 16、专家缓存 1,024 MiB 和双路预读，询问“中国的首都是哪里？”。四次都是 9 个输入词元，输出“中国的首都是北京。”后结束。测试次序为 DotProd、自动、自动、DotProd。每次应用请求的专家读取量约 16.54 GB。

| 路径 | 两次首词元耗时（秒） | 两次连续生成（词元/秒） |
| --- | --- | --- |
| DotProd | 8.81 / 8.35 | 0.316 / 0.293 |
| 自动 I8MM + DotProd | 7.67 / 7.32 | 0.317 / 0.308 |

完整单文件的长输入测试使用存储 KV，缓存上限 1,024 MiB。输入“蓝色盒子里有五支铅笔。”重复 82 次，最后问盒子里有几支铅笔。实际编码共 590 个词元，超过第 20 层的 512 个压缩位置索引筛选阈值。应用从打开模型到完成输出用时 407.58 秒，回答 `5`。匿名 KV 文件分配 3,833,856 字节，新建会话后长度归零。配置选择了文件声明的 1,048,576 个位置，这次测试使用了其中的 590 个输入位置。

此前单独测试双路预读时，使用相同线程与批量、1,536 MiB 缓存，询问“法国的首都是哪里？”。均答巴黎。按层顺序读取总耗时 25.84 / 25.71 秒，双路预读 24.93 / 24.44 秒。对应进程峰值 RSS 约 1,720 / 1,715 MiB 和 1,863 / 1,872 MiB。预读有额外内存成本，运行预算不足时会退回顺序读取。

## Qwen3

30B-A3B Q4_K_M 单文件大小 18,556,685,824 字节。早期稳定性测试使用 6 个 CPU 线程、批量 16、上下文 1,024、专家缓存预算 2,048 MiB。三个独立的 26 token 输入，每轮输出 256 个 token。峰值 RSS 约 2,811 MiB。

| 轮次 | 首 token 等待 | 解码 token/s |
| --- | ---: | ---: |
| 1 | 6.91 秒 | 1.483 |
| 2 | 7.13 秒 | 1.475 |
| 3 | 7.65 秒 | 1.643 |

30B 另一次存储 KV 测试按文件声明设置了 40,960 个上下文位置和 4,096 MiB 专家缓存上限。实际输入为 17 个 token，生成 12 个，回答中包含北京。配置容量和实际已用长度需要分开看。

0.6B Q8_0 在 16,384 上下文下处理同一份 1,517 token 的输入并生成 7 个 token。内存与存储模式返回的文本完全一致。存储模式的 KV 临时文件实际分配了 175,185,920 字节，重置后大小归零。存储辅助模式也开启了按层释放权重，因此不能将两次运行的时间差全部归因于磁盘。

另一次使用 0.6B Q8_0 在设置中选择模型上限 40,960，提交 4,190 次“星空。”加一句“中国的首都是哪里？”和聊天模板。实际编码得到 8,397 个输入 token，生成 7 个 token，回答为“中国的首都是**北京**。”。从开始打开模型到生成结束约 466.95 秒，KV 临时文件实际分配 965,013,504 字节。此项覆盖超过 8,192 的实际输入和末尾问题，不衡量跨长文的信息提取准确率。

## 加速路径对照

早期短基准只卸载词表投影。表中的单位为解码 token/s。每项为一次短测，30B 的小幅差异不足以证明稳定收益。

| 模型 | CPU | Vulkan 整数点积 | ARM Data Graph INT8 |
| --- | ---: | ---: | ---: |
| 0.6B Q8_0，48 个 token | 27.918 | 20.153 | 14.481 |
| 4B Q4_K_M，48 个 token | 5.776 | 4.069 | 3.574 |
| 30B-A3B Q4_K_M，24 个 token | 1.341 | 1.394 | 1.421 |

在 4B 首层查询矩阵、批量 128 的独立算子对照中，CPU 四路打包前后耗时分别为 25.59 和 14.55 毫秒。这个算子基准与整模生成速度不同。没有将 Mali 的 Vulkan 数据图报告为玄戒独立 NPU。

## 搜索下载

测试机从魔搭即时查询 TinyLlama、Llama、Qwen3，查看真实仓库并获取文件。用相同 Qwen3 0.6B Q8_0 文件分段测试，1、2、4 路分别约为 3.27、4.50、10.34 MB/s。这里按断点实际保留的连续字节计速。各段长度和时段不同，网络可能波动。三次暂停并插入模拟的越过断点写入后，最终大小 639,446,688 字节，SHA-256 与仓库一致。前台服务测试还复用了本地已校验的数据，重新请求最后 16 MiB 并回读校验全文件。

在手机上覆盖安装签名标准版，16 项本地、合并与魔搭网络测试全部通过，包括原有模型的读取授权。搜索页的测试关键词返回 24 个实际结果。读取公开文件开头后识别出 Qwen3 和 DeepSeek 的架构，DeepSeek 五个远端索引生成的合并头部与 Android 原生合并工具一致。

单独测试 Hugging Face 时，当前手机网络连接官方接口超时，未验证该平台的在线下载。

## DeepSeek 1214

Unsloth UD-IQ1_S 首层使用真实 BOS 输入。ARM 量化路径与解量化 FP32 对照选择同一组 6 位专家，隐藏向量余弦相似度 0.999994，相对 L2 误差约 0.00358。九词元测试的批量和逐词元首层结果一致。

测试机上的源文件均通过对应发布摘要的 SHA-256 校验。原生工具依据第一片元数据重新排布 1,043 个张量描述符，合成 5,847,520 字节文件头。单个 GGUF 共 232,979,609,344 字节。单文件检查读取了跨越原第三、四片的专家权重、最后一层投影，以及 110.60 GB 的 Engram 表中首行、中间行和末行。

在手机存储上合成文件平均约 495 MB/s，逐字节比对平均约 410 MB/s。合并后的元数据、全部张量偏移与有效载荷比对通过。以下 SHA-256 由手机对合并结果重新计算，适用于本项目合并的这一份 UD-IQ1_S。

```text
1a57d8725793eb35fe77f49d16a1af2d5fce545113b5d378f2fb97d51a6cf7a9  DeepSeek-V4.1-Flash-1214-UD-IQ1_S.gguf
```

在完整回读同时进行的首次功能测试中，先在第 4 层取消请求，再提交“一加一等于几？只回答数字。”。输入含模板共 14 个 token，40 层完成后输出 `2`，下一步返回结束标记。6 个 CPU 线程、512 MiB 专家缓存上限、批量 16，首 token 等待 26.39 秒，含结束标记共 36.01 秒，进程峰值 RSS 378.22 MiB。输出仅有 1 个 token，不能由此计算连续解码速度。系统文件缓存未计入此 RSS。

注意力组件使用真实投影权重和确定性测试输入。第 2 层运行 1,037 个位置，第 20 层运行 525 个位置。另用重复的键和值构造跨 16,384 位置的候选块边界，检查最新部分块保留以及后续索引器的候选范围。批量 16 的内存模式与批量 13 的存储模式比较 209,920 个值，相对 L2 误差为 0。这是组件测试，不代表一次 16K 的完整模型问答。

## 构建 Android 原生工具

以下命令在开发机交叉编译。工具仅在 Android arm64 上运行。

```powershell
$ndk = Join-Path $env:ANDROID_HOME "ndk/29.0.14206865"
cmake -S engine -B .runtime/phone -G Ninja "-DCMAKE_TOOLCHAIN_FILE=$ndk/build/cmake/android.toolchain.cmake" -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-29 -DANDROID_STL=c++_static -DSTELLA_PHONE_TOOLS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build .runtime/phone --parallel 4
adb -d push .runtime/phone/stella-deep /data/local/tmp/stella-deep
adb -d shell chmod 700 /data/local/tmp/stella-deep
adb -d shell /data/local/tmp/stella-deep inspect /sdcard/Download/StellaLink/DeepSeek-V4.1-Flash-1214-UD-IQ1_S.gguf
```

`stella-join` 在手机上校验原始分片次序、张量长度和偏移，合成时以只读方式打开源文件。合并后重新比较整个有效载荷。独立 Android 下载器生成的单文件头部经核对与此工具一致。测试机上的共享存储不支持 `flock`，工具在 `/data/local/tmp/` 为同一个 ADB 用户保留互斥锁。重启合并时会先检查已写内容。

使用相同工具目录可验证 CPU 指令核与 GPU 数学算子。以下命令会在测试手机上启动计算。替换模型路径即可测其他文件。使用 `STELLA_GPU_VALIDATE=1` 会额外计算 FP32 对照，因此测量加载时间时需去掉这个环境变量。

```powershell
adb -d push .runtime/phone/stella-formats /data/local/tmp/stella-formats
adb -d shell chmod 700 /data/local/tmp/stella-formats
adb -d shell /data/local/tmp/stella-formats
adb -d push .runtime/phone/stella-kernels /data/local/tmp/stella-kernels
adb -d push .runtime/phone/stella-bench /data/local/tmp/stella-bench
adb -d shell chmod 700 /data/local/tmp/stella-kernels /data/local/tmp/stella-bench
adb -d shell /data/local/tmp/stella-kernels synthetic 6 9
adb -d shell /data/local/tmp/stella-kernels /sdcard/Download/StellaLink/DeepSeek-V4.1-Flash-1214-UD-IQ1_S.gguf 6 9 deep
adb -d shell /data/local/tmp/stella-kernels /sdcard/Download/StellaLink/DeepSeek-V4.1-Flash-1214-UD-IQ1_S.gguf 6 2400 stress i8mm
adb -d shell 'STELLA_GPU_VALIDATE=1 /data/local/tmp/stella-bench /sdcard/Download/StellaLink/Qwen3-0.6B-Q8_0.gguf 8 6 0 16 1 中国的首都是哪里？ dense 1024'
adb -d shell 'STELLA_GPU_VALIDATE=1 STELLA_GPU_FORMATS=1 STELLA_GPU_PORTABLE=1 STELLA_GPU_SMALL_BUFFERS=1 /data/local/tmp/stella-bench /sdcard/Download/StellaLink/Qwen3-0.6B-Q8_0.gguf 8 6 0 16 1 中国的首都是哪里？ dense 40960 8192'
```

`stella-bench` 的参数依次为模型文件、输出上限、线程数、专家缓存 MiB、输入批量、轮数、提示文本、执行模式、上下文容量和可选的 GPU KV 容量。使用 `cpu` 或 `dense` 比较 CPU 和全层 GPU。对照日志中的 `actual` 检查是否发生回退。Android 验证程序中 `STELLA_GPU_PORTABLE=1` 强制通用工作组，`=2` 还会关闭整数点积扩展。`STELLA_GPU_FORMATS=1` 配合 `STELLA_GPU_VALIDATE=1` 在独立测试区追加全部量化矩阵格式。`STELLA_GPU_SMALL_BUFFERS=1` 限制单缓冲区范围用于验证分页。标准应用不会读这些环境变量。
