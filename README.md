# StellaLink · 星之连结

[Android 正式版](https://github.com/Coyami-Mengluo/StellaLink/releases/latest) · [Windows x64 安装器](https://github.com/Coyami-Mengluo/StellaLink/releases/download/windows-latest/StellaLink-Windows-x64-Setup.exe) · [Windows x64 便携包](https://github.com/Coyami-Mengluo/StellaLink/releases/download/windows-latest/StellaLink-Windows-x64.zip)

StellaLink 支持在 Android 和 Windows x64 上搜索下载模型、离线对话和本地文生图。两端均可切换 StellaLink 与 llama.cpp 文本推理引擎，也可向局域网内的 Agent 提供聊天 API。Windows 和手机还可以分层计算同一个文本模型。源码功能可能早于 GitHub 已发布版本。安装包均不含模型。

[Windows 使用说明](windows/README.md) · [本地生图](docs/images.md) · [Windows API](docs/windows-api.md) · [安装和更新](docs/updates.md) · [模型兼容性](docs/compatibility.md) · [真机记录](docs/phone.md)

## 在 Windows 上使用

Windows 标准版目前处于预览阶段。安装器和便携包的功能相同。请从 [Windows 发布页](https://github.com/Coyami-Mengluo/StellaLink/releases/tag/windows-latest) 获取版本说明和 SHA-256。安装器尚未使用 Authenticode 签名，系统可能显示未知发布者。应用内更新会验证独立签名的更新清单和安装包摘要。

运行标准版安装器，或完整解压 ZIP 后运行 `StellaLink.exe`。点击 **下载模型** 搜索公开仓库，或拖入本地文本 GGUF。默认优先 CUDA，其次 Vulkan。StellaLink 引擎的 **优先让 CUDA 计算所有层** 可以让支持的模型在显存放不下全部权重时仍用显卡计算。MoE 只调入本批选中的专家，稠密模型逐层调入。关闭此项可让 CPU 接手放不下的层。显存和内存预算填 0 表示自动分配。CPU 侧 KV 可选自动、仅内存或用磁盘。

在手机 **设备 → 局域网 API** 打开 **Windows 分层协同**，电脑选择相同的单文件 GGUF，填写 HTTPS 地址、证书指纹和访问密钥。电脑执行前段层，手机执行后段层。首次连接会核对整份文件。中间向量包含对话信息，请只连接可信设备。详见 [Windows 运行与构建说明](windows/README.md)。

需要 Agent 时打开 **API 服务**，将服务地址、访问密钥和模型 ID 填入支持 Chat Completions 的客户端。默认仅本机可用。详见 [Windows API 与工具调用](docs/windows-api.md)。

## 在本机生成图片

在 Windows 点 **图像生成**，手机点 **生图**。先选模型类型，再点 **搜索下载** 或打开本机文件。已验证 SD 1.5 单文件 GGUF 和 SD Turbo 三个 FP16 SafeTensors 组件。Windows 自动模式优先 CUDA，Android 优先 Vulkan。详见 [文件选择、参数与实测记录](docs/images.md)。

## 在手机上使用

Android 版适用于 Android 10 及以上的 arm64 设备。大模型的可用性取决于模型结构、量化格式、可用内存、存储带宽和散热。能保存一个文件并不保证可以加载它。

在 [GitHub Releases](https://github.com/Coyami-Mengluo/StellaLink/releases/latest) 的附件中选择 `StellaLink-版本号-arm64.apk`。从 0.5.0 或更早版本升级时，先手动覆盖安装一次。请保留原应用，避免丢失会话和文件授权。0.6.0 起可在 **设备 → 应用更新 → 检查更新** 获取新版本。

1. 在 **模型 → 搜索下载** 输入模型名称、作者/仓库名，或粘贴魔搭、Hugging Face 的公开仓库链接。点搜索按钮或键盘上的搜索键。结果来自平台的实时接口。可以切换来源、GGUF 标签筛选和排序方式。
2. 选择仓库，按文件名或量化类型筛选。选择文件后检查发布者、许可证、大小及校验信息。在非计费 Wi-Fi 下会自动核对模型索引，其他网络可点 **检查兼容性**。下载前可选仅 Wi-Fi 和 1、2、4 路连接。一次下载一个模型，暂停后可以改并发数。
3. 文件保存至 `Download/StellaLink/`。应用读取远端分片目录，生成合并索引，直接写入单个文件。有 SHA-256 时会回读并核对。验证通过后才在下载目录公开文件。文件名冲突交由 Android 另存。
4. 支持的模型自动加入 **本地模型**。也可以点 **导入 GGUF 文件**，从系统文件选择器打开已有的完整文件。使用原位置，不复制权重。移除列表项会保留原文件。
5. 每个模型的卡片都有 **推理设置**。直接点 **加载** 使用默认值，或先为它选好计算路径、思考模式和上下文。在 **设备 → 当前运行** 查看实际执行路径、实际上下文、首个 token 等待时间、生成速度与专家缓存情况。新建对话会丢弃当前对话的前缀、KV 和检索状态。同一模型的只读专家权重可以复用，历史记录仍保存在应用私有目录。

通过 USB 放入的文件需要在 **模型 → 本地模型 → 导入 GGUF 文件** 中选一次。请在系统文件选择器中打开下载目录里的 `StellaLink` 文件夹，选择已合并的 `.gguf`。这会向应用授予该文件的持续只读权限，大文件也无需复制一遍。通过应用下载并自动入库的模型可直接加载。

搜索、查看仓库、检查兼容性和下载会访问模型平台及文件分发服务。下载期间可选开启系统通知。关闭通知后仍能在应用内查看进度。已保存的模型可离线使用。

默认在应用回到前台且连接非计费 Wi-Fi 时向 GitHub 检查正式版，每 24 小时最多自动检查一次。可在 **设备 → 应用更新** 关闭自动检查。下载和安装都需要你确认。应用会核对 SHA-256、包名、版本和签名，再交给 Android 安装。

## 让局域网里的设备连接手机

先加载一个模型，再进入 **设备 → 局域网 API → 设置局域网 API → 开启服务**。手机显示本次服务的地址、模型 ID 和访问密钥。把这三项填入同一子网内的 OpenAI 兼容客户端。默认使用 HTTPS，需要将本次服务的公开证书导出并交给客户端校验。仅支持 HTTP 的客户端可在可信内网手动切换，明文连接会暴露密钥和内容。

支持 `GET /v1/models` 和 `POST /v1/chat/completions`，包括普通 JSON 和流式 SSE。远端请求不使用手机上的会话内容，也不加入聊天记录。服务默认关闭。访问密钥在手机上固定保存，可手动重置。HTTPS 证书在服务重启时更新。详细设置、证书使用、请求示例和限制见[局域网 API 指南](docs/lan.md)。

## 每个模型单独设置

- 在 **模型 → 本地模型** 点卡片上的 **推理设置**，修改后点 **应用设置**。加载前就能配置。点 **跟随默认** 会移除这一个模型的单独配置。
- **模型库右上角** 设置所有未单独配置的模型。加载模型后，**对话页和设备页右上角** 设置当前模型。单独设置保存该模型的整套参数。切换路径、缓存或线程会重新加载，保留同一模型的对话。
- **思考模式** 取决于对话模板。支持开关的 Qwen3、Qwen3.5、Qwen4 和指定的 DeepSeek 1214 可以手动选择。其他模板会显示原因，模型主动生成的开头思考标签会单独折叠。思考占用输出额度，复制回答和后续对话只使用正文。
- **推理引擎** 可选 StellaLink 或内置 llama.cpp。后者支持 CPU 和实验性 Vulkan，按内存预算和启动校验选择实际路径，KV 使用内存。模型不符合某一引擎的要求时，请查看提示。跨设备分层使用 StellaLink。
- **计算路径** 在手机上默认 CPU。可选择 Vulkan 优先、Vulkan 输出层或 ARM 计算图 INT8 输出层。不可选的项会显示原因。按需读取专家的 MoE 可单独尝试输出层。完整 DeepSeek 1214 跟随默认时使用 CPU 和直接回答，需在本模型卡片中明确开启实验选项。
- 遇到旧版的“缺少 16 路子组”提示，升级后选择 **Vulkan 优先 → 自动选择**。也可以手动指定 **通用工作组**。在 **设备 → 当前运行** 查看驱动、校验和内存检查后的实际选择及回退原因。

## Android 版 StellaLink 引擎支持范围

支持 GGUF v2 / v3 单文件文本推理，识别 37 种张量类型，包括 **21 号 IQ3_S**。架构、量化组合、分词器和模板会分别检查。具体变体、测试覆盖和限制见[模型与硬件兼容性](docs/compatibility.md)。

| 模型系列 | 支持范围 |
| --- | --- |
| Qwen | Qwen2 / 2.5、Qwen2 MoE、Qwen3、Qwen3 MoE、混合注意力 Qwen3.5 和 Qwen3.5 MoE 文本布局。部分 MoE 变体只核对过远端索引 |
| Llama、Gemma、Phi | Llama 架构含 TinyLlama、SmolLM2、Llama 3，Gemma 1 / 2 / 3、Phi 3 的适配变体 |
| Qwen4 | `qwen4exp` CPU 纯文本实验路径，已测 Qwen4-35B-A3B UD-IQ1_M 合并 GGUF；HC / GDN / QSA / PLE 原生执行。支持内存或内存 + 存储 KV/QSA 缓存，暂不支持 GPU、视觉或 MTP 推测解码；[范围与数值验证](docs/qwen4-native.md) |
| DeepSeek | R1 Distill 的适配 Qwen / Llama 布局。V4.1 Flash 1214 为实验性纯文本，限定 [Unsloth UD-IQ1_S](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/tree/main/UD-IQ1_S) 的合并单文件布局 |
| 其他公开仓库 | 可以搜索、检查和下载。未通过检查的完整文件保留在下载目录中 |

暂不支持需要登录或额外授权的仓库、将 SafeTensors 作为文本聊天模型加载、图像输入、服务器自动执行工具和任意架构的自动转换。0.7.0 的局域网 API 支持 OpenAI Tool Calling，由客户端 Agent 校验并执行工具，详见[Agent 接入](docs/lan.md#agent--tool-calling)。仓库可能漏标 GGUF，找不到时可以关闭标签筛选或直接粘贴仓库链接。详细行为见[搜索下载说明](docs/downloads.md)。

## 自定义推理

- **上下文长度** 可以直接输入 token 数。填 0 使用 GGUF 声明的最大值。长上下文同时容纳提示词、历史、模板和输出。请区分模型声明的上限与真机实际测过的长度。
- **单次输出上限** 填 0 取消单独的生成数量限制。遇到结束标记、上下文用完、手动停止、温度或系统内存预警仍会停下。前台聊天切入后台时会停止生成。用户主动开启的局域网服务可以继续处理远端请求。
- **KV 缓存** 可选自动、内存或内存加存储。自动模式按运行预算选择。存储模式使用应用私有的匿名临时文件，按使用量写入，模型释放或进程退出后由系统回收。频繁处理长输入会增加耗时和闪存读写。
- **MoE 专家缓存** 可输入 MiB 上限，填 0 关闭。自动选项使用剩余内存预算。每次加载时按当前可用内存缩减过高的设置。未缓存的专家仍从原始 GGUF 读取。
- **CPU 输入加速** 默认在支持 I8MM 的手机上用矩阵乘法处理多词元输入，逐词生成用 DotProd。线程数可以指定到当前可见的 CPU 核心数。可在设置中选择仅 DotProd 对照速度。
- **GPU 共享内存预算** 手机上的 GPU 与 CPU 共用内存。可按 MiB 指定预算，也可以填 0 自动分配。常规稠密模型在全层放不下时可由 Vulkan 执行前段、CPU 执行后段。设备页显示实际层数。混合注意力暂不支持拆层。
- **GPU KV 缓存上限** 在选择 Vulkan 优先后显示。填 0 自动分配，或输入至少 64 个位置。可同时选 **内存 + 存储**，让 GPU 先运行，超出其预算后保留前缀，转到 CPU 使用临时文件继续。只选 **内存** 时需要留足转移后的内存。该上限与整个模型的上下文长度分别设置。
- **输出层实验** 只把词表投影交给加速器，会额外占用内存，可能比 CPU 慢。测试手机的 NNAPI 只枚举到 CPU 参考驱动，未验证独立 NPU 执行模型。

## Android 构建

使用 JDK 17、Android SDK 35、NDK 29.0.14206865、CMake 3.31.6 和项目内的 Gradle Wrapper。设置 `ANDROID_HOME` 或 Android Studio 的本机 SDK 位置。首次构建需要联网取得依赖。默认编译 llama.cpp 和 stable-diffusion.cpp 的 Vulkan 模块，还需要宿主机 C++ 编译器、Python 3 和 Git。可分别用 `-PllamaVulkan=false` 和 `-PimageVulkan=false` 关闭这两个模块的 Vulkan 支持，StellaLink 文本引擎的 Vulkan 支持仍保留。

```powershell
.\gradlew.bat :app:assembleDebug :app:assembleDebugAndroidTest
.\gradlew.bat :app:lintDebug :app:assembleRelease
```

Android 包生成在 `app/build/outputs/apk/`。Release 构建默认未签名。请使用自己保管的签名密钥发布。项目不包含模型、签名密钥、设备标识和私有访问令牌。

- [模型与硬件兼容性](docs/compatibility.md)
- [执行路径与内存管理](docs/runtime.md)
- [Android 局域网服务与客户端示例](docs/lan.md)
- [Windows API 服务与 Agent](docs/windows-api.md)
- [本地生图与样例模型](docs/images.md)
- [Android 真机验证步骤和记录](docs/phone.md)
- [搜索、分片合并和断点恢复](docs/downloads.md)
- [应用更新、签名和发布流程](docs/updates.md)

代码按 [Apache-2.0](LICENSE) 分发。引入的量化码表和头文件声明等来源见 [NOTICE](NOTICE)。模型权重遵循各自发布方的授权条款。
