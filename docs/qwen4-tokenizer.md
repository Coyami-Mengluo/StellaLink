# Qwen4 自研分词器

生产运行仍在 StellaLink 自研 `Tokenizer` 内，无 llama.cpp、tiktoken、Python 或外部分词运行时依赖。新增 `Chat::Qwen4=10` / `Split::Qwen4=6` 不改变旧模型的枚举值和 BPE/SPM 路径。

模型 GGUF 的 `tokens` 与 `token_type` 传入 `VocabData`：类型 1 的普通词元按 GPT 字节字母表还原，其 ID 直接作为 mergeable rank。一个正则段若整体存在，直接返回对应 ID（ignore_merges）；否则从字节回退开始，逐次合并 rank 最低的相邻字节串，同 rank 时先合并左边。用堆和失效候选检查避免反复扫描整段。不依赖 GGUF 是否保存传统 merges 列表。

`Qwen4Prompt` 使用官方 Qwen4 Unicode 正则，保留组合标记 `\p{M}`，数字逐个分段。前端只传 UTF-8 字节边界和显式负控制码；普通文本、JSON Schema 和工具参数中看似控制词元的字符串不会转为控制。控制码 -1/-2 是 im_start/im_end，-3/-4 是 think 开关，-5/-6 为 BOS/EOS，-7/-8 为 tool_call 开关。只有对应模板能生成这些负码。

参考规范是 [Qwen4 官方 tokenizer](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/tokenization_qwen4.py) 和 [消息编码器](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/encoding_qwen4.py)。`tools/qwen4_tokenizer_golden.py` 在开发电脑使用 tiktoken/regex 作测试 oracle，读取实际 GGUF 词表生成二进制测试集和 Android 预分词黄金夹具；这些依赖不参与 Android 构建。

2026-12-23 手机组件验证：实际 UD-IQ1_M 模型词表共 248320 项，其中 248044 普通词元。`engine/token_probe.cpp` 与自研 `token.cpp` 独立交叉编译后，在手机对 601 例、27727 个 token ID 逐一比对，全部一致。覆盖中英文、组合标记、emoji、空白、数字、MCP 风格名称、工具 XML、普通文字中的控制标记及显式模板控制。已知短文本 `The quick brown fox` 对应 `[760,3841,13477,37550]`。

在同一真实 Android 手机上，600 例 Unicode 正则切段与 Python regex 黄金夹具逐段一致；并行保留官方完整消息模板、旧 400 复现、新边界与其他家族工具解析，共 14 个仪器测试通过。Android 默认使用 Unicode 字符类，不传其不支持的 Java SE `UNICODE_CHARACTER_CLASS` 标志。生产预分词逐段写出并使用紧凑 IntArray，避免一次建立大型子串列表。

2026-12-24 追加完整官方消息编码链路验证：`tools/qwen4_template_golden.py` 先核对参考编码器 SHA-256，再从其 `EncodeSegment` 生成 4 份完整 prompt。包括 system/user/assistant/tool 的多段 `content[]`、历史工具调用与普通正文中的字面控制标记。Android 模板的 UTF-8 字节和每个普通/控制边界与官方夹具完全一致；同一手机的自研 C++ 分词器逐一匹配全部 **1038 个 token ID**。这是在先前 601 例基础上的追加验证，不用平铺后重新分词来替代官方分段。

工具 JSON 引用按官方 `json.dumps(ensure_ascii=False)` 处理，斜线原样保留，真实反斜线和控制字符仍正确转义。追加 MCP 名称、URL/引用、带斜线键和 Unicode/控制字符的完整黄金例，避免 Android JSON 将 `/` 写成 `\/` 后模型在 XML 函数名中照抄。严格调用名称验证未放宽。

Qwen4 保留每个文本 content part 的边界，例如 `"we"` + `"ather"` 与单串 `"weather"` 的词元不同；助手历史仅裁剪最外侧空白，内部片段与空白仍保留。其它模型继续使用原有文本拼接逻辑。

以上是分词组件验证，完整模型与 Agent 端到端结果另见 [真机记录](phone.md) 和 [自研 Qwen4 数值验证](qwen4-native.md)。
