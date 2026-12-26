# StellaLink 本地生图

Windows 和 Android 都能从文字生成 PNG。搜索和下载会访问你选择的公开仓库，推理只读取本机文件，安装包没有捆绑权重。**第一次建议用 SD Turbo，512 × 512、4 步、CFG 1**。想只选一个文件，可以用下面的 SD 1.5。

## 准备权重

在 Windows 打开 **图像生成**（Ctrl+I），在手机打开 **生图**。选好模型类型后点击 **搜索下载**，也可以从下载页切换至 **生图**。输入下方仓库名，按文件选择对应版本。已在本机的文件直接选择即可。

### 方式一 · SD Turbo，三个组件

选择 **SD Turbo · 分组件**。在 [stabilityai/sd-turbo](https://huggingface.co/stabilityai/sd-turbo/tree/b261bac6fd2cf515557d5d0707481eafa0485ec2) 中分别选择下面三个 FP16 文件。下载任务完成后可用 **用于生图**，或点生图页对应的文件栏。

| 文件栏 | 仓库内相对路径 |
| --- | --- |
| 扩散模型 | `unet/diffusion_pytorch_model.fp16.safetensors` |
| 文本编码器 | `text_encoder/model.fp16.safetensors` |
| VAE | `vae/diffusion_pytorch_model.fp16.safetensors` |

第一行和第三行的文件名相同。手动保存时保留各自目录，或给文件名加上 `unet-` 和 `vae-` 前缀。应用下载时也会区分组件名。**SD Turbo / XL Turbo** 是整合包选项，只有一个 UNet 文件时应切换到分组件模式并补齐其余文件。

### 方式二 · SD 1.5，单文件

在 [second-state/stable-diffusion-v1-5-GGUF](https://huggingface.co/second-state/stable-diffusion-v1-5-GGUF/blob/031b5f5df991f511b3f5fa8fed6d99048ababb69/stable-diffusion-v1-5-pruned-emaonly-Q4_0.gguf) 选择 `stable-diffusion-v1-5-pruned-emaonly-Q4_0.gguf`。在 **SD 1 / 2 / XL · 整合包** 的 **主模型** 栏选中此文件，其余组件留空。建议 512 × 512、16 至 20 步、CFG 7。

## 生成第一张图

1. 在提示词中填入 `watercolor painting of a red fox in a meadow, pine trees and mountains at sunset, vibrant colors`。这两款模型建议先用英文描述。负面提示词留空，采样器和调度器使用模型默认值。
2. 设备选 **自动**，种子填 `42` 或留空随机。开始前关闭本机正在运行的聊天 API，并等待其他推理任务结束。生图会释放聊天模型占用的资源，保留对话文字。
3. Windows 点 **生成图像**（Ctrl+Enter），手机点 **生成图片**。手机请保持前台。实际使用的计算设备、耗时和种子以完成后的结果栏为准。可以中途停止，Windows 也可以按 Esc。
4. 合意的结果请及时保存。Windows 自选 PNG 位置。手机在应用内保留最近一张结果，点 **保存到相册** 写入 `Pictures/StellaLink`。复用种子方便比较参数，设备、驱动和采样设置变化仍可能改变结果。

## 设备和文件

- **Windows** 的独立生图进程支持 CUDA、Vulkan 和 CPU，自动模式优先 CUDA。内存与显存预算可留空自动规划。SD 系列的 Diffusers 分组件布局使用临时硬链接，三个组件请放在同一个可写的本地卷上，推荐 NTFS。关闭程序后保留原权重。
- **Android** 在独立进程内运行，自动模式先尝试 Vulkan，失败时尝试 CPU。通过 USB 放入的文件请从 **生图** 页的相应文件栏逐一选择并授权。建议放在下载目录，用可随机读取的本地文件。移动或改名后需要重新选择。手机内存不足可先降低尺寸、开启 **VAE 分块解码**，设备过热时等待降温。
- 支持完整的 GGUF、SafeTensors 文件。部分按 GGUF 规范拆分的文件可在下载时合并。SafeTensors 索引分片、Pickle 格式的 `.ckpt`、文本聊天用 GGUF 不能直接作为生图模型。请只使用可信来源，并遵循模型许可。
- 宽和高都应是 16 的倍数，手机每边 128 至 1536，Windows 每边 128 至 2048。参数范围只用于校验输入，实际能生成的尺寸取决于模型、驱动和可用内存。

## 已验证范围

| 模型 | Windows x64 · RTX 4070 | Android arm64 · 小米测试机 |
| --- | --- | --- |
| SD 1.5 Q4_0 整合包 | CUDA，512 × 512，16 步，约 5.6 秒 | Vulkan，512 × 512，16 步，约 104 秒 |
| SD Turbo FP16 分组件 | CUDA，512 × 512，4 步，约 3.8 秒 | Vulkan，512 × 512，4 步，约 32 秒 |

这是开发实测的单次结果。提示词和机器状态有差异，时间仅供估算。手机另做过 CPU 小图、停止任务和相册保存测试。

还提供 SD 2、SDXL、XL Turbo、FLUX.1 Dev / Schnell、SD 3 / 3.5、Z-Image Turbo、Qwen Image、FLUX.2 和自定义组件的文件布局与参数预设，可选配 LoRA。**这些组合尚未逐一验证出图**。预设帮助选择组件，兼容性还取决于具体权重、量化和后端。较大的模型可能超出设备能力。当前功能限本机文字生成图片，聊天 API 暂未提供图像接口。

图像推理由 [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp/tree/0a45f1ec4c4dde81ac8fe1b231bed42756498649) 提供。
