# 安装与更新 StellaLink

本页介绍 Android APK。Windows 标准版的安装器、便携包与独立签名清单见 [Windows 更新与卸载](../windows/README.md#更新与卸载)。两端使用不同的更新通道，已生成的本地安装包需要发布后才能被在线检查发现。

## 第一次安装

1. 用 Android 10 或更新的 arm64 手机打开 [StellaLink 正式发布页](https://github.com/Coyami-Mengluo/StellaLink/releases/latest)。
2. 在附件中下载 `StellaLink-版本号-arm64.apk`。例如 [0.6.0 安装包](https://github.com/Coyami-Mengluo/StellaLink/releases/download/v0.6.0/StellaLink-0.6.0-arm64.apk)。源代码压缩包无法直接安装。
3. 打开文件，按 Android 的提示确认。已有旧版时直接覆盖安装，保留应用数据和模型文件授权。从 0.5.0 或更早版本升级需要手动完成这一步。

若提示签名冲突，请核对原版的安装来源。使用其他密钥编译的包无法保证与公开版本相互覆盖。**请先保留原应用**，卸载可能清除应用私有的聊天记录、设置和已授予的文件访问权限。

## 在应用里获取更新

0.6.0 起进入 **设备 → 应用更新**。点 **检查更新** 可以立即查看最新正式版。若有新版本，首页顶部也会出现更新入口。可在更新面板中查看版本号、大小和说明，并选择 **下载更新**。下载中可以取消，中断后需要重新下载。更新包存放在应用私有缓存中，与 `Download/StellaLink/` 中的模型分开。

安装前请完成当前对话、关闭局域网 API、暂停或完成模型下载。点 **安装更新** 后，若 Android 要求[授权安装来源](https://developer.android.com/reference/android/content/pm/PackageManager#canRequestPackageInstalls())，可自行决定是否打开系统设置授权。返回后再点一次 **安装更新**，在系统界面确认。也可以直接从 GitHub 发布页下载。应用不会静默安装或替你修改系统设置。

自动检查默认开启。打开应用或回到前台时，若系统确认 Wi-Fi 能访问互联网且不计费，距上次尝试满 24 小时后才会再次自动查询。可以随时关闭 **自动检查更新**。检查只向 GitHub 获取公开版本信息，网络服务可以看到正常连接带来的 IP 地址和请求头。应用在本地比较版本，不向更新接口发送设备标识、会话、模型清单、提示词或局域网密钥。自动检查不会下载 APK。离线使用已保存的模型不受影响。

## 文件校验

- 应用优先读取 [GitHub 最新正式版接口](https://docs.github.com/en/rest/releases/releases#get-the-latest-release)，按版本匹配唯一已上传的 arm64 APK 和 GitHub 提供的[附件摘要](https://docs.github.com/en/rest/releases/assets)。接口无法访问或缺少摘要字段时，可以从同一仓库的 [latest 发行附件](https://docs.github.com/en/repositories/releasing-projects-on-github/linking-to-releases) 读取 [update.json](https://github.com/Coyami-Mengluo/StellaLink/releases/latest/download/update.json)。
- APK 地址由固定仓库和版本号构造，只接受 GitHub 及指定文件分发域名的 HTTPS 链接。下载会检查长度和 SHA-256。正式包名为 `io.stellalink.app`，版本号与 Android 版本代码均须增加。APK 必须与已安装版本使用相同签名，或提供从当前证书向前轮换的记录。仅有相同的早期证书无法通过应用的检查。
- 点安装时会重新校验缓存文件。应用通过 [FileProvider](https://developer.android.com/reference/androidx/core/content/FileProvider) 向系统安装程序临时授予该文件的读取权限。最终由 Android 验证[安装包和签名轮换记录](https://source.android.com/docs/security/features/apksigning/v3)。
- 0.6.0 起的正式签名证书 SHA-256 为 `cdb6f311d38fb0140095f834b5d675cd778111affa2252d1ff02253d7d19466c`。这是证书指纹。每一版 APK 文件的 SHA-256 请查看该版的 `SHA256SUMS.txt`。手动安装前，可用 Android SDK 的 [apksigner](https://developer.android.com/tools/apksigner) 核对签名。

```powershell
apksigner verify --verbose --print-certs StellaLink-0.6.0-arm64.apk
Get-FileHash -Algorithm SHA256 -LiteralPath StellaLink-0.6.0-arm64.apk
```

无法连接时可切换网络后手动重试。若显示校验失败，请丢弃该下载文件，到正式发布页核对版本和摘要。签名不符时请停止安装，保留原应用。

## 维护者发布步骤

1. 在 `app/build.gradle.kts` 同时递增 `versionCode` 和 `versionName`。正式版使用三段数字，如 `0.6.0`。简体中文更新说明保存为 UTF-8，长度为 1 至 1600 个字符。
2. 运行 `./gradlew :app:lintDebug :app:assembleRelease`，在安全环境中使用对应的正式密钥和签名继承记录签署 APK，核对证书指纹。保管好密钥、密码和轮换记录的离线备份。私钥和密码不能提交到仓库、CI 日志或发行附件。
3. 使用 PowerShell 7 和 Android SDK Build Tools 35.0.0，在一个新的输出目录中生成发行附件。设好 `ANDROID_HOME` 或传入 `-SdkDirectory`。脚本校验签名有效性、包名、arm64、版本、调试标志和对齐，维护者另行核对发布证书身份。

```powershell
./tools/package_release.ps1 -SignedApk ./signed.apk -ReleaseNotes ./docs/releases/v0.6.0.md -OutputDirectory ./dist/release-0.6.0
```

4. 在真机验证旧版覆盖升级、文件权限和主要功能。准备以 `v` 开头的 Git 标签，在该标签下创建草稿，上传脚本生成的 APK、`update.json` 与 `SHA256SUMS.txt`。检查附件完整、名称和摘要正确后发布为最新正式版。发布后再从应用发起一次检查。已发布的文件如需修正，递增版本号再发新版。

派生项目应使用单独的应用 ID、签名和发布仓库。请同时调整 Gradle 配置、`ReleaseInfo.PACKAGE`、`ReleaseInfo.REPOSITORY`、打包脚本和测试期望值，避免误向原仓库请求更新。
