package io.stellalink.app

import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.os.Build
import android.os.PersistableBundle
import android.widget.Toast
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.window.DialogProperties
import androidx.compose.ui.window.SecureFlagPolicy
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

private fun copyValue(context:Context,label:String,value:String,sensitive:Boolean=false) {
    val clip=ClipData.newPlainText(label,value)
    if(sensitive) clip.description.extras=PersistableBundle().apply {
        putBoolean("android.content.extra.IS_SENSITIVE",true)
    }
    context.getSystemService(ClipboardManager::class.java).setPrimaryClip(clip)
    if(Build.VERSION.SDK_INT<33) Toast.makeText(context,label+"已复制",Toast.LENGTH_SHORT).show()
}

@Composable private fun ConnectionValue(label:String,value:String) {
    val context=LocalContext.current
    Row(Modifier.fillMaxWidth(),verticalAlignment=Alignment.CenterVertically) {
        Column(Modifier.weight(1f),verticalArrangement=Arrangement.spacedBy(4.dp)) {
            Hint(label)
            Text(value,color=palette.onSurface,fontSize=14.sp,lineHeight=20.sp,fontFamily=FontFamily.Monospace)
        }
        Tool(Mark.Copy,"复制"+label,tint=palette.primary) {copyValue(context,label,value)}
    }
}

@Composable internal fun LanPanel(state:Screen,studio:Studio) {
    val status by studio.lan.state.collectAsStateWithLifecycle()
    var show by rememberSaveable {mutableStateOf(false)}
    val remote=state.stage==Stage.LAN
    Panel {
        Row(verticalAlignment=Alignment.CenterVertically,horizontalArrangement=Arrangement.spacedBy(9.dp)) {
            Symbol(Mark.Code,palette.primary,20.dp)
            Heading(if(status.layers) "Windows 分层协同" else "局域网 API",Modifier.weight(1f))
            Dot(if(status.running) palette.secondary else palette.outline)
            Hint(when {
                status.starting -> "启动中"
                remote -> "推理中"
                status.running -> "已开启"
                else -> "已关闭"
            })
        }
        when {
            status.running -> {
                Text(status.url,fontFamily=FontFamily.Monospace,fontSize=14.sp,color=palette.onSurface)
                Hint(if(remote && status.layers) state.layerStatus+"  ·  已处理 "+state.processed+" token"
                    else if(remote) "正在处理 "+state.processed+" / "+state.prompt+"，已生成 "+state.generated+" token"
                    else status.model+"  ·  已完成 "+status.completed+" 次请求")
            }
            status.error!=null -> Hint(requireNotNull(status.error),color=palette.error)
            else -> Hint("提供 OpenAI 兼容 API，或与 Windows 版一起分层运行同一个模型。")
        }
        if(remote) OutlinedButton(onClick=studio::stop,enabled=!state.stopping,modifier=Modifier.fillMaxWidth()) {
            Text(if(state.stopping) "正在停止…" else "停止本次生成")
        }
        Row(Modifier.fillMaxWidth(),verticalAlignment=Alignment.CenterVertically,
            horizontalArrangement=Arrangement.spacedBy(12.dp)) {
            if(status.enabled) {
                OutlinedButton(onClick=studio::stopLan,modifier=Modifier.weight(1f)) {Text("关闭服务",color=palette.error)}
                StarButton("连接信息",Modifier.weight(1f),enabled=status.running) { show=true }
            } else {
                StarButton("设置局域网 API",Modifier.fillMaxWidth(),enabled=!state.busy,icon=Mark.Code){ show=true }
            }
        }
    }
    if(show) LanSheet(state,studio,status){show=false}
}

@Composable private fun LanSheet(state:Screen,studio:Studio,status:LanState,close:()->Unit) {
    val context=LocalContext.current
    val scope=rememberCoroutineScope()
    var port by rememberSaveable {mutableStateOf("8080")}
    var https by rememberSaveable {mutableStateOf(true)}
    var layers by rememberSaveable {mutableStateOf(false)}
    var preferGpu by rememberSaveable {mutableStateOf(true)}
    val options=remember(state.catalog) {state.catalog.filter{it.canServeLayers}}
    var selected by rememberSaveable {mutableStateOf(state.loaded?.uri)}
    val workerModel=options.firstOrNull{it.uri==selected} ?: options.firstOrNull()
    var menu by remember {mutableStateOf(false)}
    var confirmHttp by remember {mutableStateOf(false)}
    var confirmRotate by remember {mutableStateOf(false)}
    var reveal by remember(status.url,status.keyVersion) {mutableStateOf(false)}
    val export=rememberLauncherForActivityResult(ActivityResultContracts.CreateDocument("application/x-pem-file")) {uri->
        val pem=studio.lan.pem()
        if(uri!=null && pem!=null) scope.launch {
            val ok=withContext(Dispatchers.IO) {
                runCatching {
                    requireNotNull(context.contentResolver.openOutputStream(uri,"wt")).use{it.write(pem.toByteArray())}
                }.isSuccess
            }
            Toast.makeText(context,if(ok)"本次服务证书已导出" else "无法保存证书",Toast.LENGTH_SHORT).show()
        }
    }
    Sheet(if(status.running) "连接信息" else "局域网 API",close) {
        Column(Modifier.weight(1f,fill=false).verticalScroll(rememberScrollState()),
            verticalArrangement=Arrangement.spacedBy(12.dp)) {
            status.error?.let {Hint(it,color=palette.error)}
            if(status.running) {
                Hint(if(status.layers) "电脑端选择同一份 GGUF 和分层协同，填写服务地址、访问密钥和证书指纹。"
                    else if(status.external) "已收到其他设备的请求，本次已完成 "+status.completed+" 次对话。"
                    else "在同一局域网的客户端选择 OpenAI 兼容服务，填写以下三项。")
                if(status.layers && state.layerStatus.isNotBlank())
                    Hint(state.layerStatus+"  ·  已处理 "+state.processed+" token")
                Panel {
                    ConnectionValue("服务地址  ·  Base URL",status.url)
                    HorizontalDivider(color=palette.outlineVariant)
                    ConnectionValue(if(status.layers) "协同模型" else "模型 ID",status.model)
                    HorizontalDivider(color=palette.outlineVariant)
                    Row(Modifier.fillMaxWidth(),verticalAlignment=Alignment.CenterVertically) {
                        Column(Modifier.weight(1f),verticalArrangement=Arrangement.spacedBy(4.dp)) {
                            Hint("访问密钥  ·  API Key")
                            Text("•••• •••• ••••",color=palette.onSurface)
                        }
                        TextButton(onClick={reveal=true}) {Text("查看")}
                        TextButton(onClick={confirmRotate=true}) {Text("重置")}
                        Tool(Mark.Copy,"复制访问密钥",tint=palette.primary) {
                            studio.lan.key()?.let{copyValue(context,"访问密钥",it,true)}
                        }
                    }
                }
                if(status.fingerprint.isNotBlank()) {
                    Panel {
                        Heading("信任本次 HTTPS 连接")
                        Hint("将导出的证书交给客户端，仅用于校验此服务。重新开启后需更新证书。")
                        ConnectionValue("证书指纹  ·  SHA-256",status.fingerprint)
                        OutlinedButton(onClick={export.launch("StellaLink.pem")},modifier=Modifier.fillMaxWidth()) {
                            Text("导出本次服务证书")
                        }
                    }
                } else Hint("正在使用 HTTP 明文连接。请只在可信网络中使用。",color=palette.error)
                if(status.layers) {
                    Hint("已完成 ${status.completed} 次协同。重新开启后请更新电脑上的证书指纹。关闭本服务会停止协同并释放后段缓存。")
                } else {
                Panel {
                    Text("GET  /v1/models\nPOST /v1/chat/completions",fontFamily=FontFamily.Monospace,
                        color=palette.onSurface,fontSize=13.sp,lineHeight=21.sp)
                    Hint("请求头使用 Authorization: Bearer 加空格与访问密钥。应用不会保存远端对话。")
                }
                Hint("访问密钥固定保存，重启服务后无需重新填写；需要时可手动重置。同一客户端的连续多轮对话会自动复用上下文缓存。")
                }
            } else if(status.starting) {
                LinearProgressIndicator(Modifier.fillMaxWidth())
                Hint("正在检查本地网络并启动服务…")
            } else {
                Panel {
                    Row(Modifier.fillMaxWidth(),verticalAlignment=Alignment.CenterVertically) {
                        Heading("Windows 分层协同",Modifier.weight(1f))
                        Switch(checked=layers,onCheckedChange={layers=it},enabled=!state.busy)
                    }
                    Hint(if(layers) "两端使用 StellaLink 引擎，手机执行后段层。请保留完全相同的单文件 GGUF。中间向量也包含对话信息，请只连接可信电脑。"
                        else "关闭时使用 OpenAI 兼容 API。开启后此端口仅用于分层推理。")
                }
                if(layers) Panel {
                    Heading("手机端模型")
                    if(workerModel==null) {
                        Hint("请导入常规注意力的单文件文本模型，例如 Qwen3 或 Llama。目前不支持混合注意力、Qwen4 或 DeepSeek V4.1 分层。")
                        OutlinedButton(onClick={close();studio.catalog()},modifier=Modifier.fillMaxWidth()) {
                            Text("前往本地模型")
                        }
                    } else {
                        Box(Modifier.fillMaxWidth()) {
                            OutlinedButton(onClick={menu=true},modifier=Modifier.fillMaxWidth()) {
                                Text(workerModel.file+"  ▾",maxLines=2)
                            }
                            DropdownMenu(expanded=menu,onDismissRequest={menu=false}) {
                                options.forEach {item->
                                    DropdownMenuItem(text={Text(item.file)},onClick={selected=item.uri;menu=false})
                                }
                            }
                        }
                        Hint("${workerModel.layers} 层  ·  电脑设置的上下文不得超过手机当前上限 ${state.effective(workerModel).context} token")
                        Row(Modifier.fillMaxWidth(),verticalAlignment=Alignment.CenterVertically) {
                            Text("优先使用手机 GPU",Modifier.weight(1f),color=palette.onSurface)
                            Switch(checked=preferGpu,onCheckedChange={preferGpu=it},enabled=!workerModel.moe)
                        }
                        Hint(if(workerModel.moe) "MoE 后段当前使用 CPU。" else "支持的稠密模型优先使用 Vulkan，显存不足或校验失败时会显示 CPU 路径。")
                        if(state.loaded!=null) Hint("开启后会先卸载当前整模。聊天记录与模型文件保留。")
                    }
                } else Panel {
                    Heading("共享当前模型")
                    val model=state.loaded
                    if(model==null) {
                        Hint("先在本地模型里加载一个 GGUF，再回来开启服务。")
                        OutlinedButton(onClick={close();studio.catalog()},modifier=Modifier.fillMaxWidth()) {
                            Text("前往本地模型")
                        }
                    } else {
                        Text(model.apiName,color=palette.onSurface,fontSize=15.sp)
                        Hint("每次只处理一条请求。远端消息与手机对话分开，不写入历史记录。")
                    }
                }
                Panel {
                    OutlinedTextField(value=port,onValueChange={v->
                        if(v.length<=5 && v.all{it in '0'..'9'}) port=v
                    },modifier=Modifier.fillMaxWidth(),singleLine=true,label={Text("监听端口")},
                        keyboardOptions=KeyboardOptions(keyboardType=KeyboardType.Number,imeAction=ImeAction.Done),
                        isError=port.toIntOrNull() !in 1024..65535)
                    if(port.toIntOrNull() !in 1024..65535) Hint("请输入 1024 至 65535",color=palette.error)
                    Row(Modifier.fillMaxWidth(),verticalAlignment=Alignment.CenterVertically) {
                        Text("HTTPS 加密",Modifier.weight(1f),color=palette.onSurface)
                        Switch(checked=layers || https,onCheckedChange={https=it},enabled=!layers)
                    }
                    if(layers) Hint("分层模式始终使用 HTTPS。电脑核对证书指纹后才会发送密钥。")
                    else if(https) Hint("使用临时证书。客户端需支持指定受信任的证书文件。")
                    else Hint("HTTP 不加密密钥、问题和回答。请仅用于可信的私人网络。",color=palette.error)
                }
                Hint("仅监听当前 Wi-Fi 或以太网的内网 IPv4 地址。开启后允许后台处理请求，可能增加耗电。网络断开、模型重新加载或退出应用时自动关闭。")
                Hint("访问密钥固定保存，重启服务后无需重新填写。请勿对外转发端口，只把密钥交给可信的设备。")
            }
            if(status.enabled) {
                OutlinedButton(onClick=studio::stopLan,modifier=Modifier.fillMaxWidth()) {Text("关闭服务",color=palette.error)}
            } else StarButton(if(layers) "开启分层协同" else "开启服务",Modifier.fillMaxWidth(),
                    enabled=(if(layers) workerModel!=null else state.loaded!=null) && !state.busy &&
                    port.toIntOrNull() in 1024..65535,icon=if(https || layers) Mark.Lock else Mark.Code) {
                if(layers) workerModel?.let {studio.startLayers(it,port.toInt(),preferGpu && !it.moe)}
                else if(https) studio.startLan(port.toInt(),true) else confirmHttp=true
            }
            Spacer(Modifier.height(3.dp))
        }
    }
    if(confirmHttp) Confirm("用 HTTP 开启？","同一网络上的其他人可能截获密钥和对话内容。仅在你信任的私人网络中使用。",
        "开启 HTTP",{confirmHttp=false}) {
        confirmHttp=false
        studio.startLan(port.toInt(),false)
    }
    if(confirmRotate && status.running) Confirm("重置访问密钥？","重置后旧密钥会立即失效，已配置的客户端需要更新为新密钥，并清除局域网上下文缓存。",
        "重置密钥",{confirmRotate=false}) {
        confirmRotate=false
        reveal=false
        runCatching { studio.rotateLanKey() }.onSuccess {
            Toast.makeText(context,"已生成新的访问密钥",Toast.LENGTH_SHORT).show()
        }.onFailure {
            Toast.makeText(context,"无法重置密钥，请检查存储空间",Toast.LENGTH_SHORT).show()
        }
    }
    if(reveal && status.running) {
        val key=studio.lan.key().orEmpty()
        AlertDialog(onDismissRequest={reveal=false},properties=DialogProperties(securePolicy=SecureFlagPolicy.SecureOn),
            title={Text("访问密钥")},text={Text(key,fontFamily=FontFamily.Monospace)},
            confirmButton={TextButton(onClick={copyValue(context,"访问密钥",key,true);reveal=false}) {Text("复制密钥")}},
            dismissButton={TextButton(onClick={reveal=false}) {Text("关闭")}})
    }
}
