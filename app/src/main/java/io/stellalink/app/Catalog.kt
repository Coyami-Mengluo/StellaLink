package io.stellalink.app

import android.os.Build
import androidx.compose.foundation.*
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp

@Composable internal fun Confirm(title:String,body:String,verb:String,cancel:()->Unit,confirm:()->Unit) {
    AlertDialog(onDismissRequest=cancel,title={ Text(title,fontSize=20.sp,fontWeight=FontWeight.SemiBold) },
        text={ Text(body,lineHeight=23.sp) },confirmButton={TextButton(onClick=confirm){Text(verb,color=palette.error)}},
        dismissButton={TextButton(onClick=cancel){Text("取消")}}, containerColor=palette.surface)
}

@Composable internal fun Catalog(state:Screen,studio:Studio,pick:()->Unit) {
    var editing by rememberSaveable {mutableStateOf<String?>(null)}
    state.catalog.firstOrNull{it.uri==editing}?.let {target->
        Preferences(state,studio,target){editing=null}
    }
    var removal by remember {mutableStateOf<Model?>(null)}
    LazyColumn(Modifier.fillMaxSize(),verticalArrangement=Arrangement.spacedBy(14.dp),
        contentPadding=PaddingValues(start=16.dp,end=16.dp,top=8.dp,bottom=20.dp)) {
        item {
            StarButton(if(state.stage==Stage.CHECKING)"正在检查…" else "导入 GGUF 文件",
                Modifier.fillMaxWidth(),enabled=!state.busy,icon=Mark.Plus,onClick=pick)
            Hint("右上角调整默认设置。模型卡片上的推理设置只对该模型生效。",Modifier.padding(start=4.dp,top=10.dp))
        }
        if(state.catalog.isEmpty()) item {
            Panel {
                Heading("选择本地模型")
                Hint("可导入 Qwen2 / 2.5、Qwen3 / 3.5、Llama、Gemma、Phi 3 等文本模型和指定的 DeepSeek 1214。不同变体以索引检查为准。")
                Hint("移动或重命名原文件后需要重新导入。所有对话均在手机上生成。")
            }
        }
        items(state.catalog,key={it.uri}) { model ->
            val loaded=state.loaded?.uri==model.uri
            val loading=state.loading?.uri==model.uri
            val plan=(if(loaded) state.allocation else null) ?: model.allocation(state.preferences(model),state.memory)
            Panel {
                Row(verticalAlignment=Alignment.CenterVertically, horizontalArrangement=Arrangement.spacedBy(8.dp)) {
                    Column(Modifier.weight(1f),verticalArrangement=Arrangement.spacedBy(5.dp)) {
                        Heading(model.title)
                        Hint("${capacity(model.size)}  ·  ${model.quant}  ·  ${model.layers} 层")
                    }
                    if(loaded || loading) {
                        Dot(if(loaded) palette.secondary else palette.primary)
                        Hint(if(loaded) "已加载" else "加载中",color=if(loaded) palette.secondary else palette.primary)
                    }
                    Tool(Mark.Delete,"从列表移除 ${model.title}",!state.busy,palette.onSurfaceVariant) {removal=model}
                }
                HorizontalDivider(color=palette.outlineVariant)
                val effective=state.effective(model)
                Row(verticalAlignment=Alignment.CenterVertically,horizontalArrangement=Arrangement.spacedBy(6.dp)) {
                    Column(Modifier.weight(1f)) {
                        val source=when {
                            model.custom!=null -> "单独设置"
                            model.deep && (state.config.gpu!=0 || state.config.thinking ||
                                state.config.engine!=InferenceEngine.STELLA) -> "保守默认"
                            else -> "跟随默认"
                        }
                        Hint(model.family+"  ·  "+source)
                        Hint(effective.engine.label+"  ·  "+effective.computeLabel+if(model.thoughtControl) {
                            if(effective.thinking) "  ·  思考开" else "  ·  思考关"
                        } else "")
                    }
                    FilledTonalButton(onClick={editing=model.uri},enabled=!state.busy,
                        contentPadding=PaddingValues(horizontal=13.dp,vertical=9.dp),
                        modifier=Modifier.semantics{contentDescription="${model.title} 的推理设置"}) {
                        Symbol(Mark.Tune,if(state.busy) palette.onSurfaceVariant else palette.onSecondaryContainer,18.dp)
                        Spacer(Modifier.width(6.dp))
                        Text("推理设置",fontSize=14.sp)
                    }
                }
                if(model.moe) {
                    Row(horizontalArrangement=Arrangement.spacedBy(6.dp),verticalAlignment=Alignment.CenterVertically) {
                        Tag("MoE")
                        Hint("每层从 ${model.experts} 个专家中激活 ${model.top} 个")
                    }
                    if(model.deep) Hint("实验版  ·  纯文本  ·  按层读取权重，生成速度较慢。")
                    if(effective.engine==InferenceEngine.STELLA)
                        Hint((if(model.deep) "单文件" else "常用权重 ${gib(model.shared)}")+
                        "  ·  缓存上限 ${if(loaded) state.activeCache else plan.cacheMiB} MiB")
                } else if(effective.engine==InferenceEngine.STELLA)
                    Hint(if(plan.streaming) "稠密模型  ·  按层读取权重" else "稠密模型  ·  按文件映射读取权重")
                Hint("上下文 ${effective.context} token  ·  "+
                    if(plan.storageBytes>0) "KV 存储最多 ${gib(plan.storageBytes)}" else "KV 使用内存")
                Row(Modifier.fillMaxWidth(),verticalAlignment=Alignment.CenterVertically,
                    horizontalArrangement=Arrangement.spacedBy(10.dp)) {
                    if(loaded) {
                        OutlinedButton(onClick=studio::unload,enabled=!state.busy,modifier=Modifier.weight(1f)) {Text("释放模型")}
                        StarButton("去对话",Modifier.weight(1f)){studio.navigate(Page.CHAT)}
                    } else {
                        val canLoad=state.loaded!=null || plan.fits
                        Hint(plan.issue ?: if(canLoad)"预计占用约 ${gib(plan.needed)}" else if(!plan.storageFits) "存储不足，请调低上下文"
                            else "内存紧张，至少需要 ${gib(plan.base)}",
                            modifier=Modifier.weight(1f),color=if(canLoad) palette.onSurfaceVariant else palette.error)
                        StarButton(if(loading)"加载中" else if(state.loaded!=null) "切换" else "加载",
                            Modifier.widthIn(min=100.dp),enabled=!state.busy) {studio.load(model)}
                    }
                }
            }
        }
        if(state.catalog.isNotEmpty()) item {
            Hint("预计占用包含权重、当前上下文的 KV 缓存、专家缓存和临时空间。加载时会根据可用内存调整。",Modifier.padding(horizontal=4.dp))
        }
    }
    removal?.let { model ->
        Confirm("从模型库移除？","${model.file}\n\n手机上的原文件和已有对话都会保留。","移除",{removal=null}){
            removal=null;studio.remove(model)
        }
    }
}

@Composable private fun Tag(text:String) {
    Text(text,Modifier.background(palette.primaryContainer,RoundedCornerShape(7.dp)).padding(horizontal=8.dp,vertical=3.dp),
        color=palette.primary,fontSize=12.sp,fontWeight=FontWeight.Medium)
}

@Composable private fun Fact(label:String,value:String) {
    Row(Modifier.fillMaxWidth(),verticalAlignment=Alignment.Top,horizontalArrangement=Arrangement.spacedBy(12.dp)) {
        Hint(label,Modifier.weight(.43f))
        Text(value,Modifier.weight(.57f),color=palette.onSurface,fontSize=14.sp,lineHeight=21.sp)
    }
}

@Composable internal fun DeviceScreen(state:Screen,studio:Studio,side:Boolean=false,updateEntry:@Composable ()->Unit={}) {
    val m=state.memory
    val model=state.loaded
    val last=state.metrics
    val hw=remember(state.hardware){state.hardware.lines().associate {it.substringBefore(": ") to it.substringAfter(": ")}}
    Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(16.dp,8.dp,16.dp,20.dp),
        verticalArrangement=Arrangement.spacedBy(14.dp)) {
        if(side) Heading("运行概况",Modifier.padding(4.dp))
        if(!side) {
            LanPanel(state,studio)
            updateEntry()
        }
        Panel {
            Row(verticalAlignment=Alignment.CenterVertically,horizontalArrangement=Arrangement.spacedBy(8.dp)) {
                Dot(if(m.heat<2) palette.secondary else palette.error)
                Heading(deviceName,Modifier.weight(1f))
            }
            Hint("$socName  ·  Android ${Build.VERSION.RELEASE}  ·  ${m.heatLabel}")
            Column(verticalArrangement=Arrangement.spacedBy(9.dp)) {
                Text("${gib(m.available)} 可用 / ${gib(m.total)}",fontSize=15.sp,fontWeight=FontWeight.Medium)
                LinearProgressIndicator(progress={ (m.available.toFloat()/m.total.coerceAtLeast(1)).coerceIn(0f,1f) },
                    modifier=Modifier.fillMaxWidth().height(6.dp),color=palette.primary,trackColor=palette.surfaceVariant)
                Hint("系统可用内存  ·  新加载预算 ${gib(m.usable)}")
            }
            Fact("可用存储",capacity(m.storage))
        }
        Panel {
            Heading("当前运行")
            Fact("模型",model?.title ?: state.loading?.title ?: "未加载")
            if(model!=null) {
                val config=state.effective(model)
                Fact("推理引擎",config.engine.label)
                Fact("选择路径",config.computeLabel)
                Fact("执行路径",state.backend)
                Fact("上下文","${config.context} token")
                Fact("单次输出",if(config.limit==0) "按剩余上下文" else "最多 ${config.limit} token")
                Fact("CPU 线程",config.threads.toString())
                val storage=(state.allocation?.storageBytes ?: 0L)>0
                val gpu=state.backend.startsWith("Vulkan · 全层")
                Fact("KV 位置",when {
                    config.engine==InferenceEngine.LLAMA && state.backend.startsWith("Vulkan") -> "GPU 共享内存"
                    state.backend.startsWith("Vulkan") && state.backend.contains("+ CPU") ->
                        if(storage) "GPU 共享内存 + CPU 存储辅助" else "GPU 与 CPU 共享内存"
                    gpu && storage -> "GPU 按需扩容，超出预算转存储"
                    gpu -> "GPU 按需扩容"
                    storage -> "内存 + 存储"
                    else -> "内存"
                })
                if(config.gpu.fullGpu) {
                    Fact("GPU 共享内存预算",if(config.gpuMiB==0) "自动" else "${config.gpuMiB} MiB")
                    Fact("GPU KV 设置",if(config.gpuKvLimit==0) "自动" else "${config.gpuKvLimit} token")
                }
                Fact("KV 缓存上限","${model.perToken*config.context/MiB} MiB")
                if(model.moe && config.engine==InferenceEngine.STELLA) Fact("专家缓存上限","${state.activeCache} MiB")
            }
            if(state.streaming || state.stage==Stage.LAN) {
                Fact("输入","${state.processed} / ${state.prompt}")
                if(state.layer>0) Fact("计算进度","第 ${state.layer} / 40 层")
                Fact("输出","${state.generated} token")
                if(state.speed>0) Fact("生成速度",generationRate(state.speed))
            }
        }
        if(last!=null && !state.streaming) Panel {
            Heading("上次生成")
            Fact("输入 / 复用","${last.prompt} / ${last.reused} token")
            Fact("输出","${last.generated} token")
            if(last.kvStorageBytes>0) Fact("结束时 KV 临时文件",capacity(last.kvStorageBytes))
            Fact("首个 token","${decimal(last.ttft/1000,2)} 秒")
            if(last.speed>0) {
                Fact("生成速度",generationRate(last.speed))
                Fact("单步延迟 P95","${decimal(last.p95)} ms")
            }
            if(last.gpuCalls>0) Fact(when {
                state.backend.contains("llama.cpp") -> "GPU 计算批次"
                state.loaded?.let{state.effective(it).gpu.fullGpu}==true -> "Vulkan 提交"
                else -> "GPU 输出层"
            },
                "${last.gpuCalls} 次")
            if(last.calls>0) {
                Fact("专家缓存命中","${decimal(100.0*last.hits/last.calls)}%")
                Fact("缓存用量","${last.cached/MiB} MiB")
                Fact("专家请求读取",capacity(last.read))
                Hint("统计应用请求的字节数。系统文件缓存可能减少实际闪存读取。")
            }
        }
        if(!side) {
            Panel {
                Heading(if(state.probing)"正在检测硬件…" else "硬件能力")
                Fact("CPU",hw["CPU"]?:"—")
                Fact("GPU",hw["GPU"]?:"—")
                hw["Compute"]?.substringAfter("subgroup=","")?.substringBefore(" ")?.toIntOrNull()?.let { lanes ->
                    Fact("默认子组","$lanes 路 · 支持通用工作组")
                }
                Fact("ARM 计算图",when{
                    hw["Graph"]?.contains("TOSA.001000.1")==true -> "TOSA INT8 接口可用"
                    hw["NX"]?.contains("tensors=1, data graph=1")==true -> "已检测到张量和计算图扩展"
                    else->"未检测到完整扩展"
                })
                Fact("NNAPI",hw["NNAPI"]?:"—")
                Hint(if(hw["NNAPI"]=="nnapi-reference (CPU)")
                    "NNAPI 只提供 CPU 参考驱动，独立 NPU 未启用。Vulkan 计算图的硬件分配由 GPU 驱动决定。"
                    else "硬件检测展示系统可见的接口。实际推理设备见上方执行路径。")
            }
            Panel {
                Heading("StellaLink  ·  星之连结")
                Hint("v${BuildConfig.VERSION_NAME}  ·  arm64  ·  Apache 2.0")
                Hint("搜索、下载和检查更新时联网。生成回复只用本机算力。")
                Hint("对话仅保存在应用本地，清除应用数据将删除记录。模型原文件由你管理。")
            }
        }
    }
}
