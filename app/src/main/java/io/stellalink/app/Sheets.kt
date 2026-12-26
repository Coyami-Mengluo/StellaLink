package io.stellalink.app

import androidx.compose.foundation.*
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.*
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

@OptIn(ExperimentalMaterial3Api::class)
@Composable internal fun Sheet(title:String,close:()->Unit,body:@Composable ColumnScope.()->Unit) {
    val sheet=rememberModalBottomSheetState(skipPartiallyExpanded=true)
    ModalBottomSheet(onDismissRequest=close,sheetState=sheet,containerColor=palette.background,dragHandle=null,
        contentWindowInsets={WindowInsets.safeDrawing}) {
        Column(Modifier.fillMaxWidth().padding(start=18.dp,end=18.dp,bottom=16.dp)) {
            Row(Modifier.padding(top=8.dp,bottom=4.dp),verticalAlignment=Alignment.CenterVertically) {
                Text(title,Modifier.weight(1f),fontSize=21.sp,fontWeight=FontWeight.SemiBold,color=palette.onSurface)
                Tool(Mark.X,"关闭",onClick=close)
            }
            body()
        }
    }
}

@Composable internal fun History(state:Screen,studio:Studio,close:()->Unit) {
    var remove by remember {mutableStateOf<Conversation?>(null)}
    val format=remember {SimpleDateFormat("M月d日  HH:mm",Locale.CHINA)}
    Sheet("历史对话",close) {
        if(state.history.isEmpty()) Hint("生成回复后，对话会保存在这里。",Modifier.padding(vertical=28.dp))
        LazyColumn(modifier=Modifier.weight(1f,fill=false),verticalArrangement=Arrangement.spacedBy(10.dp)) {
            items(state.history,key={it.id}) { item ->
                val name=state.catalog.find{it.uri==item.model}?.title ?: "模型已移除"
                Row(Modifier.fillMaxWidth().clip(RoundedCornerShape(16.dp)).background(palette.surface)
                    .clickable {close();studio.restore(item)}.padding(start=15.dp,end=4.dp,top=10.dp,bottom=10.dp),
                    verticalAlignment=Alignment.CenterVertically) {
                    Column(Modifier.weight(1f),verticalArrangement=Arrangement.spacedBy(5.dp)) {
                        Text(item.title,fontSize=16.sp,color=palette.onSurface,maxLines=1,overflow=TextOverflow.Ellipsis)
                        Hint("$name  ·  ${format.format(Date(item.time))}")
                    }
                    Tool(Mark.Delete,"删除对话",tint=palette.onSurfaceVariant){remove=item}
                }
            }
        }
    }
    remove?.let { item ->
        Confirm("删除对话？","将从本机删除“${item.title}”，此操作无法撤销。","删除",{remove=null}){
            remove=null
            studio.delete(item)
        }
    }
}

@Composable private fun NumberChoice(label:String,unit:String,text:String,items:List<Pair<String,Int>>,
                                     error:String?,change:(String)->Unit) {
    Column(verticalArrangement=Arrangement.spacedBy(3.dp)) {
        OutlinedTextField(value=if(text=="-1") "" else text,
            onValueChange={v->if(v.length<=10 && v.all {it in '0'..'9'}) change(v)},
            label={Text(label)},suffix={Text(unit)},placeholder={if(text=="-1") Text("自动分配")},
            isError=error!=null,singleLine=true,shape=RoundedCornerShape(14.dp),modifier=Modifier.fillMaxWidth(),
            keyboardOptions=KeyboardOptions(keyboardType=KeyboardType.Number,imeAction=ImeAction.Done))
        if(error!=null) Hint(error,color=palette.error)
        Row(Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()),
            horizontalArrangement=Arrangement.spacedBy(7.dp)) {
            for((name,value) in items) {
                FilterChip(selected=text.toIntOrNull()==value,onClick={change(value.toString())},
                    label={Text(name,fontSize=13.sp)},colors=FilterChipDefaults.filterChipColors(
                        selectedContainerColor=palette.primaryContainer,selectedLabelColor=palette.primary,
                        labelColor=palette.onSurfaceVariant))
            }
        }
    }
}

@Composable internal fun Preferences(state:Screen,studio:Studio,model:Model?=state.loaded,close:()->Unit) {
    val defaults=state.preferences(model)
    val initial=model?.let{defaults.forModel(it)} ?: defaults
    var engine by rememberSaveable {mutableStateOf(initial.engine)}
    var llamaGpu by rememberSaveable {mutableStateOf(defaults.llamaGpu && BuildConfig.LLAMA_VULKAN)}
    val llama=engine==InferenceEngine.LLAMA
    var context by rememberSaveable {mutableStateOf(defaults.context.toString())}
    var gpuLimit by rememberSaveable {mutableStateOf(defaults.gpuKvLimit.toString())}
    var gpuMemory by rememberSaveable {mutableStateOf(defaults.gpuMiB.toString())}
    var output by rememberSaveable {mutableStateOf(defaults.limit.toString())}
    var cache by rememberSaveable {mutableStateOf(defaults.cacheMiB.toString())}
    var cpu by rememberSaveable {mutableStateOf(defaults.threads.toString())}
    var kv by rememberSaveable {mutableStateOf(defaults.kvMode)}
    var gpu by rememberSaveable {mutableIntStateOf(if(initial.engine==InferenceEngine.LLAMA) defaults.gpu else initial.gpu)}
    var dotOnly by rememberSaveable {mutableStateOf(defaults.dotOnly)}
    var temp by rememberSaveable {mutableFloatStateOf(defaults.temperature)}
    var think by rememberSaveable {mutableStateOf(initial.thinking)}
    val tokens=context.toIntOrNull()
    val count=output.toIntOrNull()
    val threads=cpu.toIntOrNull()
    val mib=cache.toIntOrNull()
    val contextError=if(tokens==0 || (tokens!=null && tokens>=64)) null else "输入至少 64，或填 0 使用模型上限"
    val gpuSlots=gpuLimit.toIntOrNull()
    val gpuMib=gpuMemory.toIntOrNull()
    val gpuMemoryError=if(!gpu.fullGpu || gpuMib==0 || (gpuMib!=null && gpuMib>=64)) null else "填 0 自动分配，或输入至少 64 MiB"
    val gpuError=if(!gpu.fullGpu || gpuSlots==0 || (gpuSlots!=null && gpuSlots>=64)) null else "填 0 自动分配，或输入至少 64 个位置"
    val outputError=if(count==null || count<0) "请输入 0 或正整数" else null
    val cpuError=if(threads==null || threads !in 1..cpuCount) "这台设备可选 1 到 $cpuCount 个线程" else null
    val cacheError=if(mib==null || mib< -1) "请输入 MiB 数值，或选择自动" else null
    val valid=contextError==null && outputError==null && cpuError==null &&
        (llama || (gpuError==null && gpuMemoryError==null && cacheError==null))
    val c=Config(tokens?:8192,count?:0,threads?:1,temp,think,mib?:defaults.cacheMiB,gpu,kv,dotOnly,
        gpuSlots?.takeIf{it>=64}?:0,engine,llamaGpu,gpuMib?.takeIf{it>=64}?:0)
    Sheet(if(model==null) "默认推理设置" else "推理设置",close) {
        Column(Modifier.weight(1f,fill=false).verticalScroll(rememberScrollState()).padding(bottom=12.dp),
            verticalArrangement=Arrangement.spacedBy(14.dp)) {
            if(model==null) Hint("此设置用于没有单独配置的模型。可在本地模型列表中逐个调整。")
            else {
                Column(verticalArrangement=Arrangement.spacedBy(3.dp)) {
                    Heading(model.title)
                    Hint("仅对此模型生效  ·  "+model.templateLabel+"  ·  上限 "+model.maxContext+" token")
                }
            }
            Column(verticalArrangement=Arrangement.spacedBy(4.dp)) {
                Heading("推理引擎")
                Row(horizontalArrangement=Arrangement.spacedBy(8.dp)) {
                    for(item in InferenceEngine.entries) FilterChip(
                        selected=engine==item,onClick={engine=item},
                        enabled=item==InferenceEngine.LLAMA || model?.llamaOnly!=true,
                        label={Text(item.label)}
                    )
                }
                Hint(when {
                    model?.llamaOnly==true -> "当前模型由内置 llama.cpp 识别，仅支持本机运行。"
                    llama -> "内置 llama.cpp 1.2.0，KV 使用内存。分层协同请选 StellaLink。"
                    else -> "可选 GPU 加速和存储辅助 KV，支持与 Windows 分层协同。"
                })
            }
            if(llama) Column(verticalArrangement=Arrangement.spacedBy(4.dp)) {
                Heading("计算路径")
                Row(horizontalArrangement=Arrangement.spacedBy(8.dp)) {
                    FilterChip(!llamaGpu,{llamaGpu=false},label={Text("Arm CPU")})
                    if(BuildConfig.LLAMA_VULKAN)
                        FilterChip(llamaGpu,{llamaGpu=true},label={Text("Vulkan 全层 · 实验")})
                }
                Hint(if(llamaGpu) "加载时对照 CPU 校验，首次编译可能较慢。内存不足或校验失败时使用 CPU。"
                    else "自动选择 Arm 指令集，权重从本地文件映射。")
            }
            Row(verticalAlignment=Alignment.CenterVertically) {
                val canThink=model?.thoughtControl!=false
                Column(Modifier.weight(1f).padding(end=12.dp)) {
                    Text("思考模式",fontSize=15.sp,color=palette.onSurface)
                    Hint(when {
                        model?.chatKind==ChatKind.DISTILL -> "由模型自行决定是否思考。若生成思考标签，应用会自动折叠。"
                        !canThink -> "当前对话模板没有原生思考开关。若生成思考标签，应用会自动折叠。"
                        model?.deep==true -> "使用 DeepSeek 思考模板，可能显著延长等待时间。"
                        else -> "思考过程也占输出额度。局域网请求使用直接回答模式。"
                    })
                }
                Switch(checked=think && canThink,enabled=canThink,onCheckedChange={think=it})
            }
            if(!llama) Column(verticalArrangement=Arrangement.spacedBy(6.dp)) {
                Heading("计算路径")
                for(id in listOf(0,3,1,2)) {
                    val reason=pathIssue(id,model,state.hardware)
                    val supported=reason==null
                    val selected=gpu==id || (id==3 && gpu==4)
                    Row(Modifier.fillMaxWidth().clip(RoundedCornerShape(12.dp))
                        .background(if(selected && supported) palette.primary.copy(alpha=.075f) else palette.surface)
                        .clickable(enabled=supported){gpu=id}.heightIn(min=48.dp).padding(end=12.dp),
                        verticalAlignment=Alignment.CenterVertically) {
                        RadioButton(selected=selected,enabled=supported,onClick={gpu=id})
                        Column(Modifier.weight(1f).padding(vertical=7.dp)) {
                            Text(pathLabel(id)+(if(id==0) "  ·  默认" else "  ·  实验"),
                                color=if(supported) palette.onSurface else palette.onSurfaceVariant,
                                fontSize=15.sp,lineHeight=20.sp)
                            if(reason!=null) Hint(reason)
                        }
                    }
                    if(id==3 && selected && supported) Column(Modifier.padding(start=12.dp,end=8.dp)) {
                        Row(Modifier.horizontalScroll(rememberScrollState()),horizontalArrangement=Arrangement.spacedBy(8.dp)) {
                            FilterChip(gpu==3,{gpu=3},label={Text("自动选择")})
                            FilterChip(gpu==4,{gpu=4},label={Text("通用工作组")})
                        }
                        Hint(if(gpu==4) "不要求硬件提供 16 路子组。加载时会校验 GPU 结果。"
                            else "根据驱动选择 16 路子组或通用工作组。超出 GPU 缓存预算后，转到 CPU 继续。")
                    }
                }
                if(gpu==1 || gpu==2) Hint("仅词表输出层使用 GPU，其余层使用 CPU。会额外占用内存，速度可能降低。")
                if(model!=null && model.uri==state.loaded?.uri) Hint("当前执行  ·  "+state.backend)
                if(model?.deep==true) Hint("DeepSeek 按层从存储读取。跟随默认时使用 CPU 和直接回答，可在此单独开启加速和思考。")
                if(model!=null) Hint(model.family+"  ·  张量格式  "+model.tensorSummary)
            }
            NumberChoice("上下文长度","token",context,listOf("模型上限" to 0,"4K" to 4096,
                "8K" to 8192,"32K" to 32768,"128K" to 131072),contextError){context=it}
            NumberChoice("单次输出上限","token",output,listOf("不限" to 0,"256" to 256,
                "1K" to 1024,"4K" to 4096,"16K" to 16384),outputError){output=it}
            Hint("输出填 0 可持续生成，直至模型结束、用完剩余上下文或手动停止。输入和输出共用上下文。")
            if(!llama) Column {
                Heading("KV 缓存")
                Row(Modifier.horizontalScroll(rememberScrollState()),horizontalArrangement=Arrangement.spacedBy(8.dp)) {
                    for(mode in KvMode.entries) FilterChip(kv==mode,{kv=mode},
                        enabled=model?.qwen4!=true || model.qwen4StorageReady || mode==KvMode.RAM,label={Text(mode.label)})
                }
                Hint(if(model?.qwen4==true && !model.qwen4StorageReady) "Qwen4 索引待更新，当前不能加载；请等待检查或重新导入原文件。"
                else if(model?.qwen4==true) when(kv) {
                    KvMode.AUTO -> "Qwen4 会在完整 KV 放不进内存时使用存储。权重始终从原文件按需读取。"
                    KvMode.RAM -> "Qwen4 的 K/V 与 QSA 索引使用内存；超出预算时请缩短上下文或选择内存 + 存储。"
                    KvMode.STORAGE -> "Qwen4 的 K/V 和压缩 QSA 索引写入会话私有临时文件，固定状态和读写工作区仍在内存。可能更慢；释放模型后回收。"
                } else when(kv) {
                    KvMode.AUTO -> "内存放不下完整 KV 缓存时，使用手机存储。"
                    KvMode.RAM -> "KV 缓存只用内存。超出预算时需要缩短上下文。"
                    KvMode.STORAGE -> "用手机存储保存 KV，保留计算工作区在内存。长文本会增加读写和耗时，释放模型后回收空间。"
                })
            }
            if(!llama && gpu.fullGpu) {
                NumberChoice("GPU 共享内存预算","MiB",gpuMemory,listOf("自动" to 0,"512" to 512,"1 GiB" to 1024,
                    "2 GiB" to 2048,"4 GiB" to 4096),gpuMemoryError){gpuMemory=it}
                Hint("手机 GPU 和 CPU 共用内存。优先让 GPU 运行完整模型，放不下时，常规注意力模型可由 CPU 接手后面的层，按需读取权重。")
                NumberChoice("GPU KV 缓存上限","token",gpuLimit,listOf("自动" to 0,"1K" to 1024,"4K" to 4096,
                    "8K" to 8192,"32K" to 32768),gpuError){gpuLimit=it}
                Hint("填 0 按可用内存分配。到达上限后会保留已有上下文，由 CPU 继续生成。"+
                    if(kv==KvMode.RAM) "转移后的 KV 只用内存。" else "选择内存 + 存储可在转移时使用临时文件。")
            }
            NumberChoice("CPU 线程","核",cpu,(listOf(2,4,6,8,cpuCount).distinct().filter{it<=cpuCount})
                .map{it.toString() to it},cpuError){cpu=it}
            if(!llama && state.hardware.contains("I8MM")) Column {
                Heading("CPU 输入加速")
                Row(horizontalArrangement=Arrangement.spacedBy(8.dp)) {
                    FilterChip(!dotOnly,{dotOnly=false},label={Text("自动 · I8MM")})
                    FilterChip(dotOnly,{dotOnly=true},label={Text("仅 DotProd")})
                }
                Hint("自动模式用 I8MM 成批处理输入，逐词生成使用 DotProd。")
            }
            if(!llama && (model==null || model.moe)) {
                NumberChoice("MoE 专家内存缓存上限","MiB",cache,listOf("自动" to -1,"关闭" to 0,
                    "2 GiB" to 2048,"4 GiB" to 4096,"8 GiB" to 8192),cacheError){cache=it}
                Hint("专家权重从原文件按需读取。自动模式使用剩余内存预算，手动上限超过可用内存时会调低。")
            }
            Column {
                Text("采样温度  ·  ${decimal(temp.toDouble(),2)}",fontSize=15.sp,color=palette.onSurface)
                Slider(value=temp,onValueChange={temp=it},steps=23,valueRange=0f..1.2f)
                Hint("设为 0 时每步都选择概率最高的词。")
            }
            if(model!=null && model.uri==state.loaded?.uri) Hint("切换引擎、上下文、缓存、线程或计算路径会重新加载模型，保留当前对话。")
        }
        if(model!=null && valid) {
            val proposed=model.copy(custom=c)
            val effective=c.forModel(proposed)
            val active=state.allocation?.takeIf{model.uri==state.loaded?.uri}
            val memory=if(active==null) state.memory else state.memory.copy(
                available=maxOf(state.memory.available,active.budget+maxOf(state.memory.threshold*2,state.memory.total/9,896*MiB)))
            val plan=if(c==defaults && active!=null && !model.deep) active else proposed.allocation(c,memory)
            HorizontalDivider(color=palette.outlineVariant)
            val summary="生效 ${effective.context} token  ·  预计内存 ${gib(plan.needed)}"+
                (if(plan.storageBytes>0) "  ·  存储最多 ${gib(plan.storageBytes)}" else "")
            Hint(summary,Modifier.padding(top=9.dp),if(plan.fits) palette.primary else palette.error)
            if(effective.llamaGpu && plan.fits && plan.gpuContext==0)
                Hint("整模和缓存超出共享内存预算。此设置下将使用 CPU。")
            if(effective.gpu.fullGpu && plan.fits) Hint(when {
                plan.gpuContext==0 -> "当前内存或缓存设置下将使用 CPU"
                plan.gpuBytes>0 -> "GPU 预算 ${capacity(plan.gpuBytes)}，加载后显示分层结果。"
                plan.gpuContext<effective.context -> "GPU 预计保留 ${plan.gpuContext} 个位置，超出后转到 CPU"
                else -> "GPU 按需分配 KV，最多 ${plan.gpuContext} 个位置"
            })
            if(!llama && model.moe) Hint("专家缓存预算 ${plan.cacheMiB} MiB  ·  加载时按可用内存调整")
            if(plan.issue!=null) Hint(plan.issue,color=palette.error)
            else if(!plan.storageFits) Hint("存储空间不足，请减小上下文。",color=palette.error)
            else if(!plan.fits) Hint(if(llama) "llama.cpp 内存不足，请缩短上下文。" else "超出预计内存预算，请选择存储辅助或减小上下文。",color=palette.error)
        }
        Row(verticalAlignment=Alignment.CenterVertically,horizontalArrangement=Arrangement.spacedBy(16.dp),
            modifier=Modifier.padding(top=6.dp)) {
            if(model!=null) TextButton(enabled=!state.busy,onClick={studio.profile(model,null);close()}) {Text("跟随默认")}
            else TextButton(onClick={
                val reset=Config()
                engine=reset.engine
                llamaGpu=reset.llamaGpu
                context=reset.context.toString();output=reset.limit.toString()
                cpu=reset.threads.toString();cache=reset.cacheMiB.toString()
                gpu=reset.gpu;gpuLimit=reset.gpuKvLimit.toString();temp=reset.temperature;think=reset.thinking;kv=reset.kvMode;dotOnly=reset.dotOnly
                gpuMemory=reset.gpuMiB.toString()
            }) {Text("恢复默认")}
            StarButton("应用设置",Modifier.weight(1f),enabled=valid && !state.busy) {
                if(model==null) studio.settings(c) else studio.profile(model,c)
                close()
            }
        }
    }
}
