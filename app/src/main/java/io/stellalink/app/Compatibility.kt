package io.stellalink.app

import org.json.JSONArray

/** Numeric codes match gguf.h. The model's tensor mask is independent of its filename. */
internal enum class ChatKind { QWEN, CHATML, LLAMA3, GEMMA, PHI, INST, ZEPHYR, PLAIN, DISTILL, DEEP, QWEN4 }
internal enum class SplitKind { QWEN, LLAMA, GPT, SPM, DEEP, SMOL, QWEN4 }

internal object Formats {
    private val types by lazy {
        Native.formats().lineSequence().filter {it.isNotBlank()}.associate {
            it.substringBefore('=').toInt() to it.substringAfter('=')
        }
    }
    fun label(id:Int)=types[id] ?: "类型 $id"
    fun names(mask:Long):List<String> = types.mapNotNull { (id,name)->
        val bit=if(id==143) 63 else id
        name.takeIf { mask and (1L shl bit)!=0L }
    }
    private val arch=listOf("Qwen3","Qwen3 MoE","DeepSeek V4.1","Qwen2 / 2.5","Qwen2 MoE","Llama",
        "Gemma","Gemma 2","Gemma 3","Phi 3","Qwen3.5","Qwen3.5 MoE","Qwen4","llama.cpp")
    fun family(code:Int)=arch.getOrNull(code)?:"未知架构"
}

internal val Model.qwen4 get()=archCode==12
internal val Model.llamaOnly get()=archCode==13
internal val Model.family get()=Formats.family(if(archCode>=0) archCode else if(deep) 2 else if(moe) 1 else 0)
internal val Model.chatKind get()=ChatKind.entries.getOrNull(chatCode)?:if(deep) ChatKind.DEEP else ChatKind.QWEN
internal val Model.splitKind get()=SplitKind.entries.getOrNull(splitCode)?:if(deep) SplitKind.DEEP else SplitKind.QWEN
internal val Model.thoughtControl get()=chatKind==ChatKind.QWEN || chatKind==ChatKind.DEEP || chatKind==ChatKind.QWEN4
internal val Model.addBos get()=flags>=0 && (flags and 2)!=0
internal val Model.headFormat get()=if(outputCode>=0) outputCode else if(deep || quantId==12) 14 else quantId
internal val Model.denseSupported get()=if(flags>=0) (flags and 1)!=0 else !moe && !deep && quantId in listOf(8,12,13,14)
internal val Model.tensorSummary get()=Formats.names(typeMask).ifEmpty{listOf(quant)}.joinToString(" · ")
internal val Model.templateLabel get()=when(chatKind) {
    ChatKind.QWEN4 -> "Qwen4"
    ChatKind.QWEN -> "Qwen · 可切换思考"
    ChatKind.CHATML -> "ChatML"
    ChatKind.LLAMA3 -> "Llama 3"
    ChatKind.GEMMA -> "Gemma"
    ChatKind.PHI -> "Phi"
    ChatKind.INST -> "[INST]"
    ChatKind.ZEPHYR -> "Zephyr"
    ChatKind.PLAIN -> if(llamaOnly) "llama.cpp · 内置模板" else "通用文本 · 未识别专用模板"
    ChatKind.DISTILL -> "DeepSeek 蒸馏 · 模型自主思考"
    ChatKind.DEEP -> "DeepSeek V4.1"
}
internal val Int.fullGpu get()=this==3 || this==4
internal fun pathLabel(id:Int)=when(id) {
    1 -> "Vulkan 输出层"
    2 -> "ARM 计算图 INT8 输出层"
    3 -> "Vulkan 优先"
    4 -> "Vulkan 优先 · 通用工作组"
    else -> "CPU"
}
internal fun Model.outputBudget(id:Int)=96*MiB+when {
    id==1 && headBytes>0 -> headBytes
    else -> vocab.toLong()*(dim/32)*(if(id==1) 36 else 44)
}
internal fun Model.pathIssue(id:Int):String?=when {
    id==0 -> null
    llamaOnly -> "此模型需要 llama.cpp。"
    qwen4 -> "Qwen4 当前使用 CPU，GPU 尚未完成数值验证。"
    id.fullGpu && moe -> "按需读取专家，与全层常驻不兼容。可选输出层加速。"
    id.fullGpu && !denseSupported && archCode==10 -> "此混合注意力变体的状态维度或量化暂不适用全层计算。"
    id.fullGpu && !denseSupported -> "此模型的量化或注意力布局尚无全层着色器。"
    id==1 && (headBytes<0 || (headBytes==0L && headFormat!=8 && headFormat!=14)) ->
        "Vulkan 输出层暂未适配此 ${Formats.label(headFormat)} 权重。"
    id==2 && headFormat!=8 && headFormat!=14 -> "输出层是 ${Formats.label(headFormat)}，ARM 计算图需要 Q8_0 或 Q6_K。"
    !id.fullGpu && outputBudget(id)>GiB ->
        "此输出层需要超过 1 GiB 的计算缓冲区。"
    else -> null
}
internal fun pathIssue(id:Int,model:Model?,hardware:String):String? {
    model?.pathIssue(id)?.let{return it}
    if(hardware.isBlank()) return null
    return when {
        id==2 && !hardware.contains("TOSA.001000.1") -> "驱动没有提供 ARM TOSA 计算图。"
        id!=0 && !hardware.contains("DotProd") -> "缺少校验所需的 Arm DotProd。"
        (id.fullGpu || id==1) && !hardware.contains("dense=1") -> "需要 Vulkan 1.1 或更高版本。"
        else -> null
    }
}
internal val Config.computeLabel get()=if(engine==InferenceEngine.LLAMA)
    (if(llamaGpu) "Vulkan 全层" else "Arm CPU") else pathLabel(gpu)
internal fun Config.json()=JSONArray(listOf(context,limit,threads,temperature,thinking,cacheMiB,gpu,kvMode.ordinal,dotOnly,gpuKvLimit,engine.ordinal,llamaGpu,gpuMiB))
internal fun JSONArray.profile()=Config(
    getInt(0).coerceAtLeast(0),getInt(1).coerceAtLeast(0),getInt(2).coerceIn(1,cpuCount),
    getDouble(3).toFloat().coerceIn(0f,1.2f),getBoolean(4),getInt(5).coerceAtLeast(-1),
    getInt(6).coerceIn(0,4),KvMode.entries.getOrElse(getInt(7)){KvMode.AUTO},optBoolean(8),optInt(9,0).takeIf{it>=64}?:0,
    InferenceEngine.entries.getOrElse(optInt(10,0)){InferenceEngine.STELLA},optBoolean(11,false),
    optInt(12,0).takeIf{it>=64}?:0
)
internal fun Screen.preferences(model:Model?=loaded):Config=model?.custom ?: config
internal fun Screen.effective(model:Model):Config=preferences(model).forModel(model)
internal fun String.fallbackReason():String?=substringAfter("回退原因 ","").substringBeforeLast(")").takeIf{it.isNotBlank()}
