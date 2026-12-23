package io.stellalink.app

import androidx.annotation.Keep
import java.io.ByteArrayOutputStream
import java.util.regex.Pattern

@Keep
fun interface TokenSink {
    fun onBytes(bytes: ByteArray, processed: Int, prompt: Int, generated: Int, speed: Double, layer: Int): Boolean
}

/** The model owner serializes all calls except stop(), which is safe from the UI thread. */
@Keep
internal object Native {
    init { System.loadLibrary("stellalink") }

    external fun devices(): String
    external fun inspect(fd: Int): LongArray
    external fun preview(header: ByteArray, size: Long): LongArray
    external fun formats(): String
    external fun open(fd: Int, context: Int, threads: Int, cacheMiB: Int, budget: Long, gpu: Int,
                      scratch:Int = -1,streamWeights:Boolean = false,dotOnly:Boolean = false,gpuContext:Int=0): Long
    external fun backend(id: Long): String
    external fun generate(id: Long, text: ByteArray, cuts: IntArray, limit: Int, temperature: Float,
                          seed: Int, topP: Float = 0.9f, target: TokenSink): DoubleArray
    external fun stop(id: Long)
    external fun reset(id: Long)
    external fun close(id: Long)
}

internal data class Prompt(val bytes: ByteArray, val boundaries: IntArray)

/** Qwen chat controls are out of band. A user's literal <|im_end|> stays ordinary text. */
internal object ChatTemplate {
    private const val MAX_BYTES=16*1024*1024
    private class Cuts {
        private var a=IntArray(256)
        private var n=0
        fun add(pos:Int) {
            require(n<(4 shl 20)) {"文字分段过多，请缩短输入"}
            if(n==a.size) a=a.copyOf(n*2)
            a[n++]=pos
        }
        fun toIntArray()=a.copyOf(n)
    }
    private val regex = Pattern.compile(
        """(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""
    )

    private val llamaRegex=Pattern.compile(
        """(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"""
    )
    private val gptRegex=Pattern.compile(
        """'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
    )
    private val smolRegex=Pattern.compile(
        """\p{N}|'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
    )
    fun encode(turns:List<Turn>,thinking:Boolean,deep:Boolean=false,system:String=""):Prompt =
        format(turns,thinking,system,if(deep) ChatKind.DEEP else ChatKind.QWEN,SplitKind.QWEN,false)

    fun forModel(model:Model,turns:List<Turn>,thinking:Boolean,system:String=""):Prompt =
        format(turns,thinking && model.thoughtControl,system,model.chatKind,model.splitKind,model.addBos)

    private fun format(turns:List<Turn>,thinking:Boolean,system:String,kind:ChatKind,split:SplitKind,bos:Boolean):Prompt {
        require(turns.isNotEmpty() && turns.last().user) {"请输入问题"}
        if(kind==ChatKind.DEEP) return deepPrompt(turns,system,thinking)
        val data=ByteArrayOutputStream()
        val cuts=Cuts()
        val pattern=when(split) {
            SplitKind.GPT -> gptRegex
            SplitKind.SMOL -> smolRegex
            SplitKind.LLAMA -> llamaRegex
            else -> regex
        }
        fun emit(text:String) {
            if(text.isEmpty()) return
            val raw=text.toByteArray(Charsets.UTF_8)
            require(data.size()+raw.size<=MAX_BYTES) {"对话文本超过 16 MiB，请新建对话"}
            data.write(raw)
            cuts.add(data.size())
        }
        fun part(text:String) {
            require(text.length<=MAX_BYTES) {"对话文本超过 16 MiB，请新建对话"}
            if(split==SplitKind.SPM) return emit(text)
            val m=pattern.matcher(text)
            var start=0
            while(m.find()) {
                if(m.start()>start) emit(text.substring(start,m.start()))
                emit(m.group())
                start=m.end()
            }
            if(start<text.length) emit(text.substring(start))
        }
        fun emptyThought() {
            cuts.add(-3);part("\n\n")
            cuts.add(-4);part("\n\n")
        }
        fun header(role:String) {
            cuts.add(-1)
            part(role)
            if(kind==ChatKind.LLAMA3) {
                cuts.add(-2);part("\n\n")
            } else part("\n")
        }
        fun message(role:String,content:String) {
            when(kind) {
                ChatKind.QWEN,ChatKind.CHATML -> {
                    header(role)
                    if(role=="assistant" && kind==ChatKind.QWEN) emptyThought()
                    part(content)
                    cuts.add(-2);part("\n")
                }
                ChatKind.LLAMA3 -> {header(role);part(content.trim());cuts.add(-3)}
                ChatKind.PHI -> {
                    cuts.add(when(role) {"user" -> -1;"assistant" -> -2;else -> -3})
                    part("\n"+content)
                    cuts.add(-4);part("\n")
                }
                ChatKind.GEMMA -> {
                    cuts.add(-1)
                    part((if(role=="user") "user\n" else "model\n")+content.trim())
                    cuts.add(-2);part("\n")
                }
                ChatKind.ZEPHYR -> {
                    part("<|"+role+"|>\n"+content);cuts.add(-6);part("\n")
                }
                ChatKind.DISTILL -> {
                    if(role=="user") cuts.add(-1) else if(role=="assistant") cuts.add(-2)
                    part(content)
                    if(role=="assistant") cuts.add(-6)
                }
                ChatKind.INST -> {
                    if(role=="user") part("[INST] "+content.trim()+" [/INST]")
                    else {part(" "+content.trim());cuts.add(-6);if(bos) cuts.add(-5)}
                }
                ChatKind.PLAIN -> part(role+"\n"+content+"\n")
                ChatKind.DEEP -> error("DeepSeek 使用专用模板")
            }
        }
        if(bos) cuts.add(-5)
        val foldSystem=kind==ChatKind.GEMMA || kind==ChatKind.INST
        if(system.isNotBlank() && !foldSystem) message("system",system)
        var first=true
        for(turn in turns) {
            if(turn.text.isBlank()) continue
            var content=if(turn.user) turn.text else turn.replyParts().body
            if(first && turn.user && foldSystem && system.isNotBlank()) {
                content=if(kind==ChatKind.INST) "<<SYS>>\n"+system+"\n<</SYS>>\n\n"+content
                    else system+"\n\n"+content
            }
            message(if(turn.user) "user" else "assistant",content)
            first=false
        }
        when(kind) {
            ChatKind.QWEN -> {header("assistant");if(!thinking) emptyThought()}
            ChatKind.CHATML,ChatKind.LLAMA3 -> header("assistant")
            ChatKind.GEMMA -> {cuts.add(-1);part("model\n")}
            ChatKind.ZEPHYR -> part("<|assistant|>\n")
            ChatKind.PHI -> {cuts.add(-2);part("\n")}
            ChatKind.DISTILL -> cuts.add(-2)
            ChatKind.PLAIN -> part("assistant\n")
            else -> Unit
        }
        return Prompt(data.toByteArray(),cuts.toIntArray())
    }

    // JoyAI pre-tokenization splits CJK runs and 1–3 digit groups before
    // applying the general expression. Keep every unmatched UTF-8 byte.
    private val deepRuns=Pattern.compile("""\p{N}{1,3}|[一-龥぀-ゟ゠-ヿ]+""")
    private val deepWords=Pattern.compile(
        """[\x21-\x2f\x3a-\x40\x5b-\x60\x7b-\x7e][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+|."""
    )
    private fun deepPrompt(turns:List<Turn>,system:String,thinking:Boolean):Prompt {
        val data=ByteArrayOutputStream()
        val cuts=Cuts().apply{add(-5)}
        fun segment(text:String) {
            val raw=text.toByteArray(Charsets.UTF_8)
            require(data.size()+raw.size<=MAX_BYTES) { "对话文本超过 16 MiB，请新建对话" }
            data.write(raw)
            cuts.add(data.size())
        }
        fun words(text:String) {
            val matcher=deepWords.matcher(text)
            while(matcher.find()) segment(matcher.group())
        }
        fun part(text:String) {
            require(text.length<=MAX_BYTES) { "对话文本超过 16 MiB，请新建对话" }
            val matcher=deepRuns.matcher(text)
            var first=0
            while(matcher.find()) {
                if(first<matcher.start()) words(text.substring(first,matcher.start()))
                segment(matcher.group())
                first=matcher.end()
            }
            if(first<text.length) words(text.substring(first))
        }
        if(thinking) part("Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\n")
        if(system.isNotBlank()) part(system)
        for((index,turn) in turns.withIndex()) {
            if(turn.text.isBlank()) continue
            if(turn.user) {
                cuts.add(-1)
                part(turn.text)
                cuts.add(-2)
                cuts.add(if(thinking && index==turns.lastIndex) -3 else -4)
            } else {
                part(turn.replyParts().body)
                cuts.add(-6)
            }
        }
        return Prompt(data.toByteArray(),cuts.toIntArray())
    }
}
