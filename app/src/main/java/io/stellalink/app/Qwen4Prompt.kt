package io.stellalink.app

import java.io.ByteArrayOutputStream
import org.json.JSONArray
import org.json.JSONObject
import java.util.regex.Pattern

/** Text-only Qwen4 protocol, based on Qwen/Qwen4-35B-A3B/encoding_qwen4.py.
 * Data is split by the official Unicode regex and passed to StellaLink's own
 * byte-rank BPE. No special-looking data is promoted to a control token.
 * Only trusted template controls use negative boundaries. In particular, neither
 * user content nor a tool argument can synthesize a role/control token.
 */
internal object Qwen4Prompt {
    private const val MAX_BYTES=16*1024*1024
    private class Cuts {
        private var values=IntArray(256)
        private var count=0
        operator fun plusAssign(value:Int) {
            require(count<(4 shl 20)) {"文字分段过多，请缩短输入"}
            if(count==values.size) values=values.copyOf(values.size*2)
            values[count++]=value
        }
        fun toIntArray()=values.copyOf(count)
    }
    // Qwen4 uses combining marks (M), unlike the older Qwen2 pre-tokenizer.
    // Android Pattern already uses Unicode character classes for \s. Do not pass
    // Java SE's UNICODE_CHARACTER_CLASS flag: Android explicitly rejects it.
    private val pattern=Pattern.compile(
        """(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+""")
    private fun eachPart(value:String,emit:(String)->Unit) {
        val match=pattern.matcher(value)
        var at=0
        while(match.find()) {
            check(match.start()==at) {"Qwen4 预分词有未覆盖字符"}
            emit(match.group());at=match.end()
        }
        check(at==value.length) {"Qwen4 预分词未完成"}
    }
    internal fun parts(value:String)=buildList{eachPart(value){add(it)}}
    fun encode(messages:List<ApiMessage>,systems:List<String>,thinking:Boolean,
               tools:ToolPolicy=ToolPolicy.NONE,systemParts:List<List<String>>?=null):Prompt {
        require(messages.isNotEmpty() && messages.last().role!="assistant") {"需要用户消息或工具结果"}
        val bytes=ByteArrayOutputStream()
        val cuts=Cuts()
        fun plain(value:String) {
            if(value.isEmpty()) return
            eachPart(value) {part->
                val raw=part.toByteArray(Charsets.UTF_8)
                require(bytes.size().toLong()+raw.size<=MAX_BYTES) {"对话文本超过 16 MiB，请新建对话"}
                bytes.write(raw);cuts+=bytes.size()
            }
        }
        fun control(id:Int) {cuts+=id}
        fun start(role:String) {control(-1);plain(role+"\n")}
        fun end() {control(-2);plain("\n")}
        fun toolBody(body:String) {control(-7);plain("\n");plain(body);control(-8)}
        // The official encoder tokenizes text content parts independently. Keep
        // those boundaries even when their concatenation forms a different word.
        fun content(message:ApiMessage,trim:Boolean=false) {
            val parts=message.textParts.toMutableList()
            if(trim) {
                for(i in parts.indices) {parts[i]=parts[i].trimStart();if(parts[i].isNotEmpty()) break}
                for(i in parts.indices.reversed()) {parts[i]=parts[i].trimEnd();if(parts[i].isNotEmpty()) break}
            }
            parts.forEach(::plain)
        }
        start("system")
        plain("Reasoning effort is set to "+(if(thinking) "high" else "off")+".")
        if(tools.enabled) {
            plain("\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"+
                "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n")
            tools.definitions.filter{tools.selected==null || it.getJSONObject("function").opt("name")==tools.selected}
                .forEach {definition->
                    definition.getJSONObject("function").getJSONObject("parameters").optJSONObject("properties")
                        ?.keys()?.forEach{ToolPrompt.validateParameterName(it,ToolFormat.QWEN4)}
                    plain(jsonText(definition));plain("\n")
                }
            plain("</tools>\n\nIf you choose to call a function, use exactly this format:\n")
            toolBody("<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n")
        }
        end()
        // Do not fold user-provided system messages into Qwen4's first reasoning/tools message.
        systems.forEachIndexed {i,text->
            start("system");(systemParts?.getOrNull(i) ?: listOf(text)).forEach(::plain);end()
        }
        val policy=buildString {
            if(tools.enabled) {
                if(tools.required) append("For this response you MUST call ").append(tools.selected ?: "at least one available function")
                    .append(". Do not fabricate a tool result.\n")
                if(!tools.parallel) append("Call at most one function in this response.\n")
            } else if(tools.definitions.isNotEmpty() || messages.any{it.calls.isNotEmpty()})
                append("For this response do not call any tools. Answer using the available conversation and tool results.")
        }.trimEnd()
        if(policy.isNotEmpty()) {start("system");plain(policy);end()}
        for(message in messages) {
            start(message.role)
            when(message.role) {
                "assistant" -> {
                    control(-3);control(-4)
                    content(message,trim=true)
                    message.calls.forEach {call->
                        val args=parseBody(call.arguments.toByteArray())
                        val body=buildString {
                            append("<function=").append(call.name).append(">\n")
                            args.keys().forEach {key->
                                ToolPrompt.validateParameterName(key,ToolFormat.QWEN4)
                                val value=args.get(key)
                                append("<parameter=").append(key).append(">\n")
                                append(if(value is String) value else jsonText(value))
                                append("\n</parameter>\n")
                            }
                            append("</function>\n")
                        }
                        toolBody(body) // no separator between consecutive calls
                    }
                }
                "tool" -> {content(message);plain("\n")}
                else -> content(message)
            }
            end()
        }
        start("assistant");control(-3);if(!thinking) control(-4)
        return Prompt(bytes.toByteArray(),cuts.toIntArray())
    }

    // Match the official encoder's json.dumps(ensure_ascii=False) whitespace.
    // This is serialization only: schemas and $refs are never executed/resolved.
    private fun jsonText(value:Any?):String=when(value) {
        null,JSONObject.NULL -> "null"
        is JSONObject -> value.keys().asSequence().joinToString(", ","{","}") {JSONObject.quote(it)+": "+jsonText(value.get(it))}
        is JSONArray -> (0 until value.length()).joinToString(", ","[","]") {jsonText(value.get(it))}
        is String -> JSONObject.quote(value)
        else -> value.toString()
    }
}
