package io.stellalink.app

import android.util.JsonReader
import android.util.JsonToken
import org.json.JSONArray
import org.json.JSONObject
import java.io.InputStreamReader
import java.nio.ByteBuffer
import java.nio.CharBuffer
import java.nio.charset.CodingErrorAction
import java.util.UUID
import kotlin.random.Random

internal class ApiFault(val status:Int,val code:String,override val message:String):Exception(message) {
    fun json():JSONObject {
        val type=when(status) {
            401 -> "authentication_error"
            429 -> "rate_limit_error"
            in 500..599 -> "server_error"
            else -> "invalid_request_error"
        }
        return JSONObject().put("error",JSONObject().put("message",message).put("type",type)
            .put("param",JSONObject.NULL).put("code",code))
    }
}

internal fun invalid(reason:String):Nothing=throw ApiFault(400,"invalid_request",reason)
internal fun occupied(reason:String="手机正在处理另一个任务，请稍后重试。"):Nothing=throw ApiFault(429,"engine_busy",reason)
internal fun unavailable():Nothing=throw ApiFault(503,"unavailable","局域网服务或当前模型不可用。")

internal const val MAX_JSON_DEPTH=64
internal const val MAX_JSON_NODES=262144
// Bounded recursion: reject depth before entering another container. JSON Schema
// objects use several JSON levels per logical property, so 12 was too restrictive.
internal fun parseBody(data:ByteArray):JSONObject {
    if(data.size>8*1024*1024) throw ApiFault(413,"request_too_large","请求体超过 8 MiB。")
    var nodes=0
    fun read(r:JsonReader,depth:Int):Any {
        if(depth>MAX_JSON_DEPTH) invalid("JSON 嵌套超过 64 层。")
        if(++nodes>MAX_JSON_NODES) invalid("JSON 值数量超过 262144。")
        return when(r.peek()) {
            JsonToken.BEGIN_OBJECT -> JSONObject().also {
                r.beginObject()
                while(r.hasNext()) {
                    val key=r.nextName()
                    if(key.length>100 || it.has(key)) invalid("字段名重复或过长。")
                    it.put(key,read(r,depth+1))
                }
                r.endObject()
            }
            JsonToken.BEGIN_ARRAY -> JSONArray().also {
                r.beginArray()
                while(r.hasNext()) it.put(read(r,depth+1))
                r.endArray()
            }
            JsonToken.STRING -> r.nextString()
            JsonToken.BOOLEAN -> r.nextBoolean()
            JsonToken.NUMBER -> r.nextString().let {
                if(it.length>128) invalid("数字超出范围。")
                val value=it.toBigDecimal()
                if(!value.toDouble().isFinite()) invalid("数字超出范围。")
                value
            }
            JsonToken.NULL -> {r.nextNull();JSONObject.NULL}
            else -> invalid("需要 JSON 对象。")
        }
    }
    try {
        JsonReader(InputStreamReader(data.inputStream(),Charsets.UTF_8.newDecoder())).use { reader ->
            reader.isLenient=false
            val obj=read(reader,0) as? JSONObject ?: invalid("需要 JSON 对象。")
            if(reader.peek()!=JsonToken.END_DOCUMENT) invalid("多余的 JSON 内容。")
            return obj
        }
    } catch(e:ApiFault) {throw e}
    catch(_:Exception) { invalid("请求体不是有效的 UTF-8 JSON。") }
}

internal val Model.apiName:String get()=file.substringBeforeLast('.',file).ifBlank {"stellalink"}
internal fun modelList(model:String,created:Long):JSONObject {
    val info=JSONObject().put("id",model).put("object","model").put("created",created).put("owned_by","stellalink")
    return JSONObject().put("object","list").put("data",JSONArray().put(info))
}

internal class ApiChat private constructor(
    val turns:List<Turn>,val system:String,val streaming:Boolean,val usage:Boolean,
    val requestedLimit:Int?,val temperature:Float?,val topP:Float,val seed:Int,
    val stop:List<String>,val messages:List<ApiMessage>,val tools:ToolPolicy,
    val systemMessages:List<String>,val systemParts:List<List<String>>
) {
    companion object {
        fun parse(bytes:ByteArray,model:String):ApiChat {
            val data=parseBody(bytes)
            fun JSONObject.flag(key:String):Boolean {
                if(isNull(key)) return false
                return opt(key) as? Boolean ?: invalid(key+" 必须为布尔值。")
            }
            fun number(key:String):Double? {
                if(data.isNull(key)) return null
                return (data.opt(key) as? Number)?.toDouble() ?: invalid(key+" 必须为数字。")
            }
            fun integer(key:String,min:Int):Int? {
                val v=number(key) ?: return null
                if(v<min || v>Int.MAX_VALUE || v.toInt().toDouble()!=v) invalid(key+" 超出整数范围。")
                return v.toInt()
            }
            fun text(m:JSONObject):List<String> {
                val content=m.opt("content")
                if(content is String) return listOf(content)
                if(content !is JSONArray) invalid("消息应包含文本。")
                return buildList {
                    for(i in 0 until content.length()) {
                        val piece=content.optJSONObject(i) ?: invalid("只支持纯文本消息。")
                        if(piece.opt("type")!="text") invalid("只支持纯文本消息。")
                        add(piece.opt("text") as? String ?: invalid("text 需要字符串。"))
                    }
                }
            }
            if(data.opt("model") !is String) invalid("需要 model，请先读取 /v1/models。")
            if(data.opt("model")!=model) throw ApiFault(404,"model_not_found","请使用手机当前加载的模型 ID。")
            if((integer("n",1) ?: 1)!=1) invalid("每次只能生成一个回答。")
            if(listOf("functions","function_call","logit_bias","audio","prediction")
                    .any{!data.isNull(it)} || data.flag("logprobs") || data.flag("store") ||
                (number("frequency_penalty") ?: 0.0)!=0.0 || (number("presence_penalty") ?: 0.0)!=0.0 ||
                (!data.isNull("response_format") && data.optJSONObject("response_format")?.opt("type")!="text"))
                invalid("不支持旧版 functions/function_call、记录、惩罚或结构化输出。")
            val tools=ToolPolicy.parse(data)
            val messages=data.optJSONArray("messages") ?: invalid("messages 应为数组。")
            if(messages.length() !in 1..4096) invalid("需要 1 到 4096 条消息。")
            val roles=ArrayList<Turn>()
            val history=ArrayList<ApiMessage>()
            val system=ArrayList<String>()
            val systemParts=ArrayList<List<String>>()
            val ids=HashSet<String>()
            val pending=linkedMapOf<String,ApiToolCall>()
            val replies=HashMap<String,ApiMessage>()
            for(i in 0 until messages.length()) {
                val m=messages.optJSONObject(i) ?: invalid("消息格式不正确。")
                val role=m.opt("role") as? String ?: invalid("需要消息角色。")
                if(!m.isNull("function_call")) invalid("请使用 tool_calls，不支持旧版 function_call。")
                if(role!="assistant" && !m.isNull("tool_calls")) invalid("只有 assistant 可包含 tool_calls。")
                if(role!="tool" && !m.isNull("tool_call_id")) invalid("只有 tool 消息可包含 tool_call_id。")
                if(pending.isNotEmpty() && role!="tool") invalid("必须先提供所有 tool_calls 的工具结果。")
                val calls=if(role=="assistant") parseHistoryCalls(m,ids) else emptyList()
                val parts=if(role=="assistant" && calls.isNotEmpty() && m.isNull("content")) emptyList() else text(m)
                val content=parts.joinToString("")
                when(m.opt("role")) {
                    "system","developer" -> {
                        if(roles.isNotEmpty()) invalid("系统指令须放在消息开头。")
                        if(content.isNotBlank()) {system+=content;systemParts+=parts}
                    }
                    "user","assistant" -> {
                        if(content.isBlank() && calls.isEmpty()) invalid("消息不能为空。")
                        roles+=Turn(m.opt("role")=="user",content)
                        history+=ApiMessage(role,content,calls,textParts=parts)
                        calls.forEach{pending[it.id]=it}
                    }
                    "tool" -> {
                        val id=m.opt("tool_call_id") as? String ?: invalid("tool 消息需要 tool_call_id。")
                        if(id !in pending || replies.containsKey(id)) invalid("tool_call_id 未关联待处理调用或结果重复。")
                        replies[id]=ApiMessage(role,content,toolCallId=id,textParts=parts)
                        if(replies.size==pending.size) {
                            // Qwen templates associate responses by order, not by an ID in the prompt.
                            pending.keys.forEach {history+=requireNotNull(replies[it])}
                            pending.clear();replies.clear()
                        }
                    }
                    else -> invalid("不支持该消息角色。")
                }
            }
            if(pending.isNotEmpty()) invalid("缺少 tool_calls 的工具结果。")
            if(history.lastOrNull()?.role !in listOf("user","tool")) invalid("最后一条必须为 user 或 tool 消息。")
            if(history.none{it.role=="user"}) invalid("对话需要至少一条 user 消息。")
            val temp=number("temperature")
            val p=number("top_p") ?: 0.9
            if((temp!=null && temp !in 0.0..2.0) || p !in 0.0..1.0) invalid("temperature 应为 0 到 2，top_p 为 0 到 1。")
            val a=integer("max_tokens",1)
            val b=integer("max_completion_tokens",1)
            if(a!=null && b!=null) invalid("请只指定一个输出上限。")
            val stream=data.flag("stream")
            val options=data.optJSONObject("stream_options")
            if(!data.isNull("stream_options") && (!stream || options==null)) invalid("stream_options 需要流式模式。")
            val stop=if(data.isNull("stop")) emptyList() else when(val value=data.opt("stop")) {
                is String -> listOf(value)
                is JSONArray -> List(value.length()) {value.opt(it) as? String ?: invalid("停止词需要字符串。")}
                else -> invalid("stop 需要字符串或数组。")
            }
            if(stop.size>4 || stop.any{it.length !in 1..256}) invalid("最多 4 个停止词，每个 1 至 256 个字符。")
            return ApiChat(roles,system.joinToString("\n\n"),stream,options?.flag("include_usage")==true,
                a ?: b,temp?.toFloat(),p.toFloat(),integer("seed",Int.MIN_VALUE) ?: Random.nextInt(),stop,history,tools,system,systemParts)
        }
    }
}

// Never split a UTF-8 code point or release a potential stop sequence to SSE.
// The API requests a non-thinking answer independently of the handset's UI.
internal class AnswerFilter(private val stops:List<String>,private val sink:(String)->Unit) {
    private val decoder=Charsets.UTF_8.newDecoder().onMalformedInput(CodingErrorAction.REPLACE)
        .onUnmappableCharacter(CodingErrorAction.REPLACE)
    private var carry=ByteArray(0)
    private var pending=StringBuilder()
    private var head=true
    private var thought=false
    var stopped=false
        private set

    fun push(bytes:ByteArray,final:Boolean=false) {
        if(stopped || bytes.isEmpty() && !final) return
        val input=ByteBuffer.wrap(if(carry.isEmpty()) bytes else carry+bytes)
        val text=CharBuffer.allocate(input.remaining()+2)
        decoder.decode(input,text,final)
        if(final) decoder.flush(text)
        carry=ByteArray(input.remaining()).also { input.get(it) }
        text.flip()
        pending.append(text)
        if(head) {
            val probe=pending.toString().trimStart()
            if(!final && probe.length<7 && "<think>".startsWith(probe)) return
            thought=probe.startsWith("<think>")
            head=false
        }
        if(thought) {
            val at=pending.indexOf("</think>")
            if(at<0) {
                pending.delete(0,(pending.length-7).coerceAtLeast(0))
                return
            }
            pending.delete(0,at+8)
            thought=false
        }
        val end=stops.map{pending.indexOf(it)}.filter{it>=0}.minOrNull()
        var hold=0
        if(end==null && !final) for(stop in stops) {
            for(n in minOf(pending.length,stop.length-1) downTo hold+1) {
                if(pending.endsWith(stop.substring(0,n))) {hold=n;break}
            }
        }
        val count=end ?: (pending.length-hold)
        if(count>0) sink(pending.substring(0,count))
        pending.delete(0,count)
        stopped=end!=null
    }
}

internal class ApiAnswer(private val model:String) {
    private val id="chatcmpl-"+UUID.randomUUID().toString().replace("-","")
    private val created=System.currentTimeMillis()/1000
    fun message(text:String?=null,first:Boolean=false,finish:String?=null,stats:Metrics?=null,
                stream:Boolean=true,report:Boolean=false,calls:List<ApiToolCall> = emptyList(),callIndex:Int=0):JSONObject {
        val response=JSONObject().put("id",id).put("object",if(stream) "chat.completion.chunk" else "chat.completion")
            .put("created",created).put("model",model)
        val choices=JSONArray()
        if(!stream || stats==null) {
            val delta=JSONObject()
            if(first || !stream) delta.put("role","assistant")
            if(text!=null) delta.put("content",text)
            else if(!stream) delta.put("content",JSONObject.NULL)
            if(calls.isNotEmpty()) delta.put("tool_calls",JSONArray().apply {
                calls.forEachIndexed {i,call->put(call.json().apply {if(stream) put("index",callIndex+i)})}
            })
            choices.put(JSONObject().put("index",0).put(if(stream) "delta" else "message",delta)
                .put("finish_reason",finish ?: JSONObject.NULL).put("logprobs",JSONObject.NULL))
        }
        if(stats!=null) response.put("usage",JSONObject().put("prompt_tokens",stats.prompt)
            .put("completion_tokens",stats.generated).put("total_tokens",stats.prompt+stats.generated)
            .put("prompt_tokens_details",JSONObject().put("cached_tokens",stats.reused)))
        else if(report) response.put("usage",JSONObject.NULL)
        return response.put("choices",choices)
    }
}
