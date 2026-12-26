package io.stellalink.app

import org.json.JSONArray
import org.json.JSONObject
import java.util.UUID

internal data class ApiMessage(val role:String,val text:String,val calls:List<ApiToolCall> = emptyList(),
                              val toolCallId:String?=null,val textParts:List<String> = listOf(text))
internal data class ApiToolCall(val id:String,val name:String,val arguments:String) {
    fun json()=JSONObject().put("id",id).put("type","function")
        .put("function",JSONObject().put("name",name).put("arguments",arguments))
}
internal enum class ToolFormat { QWEN, QWEN35, QWEN4, DEEP, LLAMA, GENERIC }
internal fun Model.toolFormat()=when {
    qwen4 || chatKind==ChatKind.QWEN4 -> ToolFormat.QWEN4
    chatKind==ChatKind.DEEP -> ToolFormat.DEEP
    archCode in listOf(10,11) -> ToolFormat.QWEN35
    chatKind==ChatKind.LLAMA3 -> ToolFormat.LLAMA
    archCode in listOf(0,1,3,4) || chatKind==ChatKind.QWEN -> ToolFormat.QWEN
    else -> ToolFormat.GENERIC
}
internal const val MAX_TOOL_CHARS=65536
private const val FUNCTION_NAME_PATTERN="[A-Za-z0-9_./:-]{1,128}"
private val functionName=Regex(FUNCTION_NAME_PATTERN)
internal fun JSONObject.only(vararg allowed:String) {
    keys().forEach {if(it !in allowed) invalid("不支持字段 $it。")}
}
private fun argumentObject(raw:String):JSONObject {
    if(raw.length>MAX_TOOL_CHARS) invalid("函数参数超过 65536 字符。")
    return parseBody(raw.toByteArray())
}
internal fun parseHistoryCalls(message:JSONObject,ids:MutableSet<String>):List<ApiToolCall> {
    if(message.isNull("tool_calls")) return emptyList()
    val a=message.optJSONArray("tool_calls") ?: invalid("tool_calls 必须为数组。")
    if(a.length() !in 1..64) invalid("tool_calls 需要 1 到 64 项。")
    return List(a.length()) {i->
        val c=a.optJSONObject(i) ?: invalid("tool_calls 项必须为对象。")
        // Read the supported fields only. Agent cache/trace annotations are inert.
        val id=c.opt("id") as? String ?: invalid("tool_calls 需要 id。")
        if(id.length !in 1..128 || id.any{it.isWhitespace() || it.isISOControl()} || !ids.add(id))
            invalid("tool_calls id 无效或重复。")
        if(c.opt("type")!="function") invalid("tool_calls 仅支持 type=function。")
        val f=c.optJSONObject("function") ?: invalid("需要 function 对象。")
        val name=f.opt("name") as? String ?: invalid("函数需要 name。")
        if(!functionName.matches(name)) invalid("函数名必须为 1 到 128 位 ASCII 字母、数字或 _ . / : -。")
        val args=f.opt("arguments") as? String ?: invalid("arguments 必须为 JSON 对象字符串。")
        argumentObject(args)
        ApiToolCall(id,name,args)
    }
}

/** Definitions are inert prompt data. Never resolve refs, fetch URLs or execute a tool here. */
internal data class ToolPolicy(val definitions:List<JSONObject>,val choice:String,val selected:String?=null,
                               val parallel:Boolean=true) {
    val enabled get()=definitions.isNotEmpty() && choice!="none"
    val required get()=choice=="required" || selected!=null
    val names get()=definitions.map {it.getJSONObject("function").getString("name")}
    fun definition(name:String)=definitions.firstOrNull{it.getJSONObject("function").opt("name")==name}
        ?.getJSONObject("function")
    fun accepts(name:String)=name in names && (selected==null || selected==name)
    fun verify(calls:List<ApiToolCall>) {
        if(required && calls.isEmpty()) throw ApiFault(502,"tool_choice_not_satisfied",
            "模型没有生成符合 tool_choice 的有效工具调用。请换用适合工具调用的模型或增加输出上限。")
        if(!parallel && calls.size>1) throw ApiFault(502,"parallel_tool_calls_not_satisfied",
            "模型生成了多个调用，但 parallel_tool_calls=false。请重试。")
    }
    companion object {
        val NONE=ToolPolicy(emptyList(),"none")
        fun parse(data:JSONObject):ToolPolicy {
            val definitions=if(data.isNull("tools")) emptyList() else {
                val a=data.optJSONArray("tools") ?: invalid("tools 必须为数组，仅支持 function 工具。")
                if(a.length()>128) invalid("最多支持 128 个工具。")
                val names=HashSet<String>()
                List(a.length()) {i->
                    val t=a.optJSONObject(i) ?: invalid("tools 项必须为对象。")
                    // Unknown nested extensions (e.g. cache_control) are discarded,
                    // not injected into prompts and never used to enable capabilities.
                    if(t.opt("type")!="function") invalid("tools 仅支持 type=function，不支持内置或远程工具。")
                    val f=t.optJSONObject("function") ?: invalid("工具需要 function 对象。")
                    val name=f.opt("name") as? String ?: invalid("工具需要函数名。")
                    if(!functionName.matches(name) || !names.add(name)) invalid("函数名无效或重复。")
                    if(!f.isNull("description") && (f.opt("description") !is String || f.getString("description").length>8192))
                        invalid("description 必须为不超过 8192 字符的字符串。")
                    if(!f.isNull("strict") && f.opt("strict") !is Boolean) invalid("strict 必须为布尔值。")
                    // Accept strict=true for SDK interoperability, but strip it: this
                    // backend uses ordinary prompt-based tools, not constrained decoding.
                    val schema=if(f.isNull("parameters")) JSONObject().put("type","object").put("properties",JSONObject())
                        else f.optJSONObject("parameters") ?: invalid("parameters 必须为 JSON Schema 对象。")
                    if(schema.toString().length>MAX_TOOL_CHARS)
                        invalid("parameters JSON Schema 不得超过 65536 字符。")
                    validateSchema(schema)
                    JSONObject().put("type","function").put("function",JSONObject().put("name",name)
                        .put("description",f.optString("description","")).put("parameters",schema))
                }
            }
            val raw=data.opt("tool_choice")
            var selected:String?=null
            val choice=when {
                raw==null || raw===JSONObject.NULL -> if(definitions.isEmpty()) "none" else "auto"
                raw is String && raw in listOf("auto","none","required") -> raw
                raw is JSONObject -> {
                    raw.only("type","function")
                    val f=raw.optJSONObject("function") ?: invalid("tool_choice.function 必须为对象。")
                    f.only("name")
                    if(raw.opt("type")!="function") invalid("tool_choice 对象仅支持 type=function。")
                    selected=f.opt("name") as? String ?: invalid("tool_choice.function.name 必须为字符串。")
                    if(definitions.none{it.getJSONObject("function").opt("name")==selected})
                        invalid("tool_choice 指定的函数未在 tools 中定义。")
                    "required"
                }
                else -> invalid("tool_choice 只支持 auto、none、required 或指定函数对象。")
            }
            if(choice!="none" && definitions.isEmpty()) invalid("该 tool_choice 需要非空 tools。")
            val parallel=if(data.isNull("parallel_tool_calls")) true else
                data.opt("parallel_tool_calls") as? Boolean ?: invalid("parallel_tool_calls 必须为布尔值。")
            return ToolPolicy(definitions,choice,selected,parallel)
        }

        private fun validateSchema(schema:JSONObject) {
            // Structural type checks only, not validation of instances or remote refs.
            // Iterate rather than recursively walking potentially deep schema trees.
            val work=java.util.ArrayDeque<JSONObject>().apply{add(schema)}
            fun child(v:Any?) {
                when(v) {
                    is JSONObject -> work.add(v)
                    is Boolean -> Unit // JSON Schema permits true/false subschemas.
                    else -> invalid("子 Schema 必须为对象或布尔值。")
                }
            }
            val types=setOf("object","array","string","number","integer","boolean","null")
            while(work.isNotEmpty()) {
                val s=work.removeFirst()
                if(s.has("type")) when(val type=s.opt("type")) {
                    is String -> if(type !in types) invalid("Schema type 无效。")
                    is JSONArray -> if(type.length()==0 || (0 until type.length()).any{type.opt(it) !in types})
                        invalid("Schema type 必须为有效类型字符串或非空类型数组。")
                    else -> invalid("Schema type 必须为字符串或类型数组。")
                }
                for(key in listOf("properties","patternProperties","\$defs","definitions","dependentSchemas")) {
                    if(s.has(key)) {
                        val map=s.optJSONObject(key) ?: invalid("Schema $key 必须为对象。")
                        map.keys().forEach {child(map.get(it))}
                    }
                }
                if(s.has("required")) {
                    val req=s.optJSONArray("required") ?: invalid("Schema required 必须为字符串数组。")
                    if((0 until req.length()).any{req.opt(it) !is String}) invalid("Schema required 必须为字符串数组。")
                }
                for(key in listOf("\$ref","\$dynamicRef","\$schema","\$id","\$anchor","\$dynamicAnchor"))
                    if(s.has(key) && s.opt(key) !is String) invalid("Schema $key 必须为字符串。")
                for(key in listOf("additionalProperties","unevaluatedProperties","additionalItems","unevaluatedItems",
                    "contains","propertyNames","not","if","then","else")) if(s.has(key)) child(s.get(key))
                if(s.has("items")) {
                    val item=s.get("items")
                    if(item is JSONArray) for(i in 0 until item.length()) child(item.get(i)) else child(item)
                }
                for(key in listOf("anyOf","oneOf","allOf","prefixItems")) if(s.has(key)) {
                    val a=s.optJSONArray(key) ?: invalid("Schema $key 必须为数组。")
                    if(a.length()==0) invalid("Schema $key 不能为空。")
                    for(i in 0 until a.length()) child(a.get(i))
                }
            }
        }
    }
}

/** A bounded incremental recognizer: an undecided marker/JSON is withheld from content.
 * Malformed, unknown, overlong and unfinished blocks become ordinary text unchanged.
 * Strings in JSON can contain closing tags; only a syntactically complete object ends a call.
 */
internal class ToolOutput(private val policy:ToolPolicy,private val format:ToolFormat,
                          private val text:(String)->Unit,private val tool:(ApiToolCall,Int)->Unit) {
    private val pending=StringBuilder()
    private var inside=false
    private var plain=false
    val calls=ArrayList<ApiToolCall>()
    private val open=if(format==ToolFormat.DEEP) "<｜DSML｜ calls>" else "<tool_call>"
    private val close=if(format==ToolFormat.DEEP) "</｜DSML｜ calls>" else "</tool_call>"
    fun push(piece:String,final:Boolean=false) {
        if(!policy.enabled) {if(piece.isNotEmpty()) text(piece);return}
        pending.append(piece)
        while(pending.isNotEmpty()) {
            if(plain) {text(pending.toString());pending.clear();return}
            if(format==ToolFormat.LLAMA) {
                // Llama JSON mode emits a bare object. Hold only a leading object, not prose.
                if(!inside) {
                    if(pending.all{it.isWhitespace()} && !final) return
                    if(pending.toString().trimStart().startsWith("{")) inside=true
                    else {plain=true;continue}
                }
                val end=jsonEnd(pending.toString().trimStart())
                if(end>=0) {
                    val raw=pending.toString()
                    val leading=raw.length-raw.trimStart().length
                    val block=raw.substring(leading,leading+end)
                    val call=parseJsonCall(block,"parameters")
                    if(call==null) {plain=true;continue}
                    emit(call)
                    pending.delete(0,leading+end);inside=false
                    continue
                }
                if(final || pending.length>MAX_TOOL_CHARS) {plain=true;continue}
                return
            }
            if(!inside) {
                val at=pending.indexOf(open)
                if(at>=0) {
                    if(at>0) text(pending.substring(0,at))
                    pending.delete(0,at);inside=true
                } else {
                    var hold=0
                    if(!final) for(n in minOf(open.length-1,pending.length) downTo 1)
                        if(pending.endsWith(open.take(n))) {hold=n;break}
                    val count=pending.length-hold
                    if(count>0) {text(pending.substring(0,count));pending.delete(0,count)}
                    return
                }
            }
            val raw=pending.toString()
            val body=raw.substring(open.length)
            var end=raw.indexOf(close,open.length)
            // Do not confuse a closing marker inside a JSON string with the envelope.
            if(body.trimStart().startsWith("{")) {
                val jsonEnd=jsonEnd(body.trimStart())
                if(jsonEnd>=0) end=raw.indexOf(close,open.length+(body.length-body.trimStart().length)+jsonEnd)
                else if(!final && pending.length<=MAX_TOOL_CHARS) return
            }
            if(end>=0) {
                val block=raw.substring(open.length,end).trim()
                val parsed=if(format==ToolFormat.DEEP) parseDeepCalls(block) else {
                    val call=if(format in listOf(ToolFormat.QWEN35,ToolFormat.QWEN4) && block.startsWith("<function=")) parseXmlCall(block)
                        else parseJsonCall(block,"arguments")
                    call?.let{listOf(it)}
                }
                val count=end+close.length
                if(parsed.isNullOrEmpty()) text(raw.substring(0,count)) else parsed.forEach{emit(it)}
                pending.delete(0,count);inside=false
            } else if(final || pending.length>MAX_TOOL_CHARS) {
                // Bounded fail-open text for the rest of this answer; never recurse through untrusted XML.
                plain=true
            } else return
        }
    }
    private fun emit(call:ApiToolCall) {
        if(calls.size>=64) throw ApiFault(502,"too_many_tool_calls","模型生成了过多工具调用。")
        calls+=call
        tool(call,calls.lastIndex)
    }
    private fun call(name:String,args:JSONObject):ApiToolCall? {
        if(!policy.accepts(name)) return null
        return ApiToolCall("call_"+UUID.randomUUID().toString().replace("-",""),name,args.toString())
    }
    private fun parseJsonCall(raw:String,argsKey:String):ApiToolCall?=try {
        val obj=argumentObject(raw)
        obj.only("name",argsKey)
        val name=obj.opt("name") as? String
        val args=obj.optJSONObject(argsKey)
        if(name==null || args==null) null else call(name,args)
    } catch(_:Exception) {null}
    private fun parseXmlCall(raw:String):ApiToolCall? { return try {
        if(raw.length>MAX_TOOL_CHARS || !raw.endsWith("</function>")) return null
        val head=raw.indexOf('>')
        if(head<10) return null
        val name=raw.substring(10,head)
        val schema=policy.definition(name)?.optJSONObject("parameters") ?: return null
        val args=JSONObject()
        var rest=raw.substring(head+1,raw.length-11).trim()
        while(rest.isNotEmpty()) {
            if(!rest.startsWith("<parameter=")) return null
            val at=rest.indexOf('>')
            val end=rest.indexOf("</parameter>",at+1)
            if(at<11 || end<0) return null
            val key=rest.substring(11,at)
            if(key.isEmpty() || args.has(key)) return null
            val value=rest.substring(at+1,end).removePrefix("\n").removeSuffix("\n")
            val prop=schema.optJSONObject("properties")?.optJSONObject(key)
            val types=schemaTypes(prop,schema)
            val type=types.singleOrNull()
            val parsed=if("string" in types && !("null" in types && value=="null")) value else {
                val v=runCatching {parseBody(("{\"v\":"+value+"}").toByteArray()).get("v")}.getOrNull()
                when(type) {
                    "object" -> v as? JSONObject ?: return null
                    "array" -> v as? JSONArray ?: return null
                    "number","integer" -> (v as? Number)?.also {
                        if(type=="integer" && it.toDouble()%1.0!=0.0) return null
                    } ?: return null
                    "boolean" -> v as? Boolean ?: return null
                    "null" -> if(v===JSONObject.NULL) v else return null
                    else -> {
                        if(types.isNotEmpty() && v!=null) {
                            val actual=when(v) {
                                JSONObject.NULL -> "null"
                                is JSONObject -> "object"
                                is JSONArray -> "array"
                                is Boolean -> "boolean"
                                is Number -> if(v.toDouble()%1.0==0.0 && "integer" in types) "integer" else "number"
                                else -> "string"
                            }
                            if(actual !in types) return null
                        }
                        if(types.isNotEmpty() && v==null) return null
                        v ?: value
                    }
                }
            }
            args.put(key,parsed)
            rest=rest.substring(end+12).trim()
        }
        call(name,args)
    } catch(_:Exception) {null} }
    private fun schemaTypes(prop:JSONObject?,root:JSONObject):Set<String> {
        if(prop==null) return emptySet()
        val result=linkedSetOf<String>()
        val work=java.util.ArrayDeque<JSONObject>().apply{add(prop)}
        val seen=java.util.Collections.newSetFromMap(java.util.IdentityHashMap<JSONObject,Boolean>())
        while(work.isNotEmpty() && seen.size<MAX_JSON_NODES) {
            val current=work.removeFirst()
            if(!seen.add(current)) continue
            when(val type=current.opt("type")) {
                is String -> result+=type
                is JSONArray -> for(i in 0 until type.length()) (type.opt(i) as? String)?.let{result+=it}
            }
            for(key in listOf("anyOf","oneOf","allOf")) current.optJSONArray(key)?.let {a->
                for(i in 0 until a.length()) a.optJSONObject(i)?.let{work.add(it)}
            }
            val ref=current.optString("\$ref","")
            if(ref.startsWith("#/")) {
                var node:Any?=root
                for(part in ref.substring(2).split('/')) node=(node as? JSONObject)?.opt(part.replace("~1","/").replace("~0","~"))
                (node as? JSONObject)?.let{work.add(it)}
            }
        }
        return result
    }
    private fun parseDeepCalls(raw:String):List<ApiToolCall>? { return try {
        if(raw.length>MAX_TOOL_CHARS) return null
        var rest=raw.trim()
        val result=ArrayList<ApiToolCall>()
        val invoke=Regex("^<｜DSML｜ invoke name=\"($FUNCTION_NAME_PATTERN)\">")
        val parameter=Regex("^<｜DSML｜ parameter name=\"([^\"<>\\r\\n]+)\" string=\"(true|false)\">")
        while(rest.isNotEmpty()) {
            val match=invoke.find(rest) ?: return null
            val name=match.groupValues[1]
            rest=rest.substring(match.value.length).trimStart()
            val args=JSONObject()
            while(!rest.startsWith("</｜DSML｜ invoke>")) {
                val p=parameter.find(rest) ?: return null
                val key=p.groupValues[1]
                if(args.has(key)) return null
                val end=rest.indexOf("</｜DSML｜ parameter>",p.value.length)
                if(end<0) return null
                val value=rest.substring(p.value.length,end)
                args.put(key,if(p.groupValues[2]=="true") value else
                    parseBody(("{\"v\":"+value+"}").toByteArray()).get("v"))
                rest=rest.substring(end+"</｜DSML｜ parameter>".length).trimStart()
            }
            result+=call(name,args) ?: return null
            if(result.size>64) return null
            rest=rest.substring("</｜DSML｜ invoke>".length).trimStart()
        }
        result
    } catch(_:Exception) {null} }
    companion object {
        // Returns the end of a balanced object, ignoring escaped braces/quotes in strings.
        internal fun jsonEnd(value:String):Int {
            var depth=0;var quote=false;var escape=false
            for((i,c) in value.withIndex()) {
                if(quote) {
                    if(escape) escape=false else if(c=='\\') escape=true else if(c=='"') quote=false
                } else when(c) {
                    '"' -> quote=true
                    '{','[' -> depth++
                    '}',']' -> {depth--;if(depth==0) return i+1}
                }
            }
            return -1
        }
    }
}
