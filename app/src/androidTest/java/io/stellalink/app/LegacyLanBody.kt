package io.stellalink.app

import android.util.JsonReader
import android.util.JsonToken
import org.json.JSONArray
import org.json.JSONObject
import java.io.InputStreamReader

// Test-only frozen v0.7.0 parser from 3716b1d, to reproduce the reported real
// Agent failure before applying the current parser. Not linked into the app.
internal fun legacyV070Body(data:ByteArray):JSONObject {
    if(data.size>8*1024*1024) throw ApiFault(413,"request_too_large","请求体超过 8 MiB。")
    var nodes=0
    fun read(r:JsonReader,depth:Int):Any {
        if(depth>12 || ++nodes>32768) invalid("JSON 嵌套或字段过多。")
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
