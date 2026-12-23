package io.stellalink.app

import org.json.JSONArray
import org.json.JSONObject

/** Prompt JSON, matching json.dumps(ensure_ascii=False). Android JSONObject.quote
 * escapes '/', which XML-tool models can copy literally into a function name.
 * This is serialization only: schemas and remote references are never executed.
 */
internal object ToolJson {
    fun encode(value:Any?,spaced:Boolean=false):String {
        val comma=if(spaced) ", " else ","
        val colon=if(spaced) ": " else ":"
        return when(value) {
            null,JSONObject.NULL -> "null"
            is JSONObject -> value.keys().asSequence().joinToString(comma,"{","}") {
                quote(it)+colon+encode(value.get(it),spaced)
            }
            is JSONArray -> (0 until value.length()).joinToString(comma,"[","]") {encode(value.get(it),spaced)}
            is String -> quote(value)
            else -> value.toString()
        }
    }

    private fun quote(value:String):String=buildString {
        append('"')
        for(c in value) when(c) {
            '"' -> append("\\\"")
            '\\' -> append("\\\\")
            '\b' -> append("\\b")
            '\u000c' -> append("\\f")
            '\n' -> append("\\n")
            '\r' -> append("\\r")
            '\t' -> append("\\t")
            else -> if(c<' ') append("\\u").append(c.code.toString(16).padStart(4,'0')) else append(c)
        }
        append('"')
    }
}
