package io.stellalink.app

import org.json.JSONObject

/** Wire shapes follow the upstream Qwen and Meta templates linked in docs/lan.md.
 * Only the supported text subset is rendered. Other families get an explicit textual fallback.
 * Ordinary user text never creates out-of-band role tokens.
 */
internal object ToolPrompt {
    fun prepare(request:ApiChat,format:ToolFormat):Pair<String,List<ApiMessage>> {
        val policy=request.tools
        if(policy.enabled && format in listOf(ToolFormat.QWEN35,ToolFormat.QWEN4,ToolFormat.DEEP)) {
            policy.definitions.forEach {definition->
                val props=definition.getJSONObject("function").getJSONObject("parameters").optJSONObject("properties")
                props?.keys()?.forEach {key->validateParameterName(key,format)}
            }
        }
        val system=buildString {
            if(request.system.isNotBlank()) append(request.system).append("\n\n")
            if(policy.enabled) {
                if(format==ToolFormat.GENERIC) append("Text tool protocol (generic compatibility mode).\n")
                append("# Tools\n\nAvailable function definitions:\n")
                if(format!=ToolFormat.DEEP) append("<tools>\n")
                policy.definitions.filter {policy.selected==null || it.getJSONObject("function").opt("name")==policy.selected}
                    .forEach {append(ToolJson.encode(if(format==ToolFormat.DEEP) it.getJSONObject("function") else it)).append('\n')}
                if(format!=ToolFormat.DEEP) append("</tools>")
                append("\n\n")
                append(when(format) {
                    ToolFormat.DEEP -> "To call tools, emit <｜DSML｜ calls>\n<｜DSML｜ invoke name=\"FUNCTION_NAME\">\n" +
                        "<｜DSML｜ parameter name=\"ARGUMENT_NAME\" string=\"true\">STRING_VALUE</｜DSML｜ parameter>\n" +
                        "</｜DSML｜ invoke>\n</｜DSML｜ calls>. Use one invoke per call; for non-string values set string=\"false\" and write JSON.\n"
                    ToolFormat.QWEN35,ToolFormat.QWEN4 -> "To call a function, output <tool_call>\n<function=FUNCTION_NAME>\n<parameter=PARAMETER_NAME>\nVALUE\n</parameter>\n</function>\n</tool_call>. " +
                        "Include every required parameter; object/array values are JSON and string values are literal text. " +
                        "Use one parameter block per argument, one tool_call block per call. Do not write text after a call.\n"
                    ToolFormat.LLAMA -> "For a function call, output a JSON object with name and parameters: " +
                        "{\"name\":\"FUNCTION_NAME\",\"parameters\":{\"ARGUMENT_NAME\":\"VALUE\"}}. Use actual values, not variables.\n"
                    else -> "To call a function, output a JSON object inside <tool_call> and </tool_call>: " +
                        "<tool_call>\n{\"name\":\"FUNCTION_NAME\",\"arguments\":{\"ARGUMENT_NAME\":\"VALUE\"}}\n</tool_call>. " +
                        "Use one block per call.\n"
                })
                append("Only call a listed function. After receiving tool results, answer the user's question using those results.\n")
                if(policy.required) append("For this response you MUST call ")
                    .append(policy.selected ?: "at least one available function").append(". Do not fabricate a tool result.\n")
                if(!policy.parallel) append("Call at most one function in this response.\n")
            } else if(policy.definitions.isNotEmpty() || request.messages.any{it.calls.isNotEmpty()}) {
                append("For this response do not call any tools. Answer using the available conversation and tool results.\n")
            }
        }.trimEnd()
        val messages=ArrayList<ApiMessage>()
        for(m in request.messages) {
            if(m.role=="tool") {
                if(format==ToolFormat.LLAMA) messages+=ApiMessage("ipython",m.text)
                else {
                    val content=if(format==ToolFormat.DEEP) "<tool_result>"+m.text+"</tool_result>"
                        else "<tool_response>\n"+m.text+"\n</tool_response>"
                    // Consecutive tool responses are one user message in Qwen's official template.
                    if(messages.lastOrNull()?.toolCallId!=null) {
                        val previous=messages.removeAt(messages.lastIndex)
                        messages+=previous.copy(text=previous.text+(if(format==ToolFormat.DEEP) "\n\n" else "\n")+content)
                    } else messages+=ApiMessage("user",content,toolCallId=m.toolCallId)
                }
            } else if(m.role=="assistant") {
                val content=Turn(false,m.text).replyParts().body
                var calls=m.calls.joinToString("\n") {renderCall(it,format)}
                if(format==ToolFormat.DEEP && calls.isNotEmpty()) calls="<｜DSML｜ calls>\n"+calls+"\n</｜DSML｜ calls>"
                messages+=ApiMessage("assistant",listOf(content,calls).filter{it.isNotEmpty()}.joinToString("\n"))
            } else messages+=m
        }
        return system to messages
    }
    internal fun renderCall(call:ApiToolCall,format:ToolFormat):String {
        val args=parseBody(call.arguments.toByteArray())
        return when(format) {
            ToolFormat.DEEP -> buildString {
                append("<｜DSML｜ invoke name=\"").append(call.name).append("\">\n")
                args.keys().forEach {key->
                    validateParameterName(key,format)
                    val value=args.get(key)
                    append("<｜DSML｜ parameter name=\"").append(key).append("\" string=\"")
                        .append(value is String).append("\">").append(value).append("</｜DSML｜ parameter>\n")
                }
                append("</｜DSML｜ invoke>")
            }
            ToolFormat.LLAMA -> JSONObject().put("name",call.name).put("parameters",args).toString()
            ToolFormat.QWEN35,ToolFormat.QWEN4 -> buildString {
                append("<tool_call>\n<function=").append(call.name).append(">\n")
                args.keys().forEach {key->
                    validateParameterName(key,format)
                    append("<parameter=").append(key).append(">\n").append(args.get(key)).append("\n</parameter>\n")
                }
                append("</function>\n</tool_call>")
            }
            else -> "<tool_call>\n"+JSONObject().put("name",call.name).put("arguments",args)+"\n</tool_call>"
        }
    }
    internal fun validateParameterName(key:String,format:ToolFormat) {
        val delimiters=if(format==ToolFormat.DEEP) "\"<>\r\n" else "<>\r\n"
        if(key.isEmpty() || key.any{it in delimiters})
            invalid("此模型工具模板不支持空参数名或包含 XML 分隔符的参数名。")
    }
}
