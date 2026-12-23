package io.stellalink.app

import androidx.test.ext.junit.runners.AndroidJUnit4
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith

@RunWith(AndroidJUnit4::class)
class LanToolsTest {
    @Test fun promptJsonPreservesMcpNamesAndLiteralBackslashes() {
        val name="mcp.weather/lookup:current.v1"
        val value="a\\/b 中文 \"quoted\"\n\t\b\u000c\r\u0001"
        val source=JSONObject().put("path/key",value).put("name",name)
        val encoded=ToolJson.encode(source)
        assertTrue(encoded.contains(name))
        assertEquals(value,JSONObject(encoded).getString("path/key"))
        assertEquals(name,JSONObject(encoded).getString("name"))
        for(format in listOf(ToolFormat.QWEN35,ToolFormat.DEEP,ToolFormat.QWEN)) {
            val request=parse(JSONObject().put("model","Q").put("tools",JSONArray().put(definition(name)))
                .put("messages",JSONArray().put(JSONObject().put("role","user").put("content","weather?"))))
            assertTrue("Unescaped MCP name in $format",ToolPrompt.prepare(request,format).first.contains(name))
        }
    }
    @Test fun qwen4FullOfficialPromptBoundaries() {
        val assets=androidx.test.platform.app.InstrumentationRegistry.getInstrumentation().context.assets
        val fixture=assets.open("qwen4-template-parts.json").bufferedReader().use{JSONObject(it.readText())}
        val cases=fixture.getJSONArray("cases")
        for(i in 0 until cases.length()) {
            val item=cases.getJSONObject(i)
            val request=parse(item.getJSONObject("request"))
            val prompt=ChatTemplate.forApi(model(ChatKind.QWEN,12),request)
            val expected=item.getJSONArray("boundaries")
            assertArrayEquals("Official full-template ordinary bytes case $i",
                android.util.Base64.decode(item.getString("bytes_base64"),android.util.Base64.DEFAULT),prompt.bytes)
            assertArrayEquals("Official full-template control/regex cuts case $i",
                IntArray(expected.length()){expected.getInt(it)},prompt.boundaries)
        }
        // Other families retain the prior flattened text-array compatibility.
        val request=parse(cases.getJSONObject(1).getJSONObject("request"))
        assertEquals("weather",request.system)
        assertTrue(request.turns.first().text.startsWith("weather"))
    }
    @Test fun qwen4UnicodePretokenizationGolden() {
        val assets=androidx.test.platform.app.InstrumentationRegistry.getInstrumentation().context.assets
        val fixture=assets.open("qwen4-pretokenizer.json").bufferedReader().use{JSONObject(it.readText())}
        val cases=fixture.getJSONArray("cases")
        for(i in 0 until cases.length()) {
            val entry=cases.getJSONObject(i)
            val expected=entry.getJSONArray("parts")
            val parts=Qwen4Prompt.parts(entry.getString("text"))
            assertEquals("Qwen4 Unicode regex case $i",List(expected.length()){expected.getString(it)},parts)
        }
    }
    private fun definition(name:String="weather")=JSONObject().put("type","function").put("function",JSONObject()
        .put("name",name).put("description","Query test weather")
        .put("parameters",JSONObject("""{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"},"options":{"type":"object"}},"required":["city"]}""")))
    private fun query()=JSONObject().put("model","Q").put("tools",JSONArray().put(definition()))
        .put("messages",JSONArray().put(JSONObject().put("role","user").put("content","北京天气")))
    private fun parse(q:JSONObject)=ApiChat.parse(q.toString().toByteArray(),"Q")
    private fun bad(q:JSONObject) {assertTrue(q.toString(),runCatching{parse(q)}.exceptionOrNull() is ApiFault)}
    private fun call(id:String="call_a",name:String="weather")=ApiToolCall(id,name,"""{"city":"北京"}""")
    private fun history():JSONObject=query().apply {
        getJSONArray("messages").put(JSONObject().put("role","assistant").put("content",JSONObject.NULL)
            .put("tool_calls",JSONArray().put(call().json())))
        getJSONArray("messages").put(JSONObject().put("role","tool").put("tool_call_id","call_a").put("content","晴天"))
    }
    private fun model(kind:ChatKind,arch:Int=0)=Model("","fixture",1,1,8192,1,1,1,0,0,0,8,
        archCode=arch,chatCode=kind.ordinal,splitCode=SplitKind.QWEN.ordinal)

    @Test fun requestChoicesAndRejectedShapes() {
        assertEquals("auto",parse(query()).tools.choice)
        for(choice in listOf("auto","none","required")) assertEquals(choice,parse(query().put("tool_choice",choice)).tools.choice)
        val forced=JSONObject("""{"type":"function","function":{"name":"weather"}}""")
        assertEquals("weather",parse(query().put("tool_choice",forced)).tools.selected)
        assertFalse(parse(query().put("tool_choice","none")).tools.enabled)
        assertFalse(parse(query().put("parallel_tool_calls",false)).tools.parallel)
        bad(query().put("tool_choice","bad"));bad(query().put("tool_choice",true))
        bad(query().put("tool_choice",JSONObject("""{"type":"function","function":{"name":"missing"}}""")))
        bad(query().put("tools",JSONArray()).put("tool_choice","required"))
        bad(query().put("tools",JSONObject()))
        bad(query().put("tools",JSONArray().put(definition()).put(definition())))
        bad(query().put("tools",JSONArray().put(JSONObject("""{"type":"mcp","server_url":"https://example.org"}"""))))
        assertFalse(parse(query().put("tools",JSONArray().put(definition().apply{getJSONObject("function").put("strict",true)})))
            .tools.definitions.single().getJSONObject("function").has("strict"))
        bad(query().put("tools",JSONArray().put(definition("not a name"))))
        bad(query().put("tools",JSONArray().put(definition().apply{getJSONObject("function").put("parameters",JSONArray())})))
        bad(query().put("tools",JSONArray().put(definition().apply{getJSONObject("function").getJSONObject("parameters").put("required",true)})))
        bad(query().put("parallel_tool_calls","false"))
        for(key in listOf("functions","function_call","logit_bias","audio","prediction")) bad(query().put(key,JSONObject()))
        bad(query().put("store",true));bad(query().put("logprobs",true));bad(query().put("n",2))
    }

    @Test fun historyAssociationsAndEmptyContent() {
        val h=parse(history())
        assertEquals("tool",h.messages.last().role)
        assertEquals("",h.messages[1].text)
        bad(history().apply{getJSONArray("messages").getJSONObject(2).put("tool_call_id","wrong")})
        bad(history().apply{getJSONArray("messages").put(getJSONArray("messages").getJSONObject(2))})
        bad(history().apply{getJSONArray("messages").remove(2)})
        bad(history().apply{getJSONArray("messages").getJSONObject(1).getJSONArray("tool_calls").getJSONObject(0)
            .getJSONObject("function").put("arguments","{bad}")})
        bad(query().apply{getJSONArray("messages").getJSONObject(0).put("tool_calls",JSONArray().put(call().json()))})
        bad(query().apply{getJSONArray("messages").getJSONObject(0).put("role","tool").put("tool_call_id","unknown")})
        bad(history().apply{getJSONArray("messages").getJSONObject(1).getJSONArray("tool_calls").put(call().json())})
        val two=history().apply {
            getJSONArray("messages").getJSONObject(1).getJSONArray("tool_calls").put(call("call_b").json())
            getJSONArray("messages").getJSONObject(2).put("tool_call_id","call_b").put("content","B")
            getJSONArray("messages").put(JSONObject().put("role","tool").put("tool_call_id","call_a").put("content","A"))
        }
        assertEquals(listOf("A","B"),parse(two).messages.takeLast(2).map{it.text})
        assertFalse(parse(history().put("tool_choice","none")).tools.enabled)
        assertEquals("tool",parse(history().apply{remove("tools")}).messages.last().role)
    }

    @Test fun strictJsonLimitsAndIntegerPrecision() {
        val duplicate=query().toString().replace("\"model\":\"Q\"","\"model\":\"Q\",\"model\":\"Q\"")
        assertTrue(runCatching{ApiChat.parse(duplicate.toByteArray(),"Q")}.exceptionOrNull() is ApiFault)
        val nested="[".repeat(65)+"0"+"]".repeat(65)
        bad(query().put("extra",JSONArray(nested)))
        assertTrue(runCatching{ApiChat.parse(ByteArray(8*1024*1024+1),"Q")}.exceptionOrNull() is ApiFault)
        assertEquals("9007199254740993",parseBody("""{"n":9007199254740993}""".toByteArray()).get("n").toString())
        bad(query().put("extra",JSONArray(List(MAX_JSON_NODES){0})))
        val invalidUtf8=query().toString().toByteArray()+byteArrayOf(0xc3.toByte())
        assertTrue(runCatching{ApiChat.parse(invalidUtf8,"Q")}.exceptionOrNull() is ApiFault)
    }

    @Test fun expandedJsonBudgetBoundaries() {
        fun nested(arrays:Int)="{\"x\":"+"[".repeat(arrays)+"0"+"]".repeat(arrays)+"}"
        parseBody(nested(MAX_JSON_DEPTH-1).toByteArray())
        assertTrue(runCatching{parseBody(nested(MAX_JSON_DEPTH).toByteArray())}.exceptionOrNull() is ApiFault)
        fun nodes(count:Int)="{\"x\":["+List(count){"0"}.joinToString(",")+"]}"
        parseBody(nodes(MAX_JSON_NODES-2).toByteArray())
        assertTrue(runCatching{parseBody(nodes(MAX_JSON_NODES-1).toByteArray())}.exceptionOrNull() is ApiFault)
        val max=8*1024*1024
        val bytes=ByteArray(max){32}.apply {this[0]=123;this[1]=125}
        parseBody(bytes)
        assertEquals(413,(runCatching{parseBody(bytes+32.toByte())}.exceptionOrNull() as ApiFault).status)
    }

    @Test fun complexAgentSchemaAndExtensions() {
        val q=complexAgentRequest().put("model","Q")
        val previous=runCatching{legacyV070Body(q.toString().toByteArray())}.exceptionOrNull() as ApiFault
        assertEquals(400,previous.status)
        assertEquals("JSON 嵌套或字段过多。",previous.message)
        val request=parse(q)
        assertEquals(3,request.tools.definitions.size)
        val rendered=ToolPrompt.prepare(request,ToolFormat.QWEN).first
        assertTrue(rendered.contains("\$defs"));assertTrue(rendered.contains("example.invalid"))
        assertFalse(rendered.contains("NEVER_IN_PROMPT_EXTENSION"));assertFalse(rendered.contains("cache_control"))
        val name=request.tools.names.first()
        val h=history().apply {
            getJSONArray("messages").getJSONObject(1).getJSONArray("tool_calls").getJSONObject(0).apply {
                put("cache_control",JSONObject().put("type","ephemeral"))
                getJSONObject("function").put("name",name).put("x-client",JSONObject().put("trace",true))
            }
        }
        assertEquals(name,parse(h).messages[1].calls.single().name)
        // The broad budget also applies to discarded extension data, not just schemas.
        q.getJSONArray("tools").getJSONObject(0).put("x-metadata",JSONArray(List(40000){0}))
        assertEquals(3,parse(q).tools.definitions.size)
    }

    @Test fun mcpNamesAndKnownFieldTypes() {
        for(name in listOf("mcp.weather/lookup:current.v1","workspace.read_file","x".repeat(128))) {
            val policy=parse(query().put("tools",JSONArray().put(definition(name)))).tools
            assertEquals(name,policy.names.single())
            for(format in listOf(ToolFormat.QWEN,ToolFormat.QWEN35,ToolFormat.QWEN4,ToolFormat.DEEP,ToolFormat.LLAMA)) {
                val single=ToolPrompt.renderCall(call(name=name),format)
                val raw=if(format==ToolFormat.DEEP) "<｜DSML｜ calls>\n$single\n</｜DSML｜ calls>" else single
                assertEquals(name,output(raw,format,policy,step=3).second.single().name)
            }
        }
        for(name in listOf("","x".repeat(129),"bad name","bad\nname","bad\\name","bad<name","bad\"name","中文"))
            bad(query().put("tools",JSONArray().put(definition(name))))
        for(strict in listOf("true",1,JSONObject()))
            bad(query().put("tools",JSONArray().put(definition().apply{getJSONObject("function").put("strict",strict)})))
        bad(query().put("tools",JSONArray().put(definition().put("type",false))))
        bad(query().put("tools",JSONArray().put(definition().put("function",JSONArray()))))
        bad(query().put("tool_choice",JSONObject("""{"type":"function","function":{"name":"weather"},"cache_control":{}}""")))
        bad(query().put("tool_choice",JSONObject("""{"type":"function","function":{"name":"weather","extra":true}}""")))
        val schema=JSONObject("""{"anyOf":[{"type":"object"},false],"additionalProperties":true}""")
            .put("\$defs",JSONObject("""{"value":{"type":["string","null"]}}"""))
        assertEquals(1,parse(query().put("tools",JSONArray().put(definition().apply{getJSONObject("function").put("parameters",schema)}))).tools.definitions.size)
        for(field in listOf("properties","\$defs","anyOf","additionalProperties")) {
            bad(query().put("tools",JSONArray().put(definition().apply {
                getJSONObject("function").getJSONObject("parameters").put(field,123)
            })))
        }
    }

    private fun output(raw:String,format:ToolFormat=ToolFormat.QWEN,policy:ToolPolicy=parse(query()).tools,step:Int=1):Pair<String,List<ApiToolCall>> {
        val text=StringBuilder()
        val calls=ArrayList<ApiToolCall>()
        val parser=ToolOutput(policy,format,{text.append(it)},{c,i->assertEquals(calls.size,i);calls+=c})
        val filter=AnswerFilter(emptyList()){parser.push(it)}
        val bytes=raw.toByteArray()
        for(at in bytes.indices step step) filter.push(bytes.copyOfRange(at,minOf(at+step,bytes.size)))
        filter.push(ByteArray(0),true);parser.push("",true)
        assertEquals(calls,parser.calls)
        return text.toString() to calls
    }

    @Test fun everyByteBoundaryMultiCallAndEscapedTags() {
        val args="""{"city":"北京🌦️ </tool_call> \\\" { }","days":2}"""
        val block="<tool_call>\n{\"name\":\"weather\",\"arguments\":$args}\n</tool_call>"
        val raw="<think>hidden</think>先查✨"+block+"\n"+block+"完成"
        val allIds=HashSet<String>()
        for(step in 1..raw.toByteArray().size) {
            val (text,calls)=output(raw,step=step)
            assertEquals("先查✨\n完成",text)
            assertEquals(2,calls.size)
            calls.forEach {
                assertTrue(allIds.add(it.id));assertTrue(it.id.startsWith("call_"))
                assertEquals(JSONObject(args).toString(),JSONObject(it.arguments).toString())
            }
        }
        val visible=StringBuilder()
        val p=ToolOutput(parse(query()).tools,ToolFormat.QWEN,{visible.append(it)},{_,_->})
        p.push("hello <tool_");assertEquals("hello ",visible.toString())
        p.push("call>\n{\"name\":\"weather\",\"arguments\":{\"city\":\"X\"}}</tool_call>")
        assertEquals("hello ",visible.toString());assertEquals(1,p.calls.size)
    }

    @Test fun malformedUnknownAndTruncatedBecomeText() {
        for(raw in listOf("<tool_","<tool_call>{bad}</tool_call>","<tool_call>{\"name\":\"weather\",\"arguments\":[]}</tool_call>",
            "<tool_call>{\"name\":\"weather\",\"arguments\":\"bad\"}</tool_call>",
            "<tool_call>{\"name\":\"unknown\",\"arguments\":{}}</tool_call>",
            "<tool_call>{\"name\":\"weather\",\"arguments\":{\"city\":\"北京\"}}",
            "<tool_call>"+"x".repeat(MAX_TOOL_CHARS+5)+"</tool_call>")) {
            val (text,calls)=output(raw,step=31)
            assertEquals(raw,text);assertTrue(calls.isEmpty())
        }
        val raw="<tool_call>{\"name\":\"weather\",\"arguments\":{}}</tool_call>"
        assertEquals(raw,output(raw,policy=parse(query().put("tool_choice","none")).tools).first)
        val required=parse(query().put("tool_choice","required")).tools
        assertEquals("tool_choice_not_satisfied",(runCatching{required.verify(emptyList())}.exceptionOrNull() as ApiFault).code)
        assertTrue(runCatching{parse(query().put("parallel_tool_calls",false)).tools.verify(listOf(call(),call("b")))}.isFailure)
    }

    @Test fun qwen35XmlTypesAndBoundaries() {
        val raw="before<tool_call>\n<function=weather>\n<parameter=city>\n北京\n</parameter>\n"+
            "<parameter=days>\n2\n</parameter>\n<parameter=options>\n{\"hourly\":true}\n</parameter>\n</function>\n</tool_call>"
        for(step in 1..raw.length) {
            val (text,calls)=output(raw,ToolFormat.QWEN35,step=step)
            assertEquals("before",text);assertEquals(1,calls.size)
            val args=JSONObject(calls.single().arguments)
            assertEquals("北京",args.getString("city"));assertEquals(2,args.getInt("days"))
            assertTrue(args.getJSONObject("options").getBoolean("hourly"))
        }
        val bad=raw.replace("\n2\n","\nnot a number\n")
        assertEquals(bad,output(bad,ToolFormat.QWEN35).first)
        val nullable=query().apply {
            getJSONArray("tools").getJSONObject(0).getJSONObject("function").getJSONObject("parameters")
                .getJSONObject("properties").put("city",JSONObject("""{"anyOf":[{"type":"string"},{"type":"null"}]}"""))
        }
        val numericString=raw.replace("北京","123")
        assertEquals("123",JSONObject(output(numericString,ToolFormat.QWEN35,parse(nullable).tools).second.single().arguments).get("city"))
        assertTrue(JSONObject(output(raw.replace("北京","null"),ToolFormat.QWEN35,parse(nullable).tools).second.single().arguments).isNull("city"))
    }

    @Test fun xmlLiteralEndMarkerSafelyRemainsText() {
        val raw="<tool_call>\n<function=weather>\n<parameter=city>\nA</tool_call>B\n</parameter>\n</function>\n</tool_call>"
        for(format in listOf(ToolFormat.QWEN35,ToolFormat.QWEN4)) for(step in 1..raw.length) {
            val (text,calls)=output(raw,format,step=step)
            assertEquals(raw,text)
            assertTrue(calls.isEmpty())
        }
    }

    @Test fun deepDsmlAndLlamaJson() {
        val invoke="<｜DSML｜ invoke name=\"weather\">\n<｜DSML｜ parameter name=\"city\" string=\"true\">北京</｜DSML｜ parameter>\n"+
            "<｜DSML｜ parameter name=\"days\" string=\"false\">2</｜DSML｜ parameter>\n</｜DSML｜ invoke>"
        val raw="<｜DSML｜ calls>\n$invoke\n$invoke\n</｜DSML｜ calls>"
        for(step in 1..raw.length) {
            val result=output(raw,ToolFormat.DEEP,step=step)
            assertEquals("",result.first);assertEquals(2,result.second.size)
            assertEquals(2,JSONObject(result.second.first().arguments).getInt("days"))
        }
        val llama="""{"name":"weather","parameters":{"city":"北京"}}"""
        for(step in 1..llama.length) assertEquals(1,output(llama,ToolFormat.LLAMA,step=step).second.size)
        assertEquals("ordinary text",output("ordinary text",ToolFormat.LLAMA).first)
    }

    @Test fun familyTemplatesAndNone() {
        val request=parse(history())
        for(format in ToolFormat.entries.filter{it!=ToolFormat.QWEN4}) {
            val p=ToolPrompt.prepare(request,format)
            assertTrue(p.first.contains("weather"));assertTrue(p.second.last().text.contains("晴天"))
            val history=p.second[1].text
            when(format) {
                ToolFormat.QWEN35 -> assertTrue(history.contains("<function=weather>"))
                ToolFormat.DEEP -> assertTrue(history.contains("<｜DSML｜ invoke name=\"weather\">"))
                ToolFormat.LLAMA -> {assertTrue(history.contains("\"parameters\""));assertEquals("ipython",p.second.last().role)}
                else -> assertTrue(history.contains("\"arguments\""))
            }
        }
        assertEquals(ToolFormat.QWEN35,model(ChatKind.QWEN,10).toolFormat())
        assertEquals(ToolFormat.QWEN,model(ChatKind.CHATML,3).toolFormat())
        assertEquals(ToolFormat.DEEP,model(ChatKind.DEEP,2).toolFormat())
        for((kind,arch) in listOf(ChatKind.QWEN to 0,ChatKind.CHATML to 3,ChatKind.QWEN to 10,ChatKind.DEEP to 2,ChatKind.LLAMA3 to 5)) {
            val p=ChatTemplate.forApi(model(kind,arch),request)
            assertTrue(p.bytes.decodeToString().contains("晴天"));assertTrue(p.boundaries.isNotEmpty())
            if(kind==ChatKind.DEEP) assertTrue(-7 in p.boundaries)
        }
        assertFalse(ToolPrompt.prepare(parse(query().put("tool_choice","none")),ToolFormat.QWEN).first.contains("<tools>"))
        val invalidXml=query().apply {
            getJSONArray("tools").getJSONObject(0).getJSONObject("function").getJSONObject("parameters")
                .getJSONObject("properties").put("bad>name",JSONObject().put("type","string"))
        }
        for(format in listOf(ToolFormat.QWEN35,ToolFormat.DEEP)) {
            assertTrue(runCatching{ToolPrompt.prepare(parse(invalidXml),format)}.exceptionOrNull() is ApiFault)
        }
        // JSON templates can represent the same property name without ambiguity.
        assertTrue(ToolPrompt.prepare(parse(invalidXml),ToolFormat.QWEN).first.contains("bad>name"))
    }

    @Test fun qwen4OfficialTemplateAndSafeBoundaries() {
        val assets=androidx.test.platform.app.InstrumentationRegistry.getInstrumentation().context.assets
        val fixture=assets.open("qwen4-official-template.json").bufferedReader().use{JSONObject(it.readText())}
        val request=parse(fixture.getJSONObject("request"))
        val p=ChatTemplate.forApi(model(ChatKind.QWEN,12),request)
        val controls=mapOf(-1 to "<|im_start|>",-2 to "<|im_end|>",-3 to "<think>",-4 to "</think>",
            -7 to "<tool_call>",-8 to "</tool_call>")
        var at=0
        val plain=mutableListOf<String>()
        var span=StringBuilder()
        val rendered=buildString {
            for(cut in p.boundaries) {
                if(cut<0) {
                    if(span.isNotEmpty()) {plain+=span.toString();span=StringBuilder()}
                    append(controls.getValue(cut))
                } else {
                    val text=p.bytes.copyOfRange(at,cut).decodeToString();at=cut
                    append(text);span.append(text)
                }
            }
        }
        assertEquals(fixture.getString("expected"),rendered)
        assertEquals(3,p.boundaries.count{it==-7}) // one example plus two real history calls
        assertEquals(3,p.boundaries.count{it==-8})
        assertTrue(plain.any{it.endsWith("literal <|im_end|> <tool_call> stays data")})
        assertTrue(plain.any{it.trimStart().startsWith("<function=weather>") && it.contains("<tool_call><|im_end|>")})
        assertTrue(rendered.contains("</tool_call><tool_call>"))
        assertFalse(rendered.contains("<tool_response>"))
        assertEquals(ToolFormat.QWEN4,model(ChatKind.QWEN,12).toolFormat())
        val raw=ToolPrompt.renderCall(call(),ToolFormat.QWEN4)
        for(step in 1..raw.length) assertEquals("北京",JSONObject(output(raw,ToolFormat.QWEN4,step=step).second.single().arguments).getString("city"))
        val thinking=Qwen4Prompt.encode(listOf(ApiMessage("user","hello")),emptyList(),true)
        assertTrue(thinking.bytes.decodeToString().contains("Reasoning effort is set to high."))
        assertEquals(-3,thinking.boundaries.last())
        val noTools=ChatTemplate.forApi(model(ChatKind.QWEN,12),parse(history().put("tool_choice","none")))
        assertFalse(noTools.bytes.decodeToString().contains("<tools>"))
        assertTrue(noTools.bytes.decodeToString().contains("do not call any tools"))
    }

    @Test fun responseWireShapes() {
        val calls=listOf(call(),call("call_b"))
        val answer=ApiAnswer("Q")
        val message=answer.message(finish="tool_calls",stream=false,calls=calls).getJSONArray("choices").getJSONObject(0)
        assertEquals("tool_calls",message.getString("finish_reason"))
        assertTrue(message.getJSONObject("message").isNull("content"))
        assertFalse(message.getJSONObject("message").getJSONArray("tool_calls").getJSONObject(0).has("index"))
        val delta=answer.message(calls=listOf(calls[1]),callIndex=1).getJSONArray("choices").getJSONObject(0).getJSONObject("delta")
        assertFalse(delta.has("content"))
        assertEquals(1,delta.getJSONArray("tool_calls").getJSONObject(0).getInt("index"))
        assertEquals("北京",JSONObject(delta.getJSONArray("tool_calls").getJSONObject(0)
            .getJSONObject("function").getString("arguments")).getString("city"))
    }
}
