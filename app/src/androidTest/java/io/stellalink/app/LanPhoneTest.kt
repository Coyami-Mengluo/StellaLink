package io.stellalink.app

import android.app.Application
import android.content.Intent
import android.os.Bundle
import android.os.SystemClock
import android.os.ParcelFileDescriptor
import android.net.Uri
import android.util.Base64
import android.util.Log
import androidx.lifecycle.Lifecycle
import androidx.test.core.app.ActivityScenario
import androidx.lifecycle.ViewModelProvider
import androidx.lifecycle.ViewModelStore
import androidx.lifecycle.ViewModelStoreOwner
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.net.InetSocketAddress
import java.net.Socket
import java.net.URI
import java.io.File
import java.security.KeyStore
import java.security.cert.CertificateFactory
import javax.net.ssl.SSLContext
import javax.net.ssl.SSLSocket
import javax.net.ssl.TrustManagerFactory
import kotlin.random.Random

@RunWith(AndroidJUnit4::class)
class LanPhoneTest {
    private val runner=InstrumentationRegistry.getInstrumentation()
    private val app=runner.targetContext.applicationContext as Application
    private val small="Qwen3-0.6B-Q8_0.gguf"
    private val qwen4="Qwen4-35B-A3B-UD-IQ1_M.gguf"
    private val question="中国的首都是哪里？"
    private fun waitFor(ms:Long=45000,check:()->Boolean) {
        val end=SystemClock.elapsedRealtime()+ms
        while(!check()) {
            assertTrue("Timed out waiting for LAN test",SystemClock.elapsedRealtime()<end)
            SystemClock.sleep(30)
        }
    }
    private fun host(tls:Boolean=true,deep:Boolean=false,filename:String=small,body:(Studio,Client)->Unit) {
        // Instrumentation restarts its target process. The disposable fixture
        // must regain foreground before loading, otherwise some phone vendors
        // freeze the no-Activity process before the LAN foreground service starts.
        if(app.packageName.endsWith(".tooltest") && InstrumentationRegistry.getArguments().getString("tool_fixture")=="yes")
            runner.runOnMainSync { app.startActivity(Intent(app,MainActivity::class.java)
                .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_SINGLE_TOP)) }
        Log.i("StellaLinkTest","API setup begin deep=$deep file=$filename")
        val file=Library(app).models().firstOrNull{if(deep) it.deep else it.file==filename} ?: isolatedFixture(deep,filename)
        assumeTrue("Import required GGUF",file!=null)
        val owner=object:ViewModelStoreOwner {override val viewModelStore=ViewModelStore()}
        lateinit var studio:Studio
        runner.runOnMainSync {
            studio=ViewModelProvider(owner,ViewModelProvider.AndroidViewModelFactory.getInstance(app))[Studio::class.java]
            studio.draft("private handset draft")
            studio.load(requireNotNull(file))
        }
        Log.i("StellaLinkTest","API model load queued")
        try {
            waitFor { !studio.state.value.busy }
            assertTrue(studio.state.value.notice,studio.state.value.loaded==file)
            Log.i("StellaLinkTest","API model loaded")
            if(filename==qwen4) {
                val backend=studio.state.value.backend
                assertTrue("Qwen4 must use the self-developed C++ route: $backend",backend.startsWith("Stella Qwen4 CPU / ") && backend.contains("native HC+QSA+PLE"))
                Log.i("StellaLinkTest","Qwen4 native route verified: $backend")
                if(InstrumentationRegistry.getArguments().getString("qwen4_storage")=="yes") {
                    assertTrue("Qwen4 must actually open the native storage route",backend.contains("KV storage + QSA pools"))
                    assertTrue(requireNotNull(studio.state.value.allocation).storageBytes>0)
                    Log.i("StellaLinkTest","Qwen4 native K/V and QSA storage route verified")
                }
            }
            val history=studio.state.value.history
            val chat=studio.state.value.chat
            val port=Random.nextInt(22000,49000)
            runner.runOnMainSync { studio.startLan(port,tls) }
            waitFor { !studio.lan.state.value.starting }
            val status=studio.lan.state.value
            assertTrue(status.error ?: "Listener did not start",status.running)
            val client=Client(studio)
            Log.i("StellaLinkTest","API listener ready")
            body(studio,client)
            waitFor{!studio.state.value.busy}
            assertEquals("private handset draft",studio.state.value.draft)
            assertEquals(history,studio.state.value.history)
            assertEquals(chat,studio.state.value.chat)
            assertNull(studio.state.value.metrics)
            Log.i("StellaLinkTest","API tls="+tls+" deep="+deep+" remote="+studio.lan.state.value.external+
                " completed="+studio.lan.state.value.completed+" historyPreserved=true")
            studio.stopLan()
            waitFor{!studio.lan.state.value.enabled}
            assertNull(studio.lan.key())
            assertNull(studio.lan.pem())
            val reachable=runCatching {client.open().use {true}}.getOrDefault(false)
            assertFalse("Listener remained open after stop",reachable)
        } finally {
            runner.runOnMainSync {studio.stopLan();owner.viewModelStore.clear()}
        }
    }

    // Explicit opt-in for a separate, disposable test package. Never register or alter
    // the handset user's model catalog, grants, preferences or GGUF files.
    private fun isolatedFixture(deep:Boolean,filename:String):Model? {
        if(!app.packageName.endsWith(".tooltest") || InstrumentationRegistry.getArguments().getString("tool_fixture")!="yes") return null
        val name=if(deep) "DeepSeek-V4.1-Flash-1214-UD-IQ1_S.gguf" else filename
        require(name in listOf(small,"Qwen3-4B-Q4_K_M.gguf","Qwen3-30B-A3B-Q4_K_M.gguf",
            "Qwen3.5-0.8B-BF16.gguf",qwen4,"DeepSeek-V4.1-Flash-1214-UD-IQ1_S.gguf"))
        val source=File("/sdcard/Download/StellaLink",name)
        if(!source.isFile) return null
        return ParcelFileDescriptor.open(source,ParcelFileDescriptor.MODE_READ_ONLY).use {
            Log.i("StellaLinkTest","API fixture inspect $name")
            Model.inspected(Uri.fromFile(source).toString(),name,Native.inspect(it.fd)).copy(
                custom=Config(context=4096,limit=512,threads=4,temperature=0f,gpu=0,cacheMiB=256,
                    kvMode=if(name==qwen4 && InstrumentationRegistry.getArguments().getString("qwen4_storage")=="yes")
                        KvMode.STORAGE else KvMode.RAM))
        }
    }

    private class Client(studio:Studio) {
        val endpoint=URI(studio.lan.state.value.url)
        val model=studio.lan.state.value.model
        val token=requireNotNull(studio.lan.key())
        private val pem=studio.lan.pem()
        fun open():Socket {
            val socket=if(pem==null) Socket() else {
                val cert=CertificateFactory.getInstance("X.509").generateCertificate(pem.byteInputStream())
                val store=KeyStore.getInstance(KeyStore.getDefaultType())
                store.load(null,null)
                store.setCertificateEntry("lan",cert)
                val tm=TrustManagerFactory.getInstance(TrustManagerFactory.getDefaultAlgorithm())
                tm.init(store)
                val ssl=SSLContext.getInstance("TLS")
                ssl.init(null,tm.trustManagers,null)
                (ssl.socketFactory.createSocket() as SSLSocket).apply {
                    sslParameters=sslParameters.apply{endpointIdentificationAlgorithm="HTTPS"}
                }
            }
            try {
                socket.soTimeout=120000
                socket.connect(InetSocketAddress(endpoint.host,endpoint.port),3000)
                if(socket is SSLSocket) socket.startHandshake()
                return socket
            } catch(e:Exception) {
                socket.close()
                throw e
            }
        }
        fun chat(prompt:String,stream:Boolean=false):JSONObject {
            val body=JSONObject().put("model",model).put("max_tokens",20).put("temperature",0)
                .put("stream",stream).put("messages",JSONArray().put(JSONObject().put("role","user").put("content",prompt)))
            if(stream) body.put("stream_options",JSONObject().put("include_usage",true))
            return body
        }
        fun begin(body:String?=null,key:String?=token,extra:String="",path:String?=null,declared:Int?=null):Socket {
            val socket=open()
            val target=path ?: if(body==null) "/v1/models" else "/v1/chat/completions"
            val bytes=body?.toByteArray() ?: ByteArray(0)
            val header=buildString {
                append(if(body==null)"GET " else "POST ").append(target).append(" HTTP/1.1\r\n")
                append("Host: ").append(endpoint.authority).append("\r\n")
                if(key!=null) append("Authorization: Bearer ").append(key).append("\r\n")
                if(body!=null) append("Content-Type: application/json\r\nContent-Length: ").append(declared ?: bytes.size).append("\r\n")
                append(extra).append("Connection: close\r\n\r\n")
            }
            socket.getOutputStream().apply{write(header.toByteArray());write(bytes);flush()}
            return socket
        }
        fun request(code:Int,body:String?=null,key:String?=token,extra:String="",path:String?=null):String {
            val raw=begin(body,key,extra,path).use {it.getInputStream().readBytes().decodeToString()}
            assertTrue("Expected HTTP "+code+", received "+raw.take(125),raw.startsWith("HTTP/1.1 "+code+" "))
            return raw.substringAfter("\r\n\r\n")
        }
    }

    @Test fun requestAndUtf8Boundaries() {
        val value="  <think>隐藏🌌</think>北京✨你好。停止！其余文本"
        val bytes=value.toByteArray()
        for(n in 1..bytes.size) {
            val visible=StringBuilder()
            val filter=AnswerFilter(listOf("停止！","你好啊")){visible.append(it)}
            for(at in bytes.indices step n) filter.push(bytes.copyOfRange(at,minOf(bytes.size,at+n)))
            filter.push(ByteArray(0),true)
            assertTrue(filter.stopped)
            assertEquals("北京✨你好。",visible.toString())
        }
        val query="""{"model":"Q","messages":[{"role":"system","content":"简洁"},{"role":"user","content":[{"type":"text","text":"上海"}]},{"role":"assistant","content":"你好"},{"role":"user","content":"北京"}],"max_completion_tokens":20,"top_p":0.4,"seed":7}"""
        val call=ApiChat.parse(query.toByteArray(),"Q")
        assertEquals(3,call.turns.size)
        assertEquals("简洁",call.system)
        assertEquals("上海",call.turns.first().text)
        assertEquals(20,call.requestedLimit)
        assertEquals(7,call.seed)
        val ordinary=ChatTemplate.encode(call.turns,false)
        for(deep in listOf(false,true)) {
            val prompt=ChatTemplate.encode(call.turns,false,deep,call.system)
            assertTrue(prompt.bytes.decodeToString().contains("简洁"))
            assertTrue(prompt.bytes.size>ordinary.bytes.size || deep)
        }
        val cases=listOf(query+"{}",query.replace("20","-1"),query.replace("0.4","2.5"),
            query.replace("\"model\"","\"model\":\"Q\",\"model\""),query.replace("\"user\"","\"tool\""),
            query.replace("\"text\":\"上海\"","\"text\":true"),query.replace("\"Q\"","\"different\""))
        for(bad in cases) {
            assertTrue(runCatching{ApiChat.parse(bad.toByteArray(),"Q")}.exceptionOrNull() is ApiFault)
        }
    }

    @Test fun httpsModelsAndChat()=host {studio,c->
        assertEquals("https",c.endpoint.scheme)
        assertEquals(64,studio.lan.state.value.fingerprint.length)
        val missing=c.request(401,key=null)
        assertFalse(missing.contains(c.model) || missing.contains(c.token))
        c.request(401,key="incorrect")
        c.request(403,extra="Origin: https://example.org\r\n")
        c.request(400,extra="Transfer-Encoding: chunked\r\n")
        c.begin("",declared=9000000).use {assertTrue(it.getInputStream().bufferedReader().readLine().startsWith("HTTP/1.1 413 "))}
        val list=JSONObject(c.request(200))
        assertEquals("list",list.getString("object"))
        assertEquals(1,list.getJSONArray("data").length())
        assertEquals(c.model,list.getJSONArray("data").getJSONObject(0).getString("id"))
        c.request(404,path="/v1/files")
        c.request(404,c.chat(question).put("model","unknown").toString())
        c.request(400,"{bad}")
        c.request(400,c.chat(question).toString(),extra="Content-Length: 42\r\n")
        c.request(400,c.chat(question).put("n",2).toString())
        val reply=JSONObject(c.request(200,c.chat(question).toString()))
        val choice=reply.getJSONArray("choices").getJSONObject(0)
        assertEquals("assistant",choice.getJSONObject("message").getString("role"))
        val text=choice.getJSONObject("message").getString("content")
        assertTrue(text,text.contains("北京"))
        assertEquals("stop",choice.getString("finish_reason"))
        val u=reply.getJSONObject("usage")
        assertTrue(u.getInt("completion_tokens")>0)
        assertEquals(u.getInt("total_tokens"),u.getInt("completion_tokens")+u.getInt("prompt_tokens"))
        val stopped=JSONObject(c.request(200,c.chat(question).put("stop","北京").toString()))
        val output=stopped.getJSONArray("choices").getJSONObject(0)
        assertFalse(output.getJSONObject("message").getString("content").contains("北京"))
        assertEquals("stop",output.getString("finish_reason"))
        assertEquals(2,studio.lan.state.value.completed)
        assertFalse(studio.lan.state.value.external)
    }

    private fun verifyStream(c:Client,body:JSONObject,expectedReason:String="stop") {
        val reply=c.request(200,body.toString())
        val data=reply.lineSequence().filter{it.startsWith("data: ")}.map{it.substring(6)}.toList()
        assertEquals("[DONE]",data.last())
        val items=data.dropLast(1).map {JSONObject(it)}
        assertTrue(items.all {it.getString("object")=="chat.completion.chunk" &&
            it.getString("model")==c.model && it.getString("id")==items.first().getString("id")})
        assertTrue(items.last().getJSONObject("usage").getInt("prompt_tokens")>0)
        assertEquals(0,items.last().getJSONArray("choices").length())
        val parts=items.dropLast(1).map {it.getJSONArray("choices").getJSONObject(0)}
        assertEquals("assistant",parts.first().getJSONObject("delta").getString("role"))
        val answer=parts.joinToString("") {it.getJSONObject("delta").optString("content")}
        assertTrue(answer,answer.contains("北京"))
        assertFalse(answer.contains('\uFFFD') || answer.contains("<think>"))
        val reason=parts.last().getString("finish_reason")
        val n=items.last().getJSONObject("usage").getInt("completion_tokens")
        assertEquals(expectedReason,reason)
        assertTrue(n>0)
        if(reason=="length") assertEquals(body.getInt("max_tokens"),n)
        if(body.opt("stop")=="。") assertFalse(answer.contains("。"))
        Log.i("StellaLinkTest","API SSE "+c.model+" chunks="+items.size+" reason="+reason+
            " tokens="+n+" answer="+answer.take(70))
    }
    @Test fun httpStreamingAndModelRelease()=host(false) {studio,c->
        assertEquals("http",c.endpoint.scheme)
        assertNull(studio.lan.pem())
        val req=c.chat(question,true).put("top_p",0.8).put("seed",31)
        verifyStream(c,req)
        val turn=c.chat(question).put("max_tokens",1)
        val sample=JSONObject(c.request(200,turn.toString()))
        assertEquals("length",sample.getJSONArray("choices").getJSONObject(0).getString("finish_reason"))
        assertEquals(1,sample.getJSONObject("usage").getInt("completion_tokens"))
        assertEquals(2,studio.lan.state.value.completed)
        runner.runOnMainSync {studio.unload()}
        waitFor{!studio.state.value.busy && !studio.lan.state.value.enabled}
        assertNull(studio.state.value.loaded)
    }

    @Test fun cancelAndRotate()=host {studio,c->
        val large=c.chat("星空。".repeat(1600)+"\n"+question,true).toString()
        c.begin(large).use {first->
            val reader=first.getInputStream().bufferedReader()
            assertTrue(reader.readLine().contains("200 OK"))
            waitFor{studio.state.value.stage==Stage.LAN}
            c.begin(c.chat(question).toString()).use {
                waitFor{LanService.live.get()?.queuedCount==1}
                c.request(200)
            }
            waitFor{LanService.live.get()?.queuedCount==0}
        }
        waitFor(12000){!studio.state.value.busy}
        assertEquals(0,studio.lan.state.value.completed)
        val again=c.chat(question,true).apply {
            val turns=JSONArray()
            turns.put(JSONObject().put("role","system").put("content","请用中文回答。"))
            turns.put(JSONObject().put("role","user").put("content","你好"))
            turns.put(JSONObject().put("role","assistant").put("content","你好！"))
            turns.put(JSONObject().put("role","user").put("content",question))
            put("messages",turns)
        }
        verifyStream(c,again)
        val oldKey=c.token
        val oldFingerprint=studio.lan.state.value.fingerprint
        studio.stopLan()
        waitFor{!studio.lan.state.value.enabled}
        runner.runOnMainSync {studio.startLan(c.endpoint.port,true)}
        waitFor{!studio.lan.state.value.starting}
        assertTrue(studio.lan.state.value.error,studio.lan.state.value.running)
        val next=Client(studio)
        assertTrue(next.token!=oldKey)
        assertNotEquals(oldFingerprint,studio.lan.state.value.fingerprint)
        next.request(401,key=oldKey)
        next.request(200)
        next.begin(large).use {
            waitFor{studio.state.value.stage==Stage.LAN}
            studio.stopLan()
            waitFor(12000){!studio.state.value.busy}
        }
        assertFalse(studio.lan.state.value.enabled)
    }

    @Test fun qwenFourTextStream()=host(filename="Qwen3-4B-Q4_K_M.gguf") {_,c->
        // This model follows the city name with a description of the city.
        verifyStream(c,c.chat(question,true).put("max_tokens",12),"length")
        verifyStream(c,c.chat(question,true).put("max_tokens",64).put("stop","。"))
    }

    @Test fun qwenThirtyTextStream()=host(filename="Qwen3-30B-A3B-Q4_K_M.gguf") {_,c->
        verifyStream(c,c.chat(question,true).put("max_tokens",64))
    }

    @Test(timeout=150000) fun activityRecreationAndBackground() {
        val model=Library(app).models().firstOrNull{it.file==small}
        assumeTrue("Import required GGUF",model!=null)
        ActivityScenario.launch(MainActivity::class.java).use { scene->
            lateinit var studio:Studio
            scene.onActivity {
                studio=ViewModelProvider(it)[Studio::class.java]
                studio.load(requireNotNull(model))
            }
            try {
                waitFor{!studio.state.value.busy}
                scene.onActivity {studio.startLan(Random.nextInt(23000,48000),true)}
                waitFor{!studio.lan.state.value.starting}
                assertTrue(studio.lan.state.value.error,studio.lan.state.value.running)
                val client=Client(studio)
                scene.recreate()
                scene.onActivity {
                    assertSame(studio,ViewModelProvider(it)[Studio::class.java])
                    assertTrue(studio.lan.key()==client.token)
                }
                val req=client.chat("星空。".repeat(100)+"\n"+question,true)
                client.begin(req.toString()).use { socket->
                    waitFor(8000){studio.state.value.stage==Stage.LAN}
                    scene.moveToState(Lifecycle.State.CREATED)
                    val response=socket.getInputStream().readBytes().decodeToString()
                    assertTrue(response.startsWith("HTTP/1.1 200 "))
                    assertTrue(response.contains("data: [DONE]"))
                    val answer=response.lineSequence().filter {it.startsWith("data: {")}
                        .mapNotNull {JSONObject(it.substring(6)).getJSONArray("choices").optJSONObject(0)}
                        .joinToString("") {it.getJSONObject("delta").optString("content")}
                    assertTrue(answer,answer.contains("北京"))
                }
                client.request(200)
                scene.moveToState(Lifecycle.State.RESUMED)
                scene.onActivity {
                    assertTrue(studio.lan.state.value.running)
                    assertEquals(1,studio.lan.state.value.completed)
                    assertEquals(model,studio.state.value.loaded)
                }
                Log.i("StellaLinkTest","API activity recreated, HTTPS reply in background, model preserved")
            } finally {studio.stopLan()}
        }
    }

    @Test fun deepSeekTextStream()=host(deep=true) {_,c->
        verifyStream(c,c.chat(question,true))
    }

    private fun agentCycle(c:Client,stream:Boolean,choice:Any,complex:Boolean=false) {
        val schema=JSONObject("""{"type":"object","properties":{"city":{"type":"string","description":"City name in English"}},"required":["city"]}""")
        val tools=if(complex) complexAgentRequest().getJSONArray("tools") else JSONArray().put(JSONObject().put("type","function").put("function",JSONObject()
            .put("name","lookup_weather").put("description","Read the current measured weather and observation code for a city.")
            .put("parameters",schema)))
        val expected=tools.getJSONObject(0).getJSONObject("function").getString("name")
        val body=c.chat("Call $expected for Paris with only the city argument. Then report its temperature and observation code. Do not guess the current weather.",stream)
            .put("max_tokens",256).put("tools",tools).put("tool_choice",choice)
        fun read(body:JSONObject):Pair<JSONObject,String> {
            Log.i("StellaLinkTest","Tool request stream=$stream messages="+body.getJSONArray("messages").length())
            val raw=c.request(200,body.toString())
            Log.i("StellaLinkTest","Tool response received stream=$stream chars="+raw.length)
            if(!stream) {
                val item=JSONObject(raw).getJSONArray("choices").getJSONObject(0)
                return item.getJSONObject("message") to item.getString("finish_reason")
            }
            val content=StringBuilder()
            val calls=sortedMapOf<Int,JSONObject>()
            var reason=""
            val events=raw.lineSequence().filter{it.startsWith("data: ")}.map{it.substring(6)}.toList()
            assertEquals("[DONE]",events.last())
            for(event in events.dropLast(1)) {
                val value=JSONObject(event)
                assertFalse(value.toString(),value.has("error"))
                val item=value.getJSONArray("choices").optJSONObject(0) ?: continue
                if(!item.isNull("finish_reason")) reason=item.getString("finish_reason")
                val delta=item.getJSONObject("delta")
                content.append(delta.optString("content",""))
                val chunks=delta.optJSONArray("tool_calls") ?: continue
                for(i in 0 until chunks.length()) {
                    val chunk=chunks.getJSONObject(i)
                    val index=chunk.getInt("index")
                    val target=calls.getOrPut(index) {JSONObject().put("id","").put("type","function")
                        .put("function",JSONObject().put("name","").put("arguments",""))}
                    if(chunk.has("id")) target.put("id",target.getString("id")+chunk.getString("id"))
                    chunk.optJSONObject("function")?.let {f->
                        val to=target.getJSONObject("function")
                        for(key in listOf("name","arguments")) if(f.has(key)) to.put(key,to.getString(key)+f.getString(key))
                    }
                }
            }
            assertFalse(content.toString(),content.contains("<tool_call") || content.contains("<function=") || content.contains("｜DSML｜"))
            val message=JSONObject().put("role","assistant").put("content",content.toString())
            if(calls.isNotEmpty()) message.put("tool_calls",JSONArray(calls.values.toList()))
            return message to reason
        }
        val (assistant,reason)=read(body)
        assertEquals(assistant.toString(),"tool_calls",reason)
        val calls=assistant.getJSONArray("tool_calls")
        assertEquals(1,calls.length())
        val call=calls.getJSONObject(0)
        assertTrue(call.getString("id").startsWith("call_"))
        assertEquals("function",call.getString("type"))
        val function=call.getJSONObject("function")
        assertEquals(expected,function.getString("name"))
        assertEquals("paris",JSONObject(function.getString("arguments")).getString("city").lowercase())
        if(complex) {
            call.put("cache_control",JSONObject().put("type","ephemeral"))
            function.put("x-client",JSONObject().put("source","agent-fixture"))
        }
        body.getJSONArray("messages").put(assistant).put(JSONObject().put("role","tool")
            .put("tool_call_id",call.getString("id"))
            .put("content","""{"city":"Paris","temperature_c":29,"observation_code":"ZX-731"}"""))
        body.put("tool_choice","none").put("max_tokens",160)
        val (final,finished)=read(body)
        assertEquals("stop",finished)
        assertFalse(final.has("tool_calls"))
        val text=final.getString("content")
        assertTrue(text,text.contains("29") && text.contains("731"))
        Log.i("StellaLinkTest","Tool cycle model="+c.model+" stream="+stream+" choice="+choice+
            " first=tool_calls final="+finished+" answer="+text.take(180))
    }
    @Test fun qwenAgentNonStreaming()=host {_,c->agentCycle(c,false,"auto")}
    @Test fun qwenAgentStreaming()=host {_,c->
        agentCycle(c,true,JSONObject("""{"type":"function","function":{"name":"lookup_weather"}}"""))
    }
    @Test fun qwen35AgentNonStreaming()=host(filename="Qwen3.5-0.8B-BF16.gguf") {_,c->agentCycle(c,false,"required")}
    @Test fun qwen35AgentStreaming()=host(filename="Qwen3.5-0.8B-BF16.gguf") {_,c->agentCycle(c,true,"required")}
    @Test fun complexAgentNonStreaming()=host {_,c->agentCycle(c,false,"required",complex=true)}
    @Test fun complexAgentStreaming()=host {_,c->agentCycle(c,true,"required",complex=true)}
    @Test fun qwen4AgentNonStreaming()=host(filename=qwen4) {_,c->agentCycle(c,false,"required")}
    @Test fun qwen4AgentStreaming()=host(filename=qwen4) {_,c->agentCycle(c,true,"required")}
    @Test fun qwen4CancelResetAndRotate()=host(filename=qwen4) {studio,c->
        // Disconnect during prefill, then prove the next independent request has
        // no stale recurrent/KV/PLE state. Never alter the user's formal package.
        val large=c.chat("This is an irrelevant note. ".repeat(160)+
            "\nCount from one to one hundred.",true).put("max_tokens",256).toString()
        c.begin(large).use {socket->
            assertTrue(socket.getInputStream().bufferedReader().readLine().contains("200 OK"))
            waitFor{studio.state.value.stage==Stage.LAN}
            c.begin(c.chat("Reply exactly OK.").toString()).use {
                waitFor{LanService.live.get()?.queuedCount==1}
                c.request(200)
            }
            waitFor{LanService.live.get()?.queuedCount==0}
        }
        waitFor(15000){!studio.state.value.busy}
        assertEquals(0,studio.lan.state.value.completed)
        val fresh=JSONObject(c.request(200,c.chat("Reply exactly OK.").put("max_tokens",16).toString()))
            .getJSONArray("choices").getJSONObject(0)
        assertEquals("stop",fresh.getString("finish_reason"))
        assertEquals("OK",fresh.getJSONObject("message").getString("content").trim().trimEnd('.','!'))
        assertEquals(1,studio.lan.state.value.completed)
        val oldFingerprint=studio.lan.state.value.fingerprint
        studio.stopLan()
        waitFor{!studio.lan.state.value.enabled}
        runner.runOnMainSync{studio.startLan(c.endpoint.port,true)}
        waitFor{!studio.lan.state.value.starting}
        assertTrue(studio.lan.state.value.error,studio.lan.state.value.running)
        val next=Client(studio)
        assertNotEquals(c.token,next.token)
        assertNotEquals(oldFingerprint,studio.lan.state.value.fingerprint)
        next.request(401,key=c.token)
        next.request(200)
        next.begin(large).use {
            waitFor{studio.state.value.stage==Stage.LAN}
            studio.stopLan()
            waitFor(15000){!studio.state.value.busy}
        }
        assertFalse(studio.lan.state.value.enabled)
        Log.i("StellaLinkTest","Qwen4 disconnect cancel, fresh state, key rotation and stop cancel PASS")
    }
    @Test fun actualTwoRequestsSerializeAndFailureCanRetry()=host {studio,c->
        val first=c.begin(c.chat("Background notes. ".repeat(650)+"\n"+question,true).toString())
        try {
            val reader=first.getInputStream().bufferedReader()
            assertTrue(reader.readLine().contains("200 OK"))
            waitFor{studio.state.value.stage==Stage.LAN}
            c.begin(c.chat(question).toString()).use {second->
                waitFor{LanService.live.get()?.queuedCount==1}
                c.request(200) // A queued inference must not monopolize model discovery.
                val a=reader.readText()
                assertTrue(a.contains("[DONE]"))
                val b=second.getInputStream().readBytes().decodeToString()
                assertTrue(b.take(200),b.startsWith("HTTP/1.1 200 "))
                assertTrue(JSONObject(b.substringAfter("\r\n\r\n")).getJSONArray("choices")
                    .getJSONObject(0).getJSONObject("message").getString("content").isNotBlank())
            }
        } finally {first.close()}
        waitFor{studio.lan.state.value.completed==2 && !studio.state.value.busy}
        val tooLong=c.chat("word ".repeat(9000)).toString()
        assertEquals("context_length_exceeded",JSONObject(c.request(400,tooLong)).getJSONObject("error").getString("code"))
        // No delay, no retry: terminal errors must mean cleanup really completed.
        c.request(200,c.chat(question).toString())
        Log.i("StellaLinkTest","Actual TLS two-request serialization / discovery / failure-immediate-retry PASS")
    }

    @Test fun qwen4QueueCapacityDisconnectAndClose()=host(filename=qwen4) {studio,c->
        val first=c.begin(c.chat("Background notes. ".repeat(600)+"Count to one hundred.",true)
            .put("max_tokens",256).toString())
        val queued=mutableListOf<Socket>()
        try {
            assertTrue(first.getInputStream().bufferedReader().readLine().contains("200 OK"))
            repeat(4) {index->
                queued+=c.begin(c.chat("Reply exactly OK.",true).toString())
                waitFor{LanService.live.get()?.queuedCount==index+1}
            }
            val rejected=JSONObject(c.request(429,c.chat("Reply exactly OK.",true).toString()))
            assertEquals("engine_busy",rejected.getJSONObject("error").getString("code"))
            c.request(200)
            queued.removeAt(1).close()
            waitFor{LanService.live.get()?.queuedCount==3}
            queued+=c.begin(c.chat("Reply exactly OK.",true).toString())
            waitFor{LanService.live.get()?.queuedCount==4}
            assertEquals(0,studio.lan.state.value.completed)
            runner.runOnMainSync {studio.unload()}
            for(socket in queued) {
                val response=socket.getInputStream().readBytes().decodeToString()
                assertTrue(response.take(200),response.startsWith("HTTP/1.1 503 "))
                assertEquals("unavailable",JSONObject(response.substringAfter("\r\n\r\n"))
                    .getJSONObject("error").getString("code"))
            }
            waitFor(15000){!studio.state.value.busy}
            assertEquals(0,studio.lan.state.value.completed)
            assertNull(studio.state.value.loaded)
            Log.i("StellaLinkTest","Qwen4 actual TLS queue full / disconnect frees slot / discovery / close-503 PASS")
        } finally {first.close();queued.forEach {it.close()}}
    }
    @Test fun deepSeekAgentNonStreaming()=host(deep=true) {_,c->agentCycle(c,false,"required")}
    @Test fun deepSeekAgentStreaming()=host(deep=true) {_,c->agentCycle(c,true,"required")}

    /** Explicit USB-paired integration test only. The ephemeral HTTPS session is
     * delivered to the authorized ADB client in memory. Never print that status.
     * The chat itself must come from another device, on the LAN address. */
    @Test fun pairedClient() {
        assumeTrue(InstrumentationRegistry.getArguments().getString("paired")=="yes")
        host {studio,client->
            val ticket=JSONObject().put("url",client.endpoint.toString()).put("key",client.token)
                .put("model",client.model).put("sha256",studio.lan.state.value.fingerprint)
                .put("certificate",requireNotNull(studio.lan.pem()))
            runner.sendStatus(81,Bundle().apply {
                putString("ephemeral",Base64.encodeToString(ticket.toString().toByteArray(),Base64.NO_WRAP))
            })
            waitFor(65000){studio.lan.state.value.external && studio.lan.state.value.completed==1}
        }
    }

    /** Four Chat Completions requests from a real OpenAI SDK client: two full cycles. */
    @Test fun pairedAgentClient() {
        assumeTrue(InstrumentationRegistry.getArguments().getString("paired_agent")=="yes")
        val useQwen4=InstrumentationRegistry.getArguments().getString("agent_qwen4")=="yes"
        host(filename=if(useQwen4) qwen4 else small) {studio,client->
            val ticket=JSONObject().put("url",client.endpoint.toString()).put("key",client.token)
                .put("model",client.model).put("sha256",studio.lan.state.value.fingerprint)
                .put("certificate",requireNotNull(studio.lan.pem()))
            runner.sendStatus(81,Bundle().apply {
                putString("ephemeral",Base64.encodeToString(ticket.toString().toByteArray(),Base64.NO_WRAP))
            })
            waitFor(if(useQwen4) 900000 else 240000){studio.lan.state.value.external && studio.lan.state.value.completed==4}
        }
    }
}
