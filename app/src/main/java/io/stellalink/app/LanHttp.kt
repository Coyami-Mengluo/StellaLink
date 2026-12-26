package io.stellalink.app

import android.os.SystemClock
import android.util.Log
import org.json.JSONObject
import java.io.BufferedInputStream
import java.io.EOFException
import java.io.IOException
import java.net.Socket
import java.net.SocketTimeoutException
import java.util.Locale
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.CountDownLatch
import java.util.concurrent.locks.ReentrantLock
import javax.net.ssl.SSLSocket
import kotlin.concurrent.withLock

internal fun keyRevoked()=ApiFault(401,"invalid_api_key","访问密钥已重置，请使用新密钥。")
internal class CacheDelivery {
    private enum class State { PENDING, DELIVERED, FAILED }
    @Volatile private var state=State.PENDING
    val failed get()=state==State.FAILED
    val reusable get()=state==State.DELIVERED
    // Only the owning HTTP writer transitions this once. A pending terminal
    // response cannot authorize reuse by an already queued request.
    fun finish(delivered:Boolean) {state=if(delivered) State.DELIVERED else State.FAILED}
}
internal sealed interface ApiDelta {
    data class Text(val value:String):ApiDelta
    data class Tool(val call:ApiToolCall,val index:Int):ApiDelta
    data object Start:ApiDelta
    data object Heartbeat:ApiDelta
    data object End:ApiDelta
}
internal class ApiCall(val host:LanHost,val request:ApiChat,val peerIp:String="",val keyVersion:Int=host.keyVersion) {
    val delivery=CacheDelivery()
    val admission=CountDownLatch(1)
    @Volatile var admitted=false
    @Volatile var admissionFailure:ApiFault?=null
    @Volatile var transport:Socket?=null
    private val number=sequence.incrementAndGet()
    private val acceptedAt=SystemClock.elapsedRealtime()
    @Volatile var processed=0
    @Volatile var total=0
    @Volatile var generated=0
    // Diagnostics deliberately exclude prompts, tool names/arguments, credentials,
    // model paths and peer addresses. IDs are process-local, not user identifiers.
    fun trace(event:String,detail:String="") {
        Log.i("StellaLinkLAN","request=$number event=$event elapsed_ms=${SystemClock.elapsedRealtime()-acceptedAt}"+
            " done=$done cancelled=$cancelled progress=$processed/$total generated=$generated $detail")
    }
    fun busyDetail()="先前 API 请求仍在"+(if(cancelled) "取消并清理" else if(!started) "准备输入" else
        if(total>processed) "处理输入（$processed/$total token）" else "生成回复")+"，请稍后重试。"
    private companion object {val sequence=AtomicLong()}
    // One writer per connection. State changes must wake it even if there is
    // no token to send. Control signals never occupy a slot in the data queue.
    private val outputLock=ReentrantLock()
    private val changed=outputLock.newCondition()
    private val chunks=ArrayDeque<ApiDelta>()
    private val body=if(request.streaming) null else StringBuilder()
    @Volatile var cancelled=false
        set(value) {outputLock.withLock {field=value;changed.signal()}}
    @Volatile var started=false
        set(value) {outputLock.withLock {field=value;if(request.streaming) changed.signal()}}
    @Volatile var done=false
        set(value) {outputLock.withLock {field=value;changed.signal()}}
    @Volatile var match=false
    @Volatile var result:Metrics?=null
    @Volatile var failure:ApiFault?=null
    @Volatile var toolFormat=ToolFormat.QWEN
    @Volatile var calls:List<ApiToolCall> = emptyList()
        private set
    // Parser belongs to the producing work thread. Validate complete output
    // before cache commit/lease release; socket writers only consume deltas.
    private val parser by lazy(LazyThreadSafetyMode.NONE) {ToolOutput(request.tools,toolFormat,{part->
        if(body!=null) {
            if(part.length>16*MiB-body.length) throw ApiFault(413,"output_too_large","单次回复过大，请使用流式请求。")
            body.append(part)
        } else enqueue(ApiDelta.Text(part))
    },{call,index->if(request.streaming) enqueue(ApiDelta.Tool(call,index))})}
    private fun enqueue(part:ApiDelta)=outputLock.withLock {
        if(cancelled || chunks.size>=256) {
            cancelled=true
            throw ApiFault(503,"client_too_slow","客户端读取过慢或已断开。")
        }
        chunks.addLast(part)
        changed.signal()
    }
    // A non-streaming body is built once on the producer. The volatile done
    // flag publishes the finished text and tool calls to the HTTP writer.
    fun responseText():String {
        check(done && !request.streaming)
        return requireNotNull(body).toString()
    }
    fun awaitOutput(eventsOpen:Boolean,heartbeatMs:Long=8000):ApiDelta=outputLock.withLock {
        var nanos=TimeUnit.MILLISECONDS.toNanos(heartbeatMs)
        while(chunks.isEmpty() && !cancelled && !done && !(request.streaming && started && !eventsOpen)) {
            if(!eventsOpen) changed.await()
            else if(nanos<=0) return@withLock ApiDelta.Heartbeat
            else nanos=changed.awaitNanos(nanos)
        }
        when {
            cancelled || (done && failure!=null) -> ApiDelta.End
            request.streaming && started && !eventsOpen -> ApiDelta.Start
            chunks.isNotEmpty() -> chunks.removeFirst()
            else -> ApiDelta.End
        }
    }
    fun offer(part:String)=parser.push(part)
    fun finishOutput() {
        parser.push("",final=true)
        request.tools.verify(parser.calls)
        calls=parser.calls.toList()
    }
}

// One request per connection. No general file serving, proxies, pipelining,
// form inputs or browser-origin access. Both routes require the same bearer key.
internal class LanHttp(private val server:LanHost,private val socket:Socket) {
    private val input by lazy { BufferedInputStream(socket.getInputStream(),8192) }
    private var sentHeaders=false
    private var eventStream=false
    private var layerPlan:LayerPlan?=null
    private var left=16384
    private fun line():String {
        val line=StringBuilder()
        while(left-->0) {
            val c=input.read()
            if(c<0) throw EOFException()
            if(c==13 && input.read()==10) {left--;return line.toString()}
            if(c !in 32..126) invalid("HTTP 头格式错误。")
            line.append(c.toChar())
        }
        throw ApiFault(431,"headers_too_large","HTTP 头过长。")
    }
    private fun request():Pair<Int,ApiChat?> {
        val request=line().split(' ')
        if(request.size!=3 || request[2] !in listOf("HTTP/1.0","HTTP/1.1")) invalid("请使用 HTTP/1.1。")
        val headers=HashMap<String,String>()
        while(true) {
            val line=line()
            if(line.isEmpty()) break
            val colon=line.indexOf(':')
            if(colon<=0 || headers.size>=80) invalid("HTTP 头无效。")
            val key=line.substring(0,colon).lowercase(Locale.ROOT)
            if(key.any{it !in 'a'..'z' && it !in '0'..'9' && it!='-' && it!='_'} ||
                headers.put(key,line.substring(colon+1).trim())!=null) invalid("HTTP 头重复或无效。")
        }
        if(headers["host"]!=server.authority || "origin" in headers ||
            "forwarded" in headers || headers.keys.any{it.startsWith("x-forwarded-")})
            throw ApiFault(403,"forbidden","请通过手机显示的地址直接连接。")
        val auth=headers["authorization"].orEmpty()
        val keyVersion=(if(auth.startsWith("Bearer ",true)) server.authenticate(auth.substring(7)) else null)
            ?: throw ApiFault(401,"invalid_api_key","请检查手机显示的 API 密钥。")
        if("transfer-encoding" in headers || "content-encoding" in headers)
            invalid("请发送带 Content-Length 的未压缩请求。")
        val path=request[1].removeSuffix("/")
        if(server.worker!=null) {
            if(path!=LayerPlan.PATH || socket !is SSLSocket)
                throw ApiFault(404,"not_found","此端口仅处理 HTTPS 分层请求。")
            if(request[0]!="GET" || request[2]!="HTTP/1.1") invalid("请使用 HTTP/1.1 协同协议。")
            layerPlan=LayerPlan.parse(headers)
            return keyVersion to null
        }
        val method=when(path) {
            "/v1/models" -> "GET"
            "/v1/chat/completions" -> "POST"
            else -> throw ApiFault(404,"not_found","接口不存在。")
        }
        if(method!=request[0]) throw ApiFault(405,"method_not_allowed","请求方法错误。")
        val length=headers["content-length"] ?: "0"
        val size=length.toLongOrNull()
        if(length.any{it !in '0'..'9'} || size==null || size<0) invalid("Content-Length 无效。")
        if(method=="GET") {
            if(size!=0L) invalid("模型列表不接受请求体。")
            return keyVersion to null
        }
        if(size==0L) throw ApiFault(411,"length_required","请指定请求长度。")
        if(size>8*MiB) throw ApiFault(413,"request_too_large","请求体超过 8 MiB。")
        if(headers["content-type"]?.substringBefore(';')?.trim()?.lowercase(Locale.ROOT)!="application/json")
            throw ApiFault(415,"unsupported_media_type","Content-Type 应为 application/json。")
        headers["expect"]?.let {
            if(!it.equals("100-continue",true)) invalid("不支持该 Expect 请求。")
            write("HTTP/1.1 100 Continue\r\n\r\n")
        }
        val body=ByteArray(size.toInt())
        var offset=0
        while(offset<body.size) {
            val n=input.read(body,offset,body.size-offset)
            if(n<0) throw EOFException()
            offset+=n
        }
        if(!server.validGeneration(keyVersion)) throw keyRevoked()
        return keyVersion to ApiChat.parse(body,server.model)
    }

    private fun write(bytes:ByteArray) {
        val timeout=server.deadline(socket,15)
        try {
            socket.getOutputStream().apply {write(bytes);flush()}
        } finally { timeout.cancel(false) }
    }
    private fun write(text:String)=write(text.toByteArray())
    private fun headers(code:Int,type:String,length:Int?=null) {
        val name=when(code) {
            200->"OK";400->"Bad Request";401->"Unauthorized";403->"Forbidden";404->"Not Found"
            405->"Method Not Allowed";408->"Request Timeout";411->"Length Required";413->"Payload Too Large"
            415->"Unsupported Media Type";429->"Too Many Requests";431->"Request Header Fields Too Large"
            409->"Conflict";422->"Unprocessable Entity"
            502->"Bad Gateway";503->"Service Unavailable";else->"Internal Server Error"
        }
        sentHeaders=true
        write(buildString {
            append("HTTP/1.1 ").append(code).append(" ").append(name).append("\r\n")
            append("Content-Type: ").append(type).append("; charset=utf-8\r\n")
            append("Connection: close\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\n")
            if(code==401) append("WWW-Authenticate: Bearer realm=\"StellaLink\"\r\n")
            if(code==429) append("Retry-After: 2\r\n")
            if(length!=null) append("Content-Length: ").append(length).append("\r\n")
            append("\r\n")
        })
    }
    private fun json(body:JSONObject,status:Int=200) {
        val bytes=body.toString().toByteArray()
        headers(status,"application/json",bytes.size)
        write(bytes)
    }
    private fun event(data:Any) = write("data: "+data+"\n\n")
    private fun problem(fault:ApiFault) {
        if(!sentHeaders) json(fault.json(),fault.status)
        else if(eventStream) {event(fault.json());event("[DONE]")}
    }

    fun serve() {
        val deadline=server.deadline(socket,24)
        try {
            socket.soTimeout=10000
            socket.tcpNoDelay=true
            if(socket is SSLSocket) socket.startHandshake()
            val (keyVersion,req)=request()
            deadline.cancel(false)
            if(server.closed) return
            if(!server.validGeneration(keyVersion)) throw keyRevoked()
            val worker=server.worker
            if(worker!=null) {
                worker.serve(server,socket,keyVersion,requireNotNull(layerPlan),input,
                    {response->sentHeaders=true;write(response)},::write)
                return
            }
            if(req==null) {
                json(modelList(server.model,server.created))
                return
            }
            stream(ApiCall(server,req,socket.inetAddress?.hostAddress.orEmpty(),keyVersion))
        } catch(e:ApiFault) {problem(e)}
        catch(_:SocketTimeoutException) {problem(ApiFault(408,"timeout","请求超时。"))}
        catch(_:IOException) { /* peer disconnected or TLS negotiation failed */ }
        catch(_:Exception) {problem(ApiFault(500,"server_error","无法完成请求。"))}
        finally { deadline.cancel(false) }
    }

    private fun stream(job:ApiCall) {
        job.transport=socket
        // Body has been read exactly to Content-Length. A subsequent read is
        // blocked on a live HTTP client; EOF/IO failure is a real disconnect.
        socket.soTimeout=0
        server.watchDisconnect(job,input)
        // Cover every allocation after admission, including parser setup.
        var delivered=false
        try {server.acceptJob(job);delivered=streamAccepted(job)}
        finally {
            job.delivery.finish(delivered)
            if(!delivered && job.admitted) server.cacheInvalidated()
            if(!job.done) server.cancelJob(job)
            server.finish(job)
        }
    }
    private fun streamAccepted(job:ApiCall):Boolean {
        val request=job.request
        val answer=ApiAnswer(server.model)
        fun authorized() {if(!server.validGeneration(job.keyVersion)) throw keyRevoked()}
        fun openEvents() {
            authorized()
            if(eventStream) return
            headers(200,"text/event-stream")
            eventStream=true
            event(answer.message("",first=true,report=request.usage))
        }
        try {
            while(true) {
                val next=job.awaitOutput(eventStream)
                if(server.closed) return false
                authorized()
                if(job.cancelled) return false
                // The native reset/cleanup must finish before a retryable terminal
                // error is visible. In-flight failures are not yet engine completion.
                if(job.done) job.failure?.let {throw it}
                when(next) {
                    ApiDelta.Start -> openEvents()
                    ApiDelta.Heartbeat -> write(": keep-alive\n\n")
                    ApiDelta.End -> break
                    is ApiDelta.Text -> {
                        openEvents();event(answer.message(next.value,report=request.usage))
                    }
                    is ApiDelta.Tool -> {
                        openEvents();event(answer.message(report=request.usage,calls=listOf(next.call),callIndex=next.index))
                    }
                }
            }
            job.failure?.let { throw it }
            val stats=job.result ?: unavailable()
            if(!server.validGeneration(job.keyVersion)) throw keyRevoked()
            val calls=job.calls
            val reason=if(calls.isNotEmpty()) "tool_calls" else if(stats.eos || stats.stopped || job.match) "stop" else "length"
            // An Agent may send the next tool round immediately on finish_reason,
            // before [DONE] or socket EOF. Do not retain the engine lease while
            // writing the terminal response after inference and reset are done.
            server.finish(job)
            if(request.streaming) {
                openEvents()
                authorized();event(answer.message(finish=reason,report=request.usage))
                if(request.usage) {authorized();event(answer.message(stats=stats))}
                authorized();event("[DONE]")
            } else {
                authorized()
                json(answer.message(job.responseText().takeUnless{it.isEmpty() && calls.isNotEmpty()},
                    finish=reason,stats=stats,stream=false,calls=calls))
            }
            server.completed(socket.inetAddress!=socket.localAddress)
            return true
        } finally {
            if(job.done) server.finish(job)
        }
    }
}
