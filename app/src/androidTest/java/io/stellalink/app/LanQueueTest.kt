package io.stellalink.app

import android.app.Application
import android.os.SystemClock
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import java.io.BufferedReader
import java.net.InetAddress
import java.net.InetSocketAddress
import java.net.ServerSocket
import java.net.Socket
import java.util.concurrent.FutureTask
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.TimeUnit
import kotlin.concurrent.thread
import javax.net.ssl.SSLSocket
import okhttp3.tls.HandshakeCertificates
import okhttp3.tls.HeldCertificate

/** Fake engine admission only. No model, user history, foreground service or LAN network required. */
@RunWith(AndroidJUnit4::class)
class LanQueueTest {
    private val app=InstrumentationRegistry.getInstrumentation().targetContext.applicationContext as Application
    private fun body(stream:Boolean=false,text:String="Synthetic fixture")=JSONObject()
        .put("model","test").put("stream",stream).put("messages",JSONArray()
            .put(JSONObject().put("role","user").put("content",text)))

    private class Fixture(app:Application,timeout:Long=10_000):AutoCloseable {
        val admissions=LinkedBlockingQueue<ApiCall>()
        val cancellations=LinkedBlockingQueue<ApiCall>()
        @Volatile var reject:ApiCall?=null
        val host=LanHost(LanAccess(app,{call->
            if(call===reject) throw ApiFault(503,"unavailable","Synthetic admission failure")
            admissions.add(call)
        },{call->cancellations.add(call)}),"test",22001,false,queueTimeoutMs=timeout)
        fun call(text:String="Synthetic fixture")=ApiCall(host,ApiChat.parse(JSONObject().put("model","test")
            .put("messages",JSONArray().put(JSONObject().put("role","user").put("content",text)))
            .toString().toByteArray(),"test"))
        fun admission():ApiCall=checkNotNull(admissions.poll(5,TimeUnit.SECONDS)) {"Expected admission"}.also {
            assertTrue("Admission not published",it.admission.await(5,TimeUnit.SECONDS))
        }
        fun complete(call:ApiCall) {call.done=true;host.finish(call)}
        fun active():ApiCall=call().also {host.acceptJob(it);assertSame(it,admission())}
        fun rotate()=host.updateSecret("fixture-new-secret-${host.keyVersion+1}")?.let{cancellations.add(it)}
        override fun close() {host.close()}
    }
    private fun waitFor(message:String,test:()->Boolean) {
        val deadline=SystemClock.elapsedRealtime()+5000
        while(!test()) {
            assertTrue(message,SystemClock.elapsedRealtime()<deadline)
            SystemClock.sleep(5)
        }
    }
    private fun pending(f:Fixture,call:ApiCall,count:Int):FutureTask<Result<Unit>> {
        val task=FutureTask {runCatching {f.host.acceptJob(call)}}
        thread(name="Queue-test-admission",isDaemon=true) {task.run()}
        waitFor("Expected $count queued requests") {f.host.queuedCount==count}
        return task
    }
    private fun result(task:FutureTask<Result<Unit>>):Result<Unit> = task.get(5,TimeUnit.SECONDS)
    private fun rejected(result:Result<Unit>,status:Int,code:String) {
        val error=result.exceptionOrNull()
        assertTrue("Expected ApiFault, got $error",error is ApiFault)
        val fault=error as ApiFault
        assertEquals(status,fault.status);assertEquals(code,fault.code)
    }

    @Test fun fifoFourWaitingAndFifthRejected()=Fixture(app).use {f->
        val first=f.active()
        val waiting=List(4){f.call("Fixture $it")}
        val tasks=waiting.mapIndexed {i,call->pending(f,call,i+1)}
        rejected(runCatching {f.host.acceptJob(f.call())},429,"engine_busy")
        assertEquals(4,f.host.queuedCount);assertTrue(f.admissions.isEmpty())
        f.complete(first)
        waiting.forEachIndexed {i,call->
            assertSame(call,f.admission())
            assertTrue(result(tasks[i]).isSuccess)
            assertEquals(3-i,f.host.queuedCount)
            assertTrue(f.admissions.isEmpty())
            f.complete(call)
        }
        f.complete(f.active())
    }

    @Test fun queueDeadlineReleasesSlotWithoutExecuting()=Fixture(app,500).use {f->
        val first=f.active()
        val expired=f.call()
        val task=pending(f,expired,1)
        rejected(result(task),429,"engine_busy")
        assertTrue(expired.done);assertEquals(0,f.host.queuedCount);assertTrue(f.admissions.isEmpty())
        // Avoid a timer race by immediately handing off a newly waiting call.
        val next=f.call();val nextTask=pending(f,next,1)
        f.complete(first)
        assertSame(next,f.admission());assertTrue(result(nextTask).isSuccess)
        f.complete(next)
    }

    @Test fun cancelledActiveKeepsLeaseUntilNativeCompletion()=Fixture(app).use {f->
        val first=f.active();val next=f.call();val task=pending(f,next,1)
        f.host.cancelJob(first)
        assertSame(first,f.cancellations.poll(5,TimeUnit.SECONDS));assertTrue(first.cancelled)
        // HTTP finally may run while native cleanup is still executing.
        f.host.finish(first)
        assertFalse(task.isDone);assertEquals(1,f.host.queuedCount);assertTrue(f.admissions.isEmpty())
        f.complete(first)
        assertSame(next,f.admission());assertTrue(result(task).isSuccess)
        // Late close of the old socket must never cancel the next request.
        f.host.cancelJob(first);assertFalse(next.cancelled)
        f.complete(next)
    }

    @Test fun closeWakesQueuedRequestsWithoutExecutingThem()=Fixture(app).use {f->
        val first=f.active();val waiting=List(4){f.call()}
        val tasks=waiting.mapIndexed{i,call->pending(f,call,i+1)}
        f.host.close()
        tasks.forEach {rejected(result(it),503,"unavailable")}
        assertTrue(waiting.all{it.done && !it.admitted})
        assertEquals(0,f.host.queuedCount);assertTrue(f.admissions.isEmpty())
        assertSame(first,f.cancellations.poll(5,TimeUnit.SECONDS))
        f.complete(first)
        rejected(runCatching{f.host.acceptJob(f.call())},503,"unavailable")
    }

    @Test fun rejectedAdmissionHandsOffToNextLiveRequest()=Fixture(app).use {f->
        val first=f.active();val bad=f.call();val next=f.call();f.reject=bad
        val badTask=pending(f,bad,1);val nextTask=pending(f,next,2)
        f.complete(first)
        rejected(result(badTask),503,"unavailable")
        assertTrue(bad.done);assertFalse(bad.admitted)
        assertSame(next,f.admission());assertTrue(result(nextTask).isSuccess)
        f.complete(next)
        f.complete(f.active())
    }

    /** Run the real HTTP parser and peer watcher over loopback, without a LAN service. */
    private class Peer(val client:Socket,private val served:java.util.concurrent.Future<*>,private val held:ByteArray?=null):AutoCloseable {
        val reader:BufferedReader by lazy {client.getInputStream().bufferedReader(Charsets.UTF_8)}
        fun all():String=reader.readText()
        fun sendBody()=client.getOutputStream().apply{write(requireNotNull(held));flush()}
        override fun close() {
            runCatching{client.close()}
            served.get(5,TimeUnit.SECONDS)
        }
    }
    private fun peer(f:Fixture,request:JSONObject,tls:Boolean=false,holdBody:Boolean=false):Peer {
        val loop=InetAddress.getByName("127.0.0.1")
        val cert=if(tls) HeldCertificate.Builder().commonName("Queue fixture").addSubjectAlternativeName("127.0.0.1").build() else null
        val serverTls=cert?.let {HandshakeCertificates.Builder().heldCertificate(it).build()}
        val clientTls=cert?.let {HandshakeCertificates.Builder().addTrustedCertificate(it.certificate).build()}
        val listener=serverTls?.sslContext()?.serverSocketFactory?.createServerSocket(0,1,loop) ?: ServerSocket(0,1,loop)
        val client=clientTls?.sslSocketFactory()?.createSocket() ?: Socket()
        try {
            client.soTimeout=5000;client.connect(InetSocketAddress(loop,listener.localPort),2000)
            val server=listener.accept()
            // Use production worker registration and graceful-close lifecycle.
            // A fake untracked worker can outlive the host timer and truncate 503.
            val served=requireNotNull(f.host.serveConnectedPeer(server))
            if(client is SSLSocket) {
                client.sslParameters=client.sslParameters.apply{endpointIdentificationAlgorithm="HTTPS"}
                client.startHandshake()
            }
            val bytes=request.toString().toByteArray()
            val head="POST /v1/chat/completions HTTP/1.1\r\nHost: ${f.host.authority}\r\n"+
                "Authorization: Bearer ${f.host.secret()}\r\nContent-Type: application/json\r\n"+
                "Content-Length: ${bytes.size}\r\n"+(if(holdBody) "Expect: 100-continue\r\n" else "")+"Connection: close\r\n\r\n"
            client.getOutputStream().apply{write(head.toByteArray());if(!holdBody) write(bytes);flush()}
            return Peer(client,served,bytes.takeIf{holdBody})
        } catch(e:Throwable) {client.close();throw e}
        finally {listener.close()}
    }

    private fun rawError(raw:String,status:Int,code:String) {
        assertTrue(raw.take(120),raw.startsWith("HTTP/1.1 $status "))
        assertFalse(raw.contains("HTTP/1.1 200"));assertFalse(raw.contains("text/event-stream"))
        assertEquals(code,JSONObject(raw.substringAfter("\r\n\r\n")).getJSONObject("error").getString("code"))
    }

    @Test fun rotateRevokesOldQueuedAndSlowBodyButNewWaitsForCleanup()=Fixture(app).use {f->
        val first=f.active()
        val old=f.host.secret();val generation=requireNotNull(f.host.authenticate(old))
        val stale=f.call()
        val waiting=List(3){f.call()};val tasks=waiting.mapIndexed{i,c->pending(f,c,i+1)}
        peer(f,body(true),tls=true).use {p->
            waitFor("Expected fourth queued old-key request"){f.host.queuedCount==4}
            peer(f,body(true),tls=true,holdBody=true).use {slow->
                assertEquals("HTTP/1.1 100 Continue",slow.reader.readLine());assertEquals("",slow.reader.readLine())
                f.rotate()
                assertEquals(null,f.host.authenticate(old));assertEquals(generation+1,f.host.authenticate(f.host.secret()))
                tasks.forEach {rejected(result(it),401,"invalid_api_key")}
                rawError(p.all(),401,"invalid_api_key")
                slow.sendBody();rawError(slow.all(),401,"invalid_api_key")
                rejected(runCatching{f.host.acceptJob(stale)},401,"invalid_api_key")
                assertEquals(0,f.host.queuedCount);assertSame(first,f.cancellations.poll(5,TimeUnit.SECONDS))
                assertTrue(first.cancelled);assertTrue(f.admissions.isEmpty())
            }
        }
        val next=f.call();val task=pending(f,next,1)
        f.host.finish(first);assertFalse(task.isDone)
        f.complete(first);assertSame(next,f.admission());assertTrue(result(task).isSuccess);f.complete(next)
    }

    @Test fun unfinishedOrFailedDeliveryCannotAuthorizePrefixReuse() {
        val pending=CacheDelivery()
        assertFalse(pending.reusable);assertFalse(pending.failed)
        pending.finish(false);assertFalse(pending.reusable);assertTrue(pending.failed)
        val delivered=CacheDelivery();delivered.finish(true)
        assertTrue(delivered.reusable);assertFalse(delivered.failed)
    }

    // The writer must wake without relying on token arrival or a short polling
    // deadline. The timeout is only a deadlock guard, not a performance target.
    private fun waitingWriter(call:ApiCall,eventsOpen:Boolean=false):FutureTask<ApiDelta> {
        val task=FutureTask {call.awaitOutput(eventsOpen,60_000)}
        val waiter=thread(name="Queue-test-writer",isDaemon=true) {task.run()}
        waitFor("Writer did not enter the condition wait") {
            waiter.state==Thread.State.WAITING || waiter.state==Thread.State.TIMED_WAITING
        }
        return task
    }

    @Test fun startHeartbeatEmptyCompletionAndCancelWakeWithoutText()=Fixture(app).use {f->
        fun stream()=ApiCall(f.host,ApiChat.parse(body(true).toString().toByteArray(),"test"))
        val empty=stream()
        val beforeStart=waitingWriter(empty)
        empty.started=true
        assertSame(ApiDelta.Start,beforeStart.get(5,TimeUnit.SECONDS))
        assertSame(ApiDelta.Heartbeat,empty.awaitOutput(true,0))
        val beforeEnd=waitingWriter(empty,true)
        empty.finishOutput()
        empty.done=true
        assertSame(ApiDelta.End,beforeEnd.get(5,TimeUnit.SECONDS))
        val cancelled=stream()
        val beforeCancel=waitingWriter(cancelled)
        cancelled.cancelled=true
        assertSame(ApiDelta.End,beforeCancel.get(5,TimeUnit.SECONDS))
        assertFalse(cancelled.done)
    }

    @Test fun fullStreamDrainsInOrderWithNoControlSlotLost()=Fixture(app).use {f->
        val call=ApiCall(f.host,ApiChat.parse(body(true).toString().toByteArray(),"test"))
        call.started=true
        repeat(256) {call.offer(it.toString())}
        call.finishOutput()
        call.done=true
        assertSame(ApiDelta.Start,call.awaitOutput(false))
        repeat(256) {assertEquals(ApiDelta.Text(it.toString()),call.awaitOutput(true,0))}
        assertSame(ApiDelta.End,call.awaitOutput(true,0))
        val saturated=ApiCall(f.host,call.request)
        repeat(256) {saturated.offer("x")}
        rejected(runCatching {saturated.offer("excess")},503,"client_too_slow")
        assertTrue(saturated.cancelled)
        assertSame(ApiDelta.End,saturated.awaitOutput(true,0))
    }

    @Test fun nonstreamAggregatesWithoutFillingStreamingQueue()=Fixture(app).use {f->
        val call=f.call()
        val waiting=waitingWriter(call)
        call.started=true
        repeat(4096) {call.offer("星。")}
        call.finishOutput()
        assertFalse(waiting.isDone)
        assertFalse(call.cancelled)
        assertThrows(IllegalStateException::class.java) {call.responseText()}
        call.done=true
        assertSame(ApiDelta.End,waiting.get(5,TimeUnit.SECONDS))
        assertEquals("星。".repeat(4096),call.responseText())
    }

    @Test fun nonstreamToolResponseKeepsCallsAndNullContent()=Fixture(app).use {f->
        peer(f,toolBody().put("stream",false)).use {p->
            finishResponse(f.admission(),tool=true)
            val raw=p.all()
            assertTrue(raw.startsWith("HTTP/1.1 200 OK"))
            val choice=JSONObject(raw.substringAfter("\r\n\r\n")).getJSONArray("choices").getJSONObject(0)
            assertEquals("tool_calls",choice.getString("finish_reason"))
            val message=choice.getJSONObject("message")
            assertTrue(message.isNull("content"))
            assertEquals("lookup",message.getJSONArray("tool_calls").getJSONObject(0)
                .getJSONObject("function").getString("name"))
        }
    }

    @Test fun toolPolicyFailureExistsBeforeEngineCompletion()=Fixture(app).use {f->
        val request=ApiChat.parse(toolBody().toString().toByteArray(),"test")
        val bad=ApiCall(f.host,request)
        bad.offer("ordinary text")
        rejected(runCatching{bad.finishOutput()},502,"tool_choice_not_satisfied")
        assertTrue(bad.calls.isEmpty());assertFalse(bad.done)
    }

    @Test fun queuedTlsSseCloseIs503BeforeAny200()=Fixture(app).use {f->
        val first=f.active()
        peer(f,body(true),tls=true).use {p->
            waitFor("TLS SSE not queued"){f.host.queuedCount==1}
            f.host.close()
            rawError(p.all(),503,"unavailable")
            assertTrue(f.admissions.isEmpty());assertEquals(0,f.host.queuedCount)
        }
        f.complete(first)
    }

    @Test fun queuedTlsSseTimeoutIsRaw429WithoutRetry()=Fixture(app,500).use {f->
        val first=f.active()
        peer(f,body(true),tls=true).use {p->
            waitFor("TLS SSE not queued"){f.host.queuedCount==1}
            val raw=p.all();rawError(raw,429,"engine_busy")
            assertTrue(raw.contains("Retry-After: 2",true))
            assertTrue(f.admissions.isEmpty());assertEquals(0,f.host.queuedCount)
        }
        f.complete(first)
    }

    @Test fun fullTlsQueueIsRaw429WithoutRetry()=Fixture(app).use {f->
        val first=f.active();val waiting=List(4){f.call()}
        val tasks=waiting.mapIndexed{i,c->pending(f,c,i+1)}
        peer(f,body(true),tls=true).use {p->rawError(p.all(),429,"engine_busy")}
        assertEquals(4,f.host.queuedCount);assertTrue(f.admissions.isEmpty())
        f.host.close();tasks.forEach{rejected(result(it),503,"unavailable")}
        f.complete(first)
    }

    @Test fun realQueuedPeerDisconnectImmediatelyReleasesSlot()=Fixture(app).use {f->
        val first=f.active()
        peer(f,body()).use {p->
            waitFor("HTTP request not queued") {f.host.queuedCount==1}
            p.client.close()
            waitFor("Disconnected queued request retained") {f.host.queuedCount==0}
        }
        assertTrue(f.admissions.isEmpty());assertTrue(f.cancellations.isEmpty())
        val next=f.call();val task=pending(f,next,1)
        f.complete(first)
        assertSame(next,f.admission());assertTrue(result(task).isSuccess)
        f.complete(next)
    }

    private fun finishResponse(call:ApiCall,tool:Boolean=false) {
        call.started=true
        call.offer(if(tool) "<tool_call>{\"name\":\"lookup\",\"arguments\":{}}</tool_call>" else "OK")
        call.finishOutput()
        call.result=Metrics(8,0,1,1.0,1.0,0.0,0,0,0,0,false,true,0,0)
        call.done=true
        // Deliberately do NOT call host.finish here: the HTTP terminal path itself
        // must release a completed lease before exposing finish_reason/body to the client.
    }
    private fun toolBody():JSONObject=body(true).put("tool_choice","required")
        .put("tools",JSONArray().put(JSONObject().put("type","function").put("function",JSONObject()
            .put("name","lookup").put("parameters",JSONObject().put("type","object")))))

    @Test fun terminalSseFinishAllowsImmediateNextToolRound()=Fixture(app,1000).use {f->
        peer(f,toolBody()).use {p->
            val first=f.admission();finishResponse(first,true)
            var tool:JSONObject?=null
            while(true) {
                val line=checkNotNull(p.reader.readLine()) {"Missing terminal SSE frame"}
                if(!line.startsWith("data: {")) continue
                val choice=JSONObject(line.substringAfter("data: ")).getJSONArray("choices").getJSONObject(0)
                choice.getJSONObject("delta").optJSONArray("tool_calls")?.getJSONObject(0)?.let{tool=it}
                if(choice.optString("finish_reason")=="tool_calls") break
            }
            val emitted=requireNotNull(tool)
            val callId=emitted.getString("id")
            val nextBody=toolBody().put("stream",false).put("tool_choice","none")
            nextBody.getJSONArray("messages")
                .put(JSONObject().put("role","assistant").put("tool_calls",JSONArray().put(emitted)))
                .put(JSONObject().put("role","tool").put("tool_call_id",callId).put("content","Fixture observation"))
            // Leave [DONE] and EOF unread while beginning the next tool round.
            peer(f,nextBody).use {next->
                val call=f.admission();assertNotSame(first,call)
                assertEquals("tool",call.request.messages.last().role)
                finishResponse(call)
                val raw=next.all();assertTrue(raw.startsWith("HTTP/1.1 200 OK"));assertTrue(raw.contains("\"content\":\"OK\""))
            }
            assertTrue(p.all().contains("data: [DONE]"))
        }
    }

    @Test fun completedNonstreamBodyAllowsImmediateNextRequest()=Fixture(app,1000).use {f->
        peer(f,body()).use {p->
            finishResponse(f.admission())
            assertEquals("HTTP/1.1 200 OK",p.reader.readLine())
            var size=-1
            while(true){val line=checkNotNull(p.reader.readLine());if(line.isEmpty())break
                if(line.startsWith("Content-Length:",true))size=line.substringAfter(':').trim().toInt()}
            assertTrue(size>0)
            // Fixture response is ASCII; consume exactly advertised bytes, not EOF.
            val chars=CharArray(size);var read=0
            while(read<size){val n=p.reader.read(chars,read,size-read);assertTrue(n>0);read+=n}
            assertTrue(String(chars).contains("\"content\":\"OK\""))
            peer(f,body()).use {next->
                finishResponse(f.admission())
                assertTrue(next.all().startsWith("HTTP/1.1 200 OK"))
            }
        }
    }

    @Test fun terminalFailureWaitsForNativeResetBeforeRetry()=Fixture(app).use {f->
        peer(f,body()).use {p->
            val first=f.admission()
            first.failure=ApiFault(500,"inference_error","Synthetic failure")
            // An error before cleanup is not completion. A second request stays queued.
            val second=f.call();val queued=pending(f,second,1)
            assertFalse(queued.isDone);assertTrue(f.admissions.isEmpty())
            first.done=true
            val raw=p.all();assertTrue(raw.startsWith("HTTP/1.1 500 Internal Server Error"))
            assertTrue(raw.contains("inference_error"))
            assertSame(second,f.admission());assertTrue(result(queued).isSuccess)
            f.complete(second)
        }
    }

    @Test fun busyStatusUsesOnlyProgressNotPrivateRequestData()=Fixture(app).use {f->
        val text="SYNTHETIC_PRIVATE_PROMPT_123"
        val call=f.call(text);call.started=true;call.processed=7;call.total=42
        val detail=call.busyDetail()
        assertTrue(detail.contains("7/42"));assertFalse(detail.contains(text))
        assertFalse(detail.contains(f.host.secret()))
    }
}
