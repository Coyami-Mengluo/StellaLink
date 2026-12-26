package io.stellalink.app

import android.app.Application
import android.content.Intent
import android.net.ConnectivityManager
import android.net.LinkProperties
import android.net.Network
import android.net.NetworkCapabilities
import android.net.NetworkRequest
import android.util.Base64
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import okhttp3.tls.HandshakeCertificates
import okhttp3.tls.HeldCertificate
import java.io.InputStream
import java.net.Inet4Address
import java.net.InetAddress
import java.net.InetSocketAddress
import java.net.ServerSocket
import java.net.Socket
import java.security.MessageDigest
import java.security.SecureRandom
import java.util.UUID
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.RejectedExecutionException
import java.util.concurrent.ScheduledThreadPoolExecutor
import java.util.concurrent.SynchronousQueue
import java.util.concurrent.ThreadPoolExecutor
import java.util.concurrent.TimeUnit
import java.util.concurrent.ScheduledFuture
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference
import javax.net.ssl.SSLServerSocket
import kotlin.concurrent.thread

internal data class LanState(
    val starting:Boolean=false,val url:String="",val model:String="",
    val fingerprint:String="",val error:String?=null,val completed:Int=0,val external:Boolean=false,
    val keyVersion:Int=0,val layers:Boolean=false
) {
    val running get()=url.isNotEmpty()
    val enabled get()=running || starting
}

internal class LanAccess(
    val app:Application,val accept:(ApiCall)->Unit,val cancel:(ApiCall)->Unit,
    private val loadKey:()->String={ Library(app).lanKey() },
    private val regenerateKey:()->String={ Library(app).rotateLanKey() },
    private val onEnded:()->Unit={}
) {
    private val mutable=MutableStateFlow(LanState())
    val state=mutable.asStateFlow()
    @Volatile private var current:LanHost?=null
    fun owns(host:LanHost)=current===host && !host.closed
    fun ownsGeneration(hostId:String,version:Int)=current?.let{it.id==hostId && it.validGeneration(version)}==true
    fun key():String?=current?.takeIf{owns(it) && state.value.running}?.secret()
    fun pem():String?=current?.takeIf{owns(it) && state.value.running}?.certificate
    fun stop() {current?.close()}
    fun rotateKey():String {
        // Publish the persisted key and revoke old admissions atomically. Never
        // call Studio while holding LanAccess's monitor.
        val (next,revoked)=synchronized(this) {
            val next=regenerateKey()
            val host=current
            val revoked=if(host!=null && owns(host)) {
                val call=host.updateSecret(next)
                if(state.value.running) mutable.update {it.copy(keyVersion=host.keyVersion)}
                call
            } else null
            next to revoked
        }
        revoked?.let(cancel)
        onEnded()
        return next
    }
    fun cacheInvalidated()=onEnded()

    @Synchronized fun start(model:String,port:Int,tls:Boolean,worker:LayerWorker?=null) {
        if(current!=null) return
        require(worker==null || tls) {"分层推理需要 HTTPS"}
        if(port !in 1024..65535) {
            mutable.value=LanState(error="端口范围为 1024 至 65535")
            return
        }
        val secret=runCatching { loadKey() }.getOrElse {
            mutable.value=LanState(error="无法读取或生成访问密钥，请检查存储空间。")
            return
        }
        val server=LanHost(this,model,port,tls,initialSecret=secret,worker=worker)
        if(!LanService.live.compareAndSet(null,server)) {
            mutable.value=LanState(error="已有局域网服务运行，请先关闭。")
            server.close()
            return
        }
        current=server
        mutable.value=LanState(starting=true,model=model,layers=worker!=null)
        try {
            val intent=Intent(app,LanService::class.java).putExtra("session",server.id)
            check(app.startForegroundService(intent)!=null)
        } catch(_:Exception) {
            server.close("无法启动服务，请在应用前台重试。")
        }
    }
    @Synchronized fun ready(server:LanHost,state:LanState) {
        if(owns(server)) mutable.value=state.copy(keyVersion=server.keyVersion)
    }
    @Synchronized fun completed(server:LanHost,external:Boolean) {
        if(owns(server)) mutable.update {it.copy(completed=it.completed+1,external=it.external || external)}
    }
    @Synchronized fun ended(server:LanHost,error:String?) {
        if(current===server) {
            current=null
            mutable.value=LanState(error=error)
            onEnded()
        }
    }
}

internal class LocalLink(val network:Network,val address:Inet4Address,val prefix:Int) {
    fun contains(peer:InetAddress):Boolean {
        if(peer !is Inet4Address || !peer.isSiteLocalAddress || prefix !in 1..32) return false
        val a=address.address
        val b=peer.address
        for(i in 0 until 4) {
            val bits=(prefix-i*8).coerceIn(0,8)
            val mask=0xff and (0xff shl (8-bits))
            if((a[i].toInt() and mask)!=(b[i].toInt() and mask)) return false
        }
        return true
    }
    fun matches(properties:LinkProperties?)=properties?.linkAddresses?.any {
        it.address==address && it.prefixLength==prefix
    }==true
    companion object {
        fun local(c:NetworkCapabilities?) = c!=null && c.hasCapability(NetworkCapabilities.NET_CAPABILITY_NOT_VPN) &&
            (c.hasTransport(NetworkCapabilities.TRANSPORT_WIFI) || c.hasTransport(NetworkCapabilities.TRANSPORT_ETHERNET))

        @Suppress("DEPRECATION")
        fun find(cm:ConnectivityManager):LocalLink? {
            val networks=(listOfNotNull(cm.activeNetwork)+cm.allNetworks).distinct()
            for(net in networks) {
                if(!local(cm.getNetworkCapabilities(net))) continue
                val ip=cm.getLinkProperties(net)?.linkAddresses?.firstOrNull {
                    it.address is Inet4Address && it.address.isSiteLocalAddress && it.prefixLength in 1..32
                } ?: continue
                return LocalLink(net,ip.address as Inet4Address,ip.prefixLength)
            }
            return null
        }
    }
}

internal class LanHost(private val owner:LanAccess,val model:String,private val port:Int,private val tls:Boolean,
    private val queueTimeoutMs:Long=60_000,initialSecret:String="",val worker:LayerWorker?=null) {
    init {require(worker==null || tls)}
    val id=UUID.randomUUID().toString()
    val created=System.currentTimeMillis()/1000
    private val done=AtomicBoolean()
    val closed get()=done.get()
    private val begun=AtomicBoolean()
    private val cm=owner.app.getSystemService(ConnectivityManager::class.java)
    private val timer=ScheduledThreadPoolExecutor(1).apply {removeOnCancelPolicy=true}
    private val workers=ThreadPoolExecutor(0,8,20,TimeUnit.SECONDS,SynchronousQueue())
    private val clients=ConcurrentHashMap.newKeySet<Socket>()
    // One immutable credential snapshot, including rotation during body reads.
    private class Credential(val secret:String,val version:Int)
    @Volatile private var credential=Credential(if(initialSecret.isNotEmpty()) initialSecret else {
        val bytes=ByteArray(32).also { SecureRandom().nextBytes(it) }
        "sk-sl-"+Base64.encodeToString(bytes,Base64.URL_SAFE or Base64.NO_WRAP or Base64.NO_PADDING)
    },0)
    val keyVersion get()=credential.version
    @Volatile var authority=""
        private set
    @Volatile var certificate:String?=null
        private set
    @Volatile private var listener:ServerSocket?=null
    @Volatile private var observer:ConnectivityManager.NetworkCallback?=null
    @Volatile private var stopService:(()->Unit)?=null
    private val active=AtomicReference<ApiCall?>(null)
    private val gate=Any()
    private val waiting=ArrayDeque<ApiCall>()
    private val waitingTimers=HashMap<ApiCall,ScheduledFuture<*>>()
    internal val queuedCount get()=synchronized(gate) {waiting.size}

    fun secret()=credential.secret
    fun validGeneration(version:Int)=!closed && credential.version==version
    fun authenticate(supplied:String):Int? {
        val current=credential
        return current.version.takeIf { !closed && current.secret.isNotEmpty() &&
            MessageDigest.isEqual(current.secret.toByteArray(),supplied.toByteArray()) }
    }
    internal fun updateSecret(next:String):ApiCall?=synchronized(gate) {
        if(closed) return@synchronized null
        credential=Credential(next,credential.version+1)
        worker?.cancel(credential.version)
        // Old queued requests never ran: return 401 before any SSE 200.
        waiting.forEach {call->
            waitingTimers.remove(call)?.cancel(false)
            call.admissionFailure=keyRevoked()
            call.cancelled=true;call.done=true
            call.admission.countDown()
            call.trace("queue_key_revoked")
        }
        waiting.clear()
        // Keep the active lease until native cancellation/reset completes.
        active.get()?.takeUnless{it.done}?.also {call->
            call.cancelled=true
            if(!call.admitted) call.admissionFailure=keyRevoked()
        }?.takeIf{it.admitted}
    }
    fun cacheInvalidated()=owner.cacheInvalidated()
    fun deadline(client:Socket,seconds:Long)=timer.schedule(
        Runnable {
            // Conscrypt close can block behind a writer. Never let that block the
            // FIFO's independent 60-second admission timers on this scheduler.
            thread(name="StellaLink-timeout",isDaemon=true) {runCatching {client.close()}}
        },seconds,TimeUnit.SECONDS)

    fun acceptJob(call:ApiCall) {
        var start=false
        synchronized(gate) {
            if(closed) unavailable()
            if(!validGeneration(call.keyVersion)) throw keyRevoked()
            if(call.cancelled) unavailable()
            if(active.get()==null) {active.set(call);start=true}
            else {
                if(waiting.size>=4) {
                    call.trace("reject_busy","source=queue_full waiting=4")
                    occupied("等待队列已满（最多 4 个请求），请稍后重试。")
                }
                waiting.addLast(call)
                waitingTimers[call]=timer.schedule({expire(call)},queueTimeoutMs,TimeUnit.MILLISECONDS)
                call.trace("queued","waiting=${waiting.size}")
            }
        }
        if(start) dispatch(call)
        try {call.admission.await()}
        catch(_:InterruptedException) {cancelJob(call);Thread.currentThread().interrupt();unavailable()}
        call.admissionFailure?.let {throw it}
        if(closed) unavailable()
        if(!validGeneration(call.keyVersion)) throw keyRevoked()
        if(!call.admitted || call.cancelled) unavailable()
    }

    // No gate monitor is held across Studio callbacks or socket writes.
    private fun dispatch(call:ApiCall) {
        try {
            if(closed) unavailable()
            if(!validGeneration(call.keyVersion)) throw keyRevoked()
            if(call.cancelled) unavailable()
            owner.accept(call)
            call.admitted=true
            call.trace("accepted")
        } catch(e:Throwable) {
            call.admissionFailure=call.admissionFailure ?: if(e is ApiFault) e else ApiFault(503,"unavailable","无法开始请求，请稍后重试。")
            call.done=true
            call.trace("rejected",if(e is ApiFault) "code=${e.code}" else "code=admission_failure")
        } finally {
            call.admission.countDown()
            if(call.done) finish(call)
            else if(call.cancelled || closed) cancelJob(call)
        }
    }
    private fun expire(call:ApiCall) {
        synchronized(gate) {
            if(!waiting.remove(call)) return
            waitingTimers.remove(call)
            call.admissionFailure=ApiFault(429,"engine_busy","排队等待超过 60 秒，请稍后重试。")
            call.done=true
            call.admission.countDown()
            call.trace("queue_timeout")
        }
    }
    fun cancelJob(call:ApiCall) {
        var running=false
        synchronized(gate) {
            if(call.done) return
            call.cancelled=true
            if(waiting.remove(call)) {
                waitingTimers.remove(call)?.cancel(false)
                call.admissionFailure=ApiFault(503,"unavailable","客户端已断开，排队请求已移除。")
                call.done=true
                call.admission.countDown()
                call.trace("queue_disconnected")
            } else running=active.get()===call && call.admitted
        }
        if(running) {call.trace("cancel");owner.cancel(call)}
    }
    fun finish(call:ApiCall) {
        var next:ApiCall?=null
        synchronized(gate) {
            // A disconnected HTTP worker must not release a still-running native
            // request. Native completion/reset calls finish again to hand off.
            if(!call.done || !active.compareAndSet(call,null)) return
            call.trace("released")
            if(!closed && waiting.isNotEmpty()) {
                next=waiting.removeFirst()
                waitingTimers.remove(next)?.cancel(false)
                active.set(next)
            }
        }
        next?.let {dispatch(it)}
    }
    fun completed(external:Boolean)=owner.completed(this,external)
    fun watchDisconnect(call:ApiCall,input:InputStream) {
        thread(name="StellaLink-peer",isDaemon=true) {
            try {input.read()} catch(_:Exception) {}
            finally {cancelJob(call)}
        }
    }

    fun launch(stop:()->Unit) {
        stopService=stop
        if(closed) {stop();return}
        if(!begun.compareAndSet(false,true)) return
        thread(name="StellaLink-LAN",isDaemon=true) {
            try {
                val link=LocalLink.find(cm) ?: return@thread close("请连接有内网 IPv4 地址的 Wi-Fi 或以太网。")
                runServer(link)
            } catch(_:java.net.BindException) {
                close("此端口已被占用或地址已失效，请更换端口重试。")
            } catch(_:SecurityException) {
                close("系统不允许局域网连接，请检查网络访问权限。")
            } catch(_:Exception) {
                close("服务无法启动或连接中断，请检查网络后重试。")
            } finally {
                close()
                observer?.let { runCatching {cm.unregisterNetworkCallback(it)} }
                runCatching {listener?.close()}
            }
        }
    }
    private fun runServer(link:LocalLink) {
        if(closed) return
        val host=requireNotNull(link.address.hostAddress)
        authority=host+":"+port
        var fingerprint=""
        val socket=if(tls) {
            // The public certificate has only the selected private IP as its SAN.
            // Do not persist the private key or share trust with the download client.
            // Clients can connect in the same second the certificate is minted.
            // Tolerate small clock offsets without disabling validity or SAN checks.
            val now=System.currentTimeMillis()
            val identity=HeldCertificate.Builder().commonName("StellaLink")
                .validityInterval(now-TimeUnit.MINUTES.toMillis(5),now+TimeUnit.DAYS.toMillis(30))
                .addSubjectAlternativeName(host).build()
            certificate=identity.certificatePem()
            fingerprint=MessageDigest.getInstance("SHA-256").digest(identity.certificate.encoded)
                .joinToString(""){"%02X".format(it)}
            val ssl=HandshakeCertificates.Builder().heldCertificate(identity).build().sslContext()
            (ssl.serverSocketFactory.createServerSocket() as SSLServerSocket).apply {
                enabledProtocols=supportedProtocols.filter{it=="TLSv1.2" || it=="TLSv1.3"}.toTypedArray()
            }
        } else ServerSocket()
        listener=socket
        if(closed) return
        socket.reuseAddress=true
        socket.bind(InetSocketAddress(link.address,port),8)
        val callback=object:ConnectivityManager.NetworkCallback() {
            private fun changed()=close("网络已变化，局域网服务已关闭。")
            override fun onLost(network:Network) {if(network==link.network) changed()}
            override fun onLinkPropertiesChanged(network:Network,properties:LinkProperties) {
                if(network==link.network && !link.matches(properties)) changed()
            }
            override fun onCapabilitiesChanged(network:Network,capabilities:NetworkCapabilities) {
                if(network==link.network && !LocalLink.local(capabilities)) changed()
            }
        }
        val request=NetworkRequest.Builder().addTransportType(NetworkCapabilities.TRANSPORT_WIFI)
            .addTransportType(NetworkCapabilities.TRANSPORT_ETHERNET).build()
        cm.registerNetworkCallback(request,callback)
        observer=callback
        if(closed) return
        if(!link.matches(cm.getLinkProperties(link.network)) || !LocalLink.local(cm.getNetworkCapabilities(link.network)))
            return close("网络已变化，请重新开启。")
        owner.ready(this,LanState(url=(if(tls) "https://" else "http://")+authority+"/v1",model=model,
            fingerprint=fingerprint,layers=worker!=null))
        while(!closed) {
            val peer=socket.accept()
            if(closed || !link.contains(peer.inetAddress)) {
                peer.close()
                continue
            }
            serveConnectedPeer(peer)
        }
    }

    // Caller already checked the peer against the bound private subnet. The
    // loopback regression fixture uses this exact worker/socket lifecycle, too.
    internal fun serveConnectedPeer(peer:Socket):java.util.concurrent.Future<*>? {
        clients.add(peer)
        return try {
            workers.submit {
                try {peer.use {if(!closed) LanHttp(this,it).serve()}}
                catch(_:Exception) { /* A failed client must not stop the listener. */ }
                finally {clients.remove(peer)}
            }
        } catch(_:RejectedExecutionException) {
            clients.remove(peer)
            runCatching{peer.close()}
            null
        }
    }

    fun close(error:String?=null) {
        if(!done.compareAndSet(false,true)) return
        worker?.cancel()
        val queuedSockets=synchronized(gate) {
            (waiting.mapNotNull {it.transport}+listOfNotNull(active.get()?.takeUnless{it.admitted}?.transport)).toSet().also {
                waiting.forEach {call->
                    waitingTimers.remove(call)?.cancel(false)
                    call.admissionFailure=ApiFault(503,"unavailable","局域网服务已关闭，排队请求未执行。")
                    call.done=true
                    call.admission.countDown()
                    call.trace("queue_closed")
                }
                waiting.clear()
            }
        }
        active.get()?.let {cancelJob(it)}
        synchronized(gate) {credential=Credential("",credential.version)}
        LanService.live.compareAndSet(this,null)
        owner.ended(this,error)
        stopService?.invoke()
        runCatching {listener?.close()}
        workers.shutdown()
        // Conscrypt close can wait on a peer. Keep it off the UI and callback threads.
        thread(name="StellaLink-close",isDaemon=true) {
            clients.filterNot {it in queuedSockets}.forEach {runCatching{it.close()}}
            // Queued workers are awake and can send their standard 503 response.
            // Bound graceful shutdown, including clients that refuse to read it.
            runCatching {workers.awaitTermination(2,TimeUnit.SECONDS)}
            clients.forEach {runCatching{it.close()}}
            timer.shutdownNow()
            workers.shutdownNow()
        }
    }
}
