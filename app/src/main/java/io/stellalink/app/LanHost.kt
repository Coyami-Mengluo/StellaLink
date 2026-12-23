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
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference
import javax.net.ssl.SSLServerSocket
import kotlin.concurrent.thread

internal data class LanState(
    val starting:Boolean=false,val url:String="",val model:String="",
    val fingerprint:String="",val error:String?=null,val completed:Int=0,val external:Boolean=false
) {
    val running get()=url.isNotEmpty()
    val enabled get()=running || starting
}

internal class LanAccess(
    val app:Application,val accept:(ApiCall)->Unit,val cancel:(ApiCall)->Unit
) {
    private val mutable=MutableStateFlow(LanState())
    val state=mutable.asStateFlow()
    @Volatile private var current:LanHost?=null
    fun owns(host:LanHost)=current===host && !host.closed
    fun key():String?=current?.takeIf{owns(it) && state.value.running}?.secret()
    fun pem():String?=current?.takeIf{owns(it) && state.value.running}?.certificate
    fun stop() {current?.close()}

    @Synchronized fun start(model:String,port:Int,tls:Boolean) {
        if(current!=null) return
        if(port !in 1024..65535) {
            mutable.value=LanState(error="端口范围为 1024 至 65535")
            return
        }
        val server=LanHost(this,model,port,tls)
        if(!LanService.live.compareAndSet(null,server)) {
            mutable.value=LanState(error="已有局域网服务运行，请先关闭。")
            server.close()
            return
        }
        current=server
        mutable.value=LanState(starting=true,model=model)
        try {
            val intent=Intent(app,LanService::class.java).putExtra("session",server.id)
            check(app.startForegroundService(intent)!=null)
        } catch(_:Exception) {
            server.close("无法启动服务，请在应用前台重试。")
        }
    }
    @Synchronized fun ready(server:LanHost,state:LanState) {
        if(owns(server)) mutable.value=state
    }
    @Synchronized fun completed(server:LanHost,external:Boolean) {
        if(owns(server)) mutable.update {it.copy(completed=it.completed+1,external=it.external || external)}
    }
    @Synchronized fun ended(server:LanHost,error:String?) {
        if(current===server) {
            current=null
            mutable.value=LanState(error=error)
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

internal class LanHost(private val owner:LanAccess,val model:String,private val port:Int,private val tls:Boolean) {
    val id=UUID.randomUUID().toString()
    val created=System.currentTimeMillis()/1000
    private val done=AtomicBoolean()
    val closed get()=done.get()
    private val begun=AtomicBoolean()
    private val cm=owner.app.getSystemService(ConnectivityManager::class.java)
    private val timer=ScheduledThreadPoolExecutor(1).apply {removeOnCancelPolicy=true}
    private val workers=ThreadPoolExecutor(0,5,20,TimeUnit.SECONDS,SynchronousQueue())
    private val clients=ConcurrentHashMap.newKeySet<Socket>()
    private val secretBytes=ByteArray(32).also { SecureRandom().nextBytes(it) }
    @Volatile var authority=""
        private set
    @Volatile var certificate:String?=null
        private set
    @Volatile private var listener:ServerSocket?=null
    @Volatile private var observer:ConnectivityManager.NetworkCallback?=null
    @Volatile private var stopService:(()->Unit)?=null
    private val active=AtomicReference<ApiCall?>(null)

    fun secret()="sk-sl-"+Base64.encodeToString(secretBytes,Base64.URL_SAFE or Base64.NO_WRAP or Base64.NO_PADDING)
    fun authenticate(supplied:String)=!closed &&
        MessageDigest.isEqual(secret().toByteArray(),supplied.toByteArray())
    fun deadline(client:Socket,seconds:Long)=timer.schedule(
        Runnable {runCatching { client.close() }},seconds,TimeUnit.SECONDS)

    fun acceptJob(call:ApiCall) {
        if(!active.compareAndSet(null,call)) occupied()
        try {
            if(closed) unavailable()
            owner.accept(call)
        } catch(e:Throwable) {
            active.compareAndSet(call,null)
            throw e
        }
    }
    fun cancelJob(call:ApiCall) {
        if(!call.done && active.get()===call) {
            call.cancelled=true
            owner.cancel(call)
        }
    }
    fun finish(call:ApiCall) {active.compareAndSet(call,null)}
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
            fingerprint=fingerprint))
        while(!closed) {
            val peer=socket.accept()
            if(closed || !link.contains(peer.inetAddress)) {
                peer.close()
                continue
            }
            clients.add(peer)
            try {
                workers.execute {
                    try {
                        peer.use {if(!closed) LanHttp(this,it).serve()}
                    } catch(_:Exception) { /* A failed client must not stop the listener. */ }
                    finally {clients.remove(peer)}
                }
            } catch(_:RejectedExecutionException) {
                clients.remove(peer)
                runCatching{peer.close()}
            }
        }
    }

    fun close(error:String?=null) {
        if(!done.compareAndSet(false,true)) return
        active.get()?.let {cancelJob(it)}
        secretBytes.fill(0)
        LanService.live.compareAndSet(this,null)
        owner.ended(this,error)
        stopService?.invoke()
        runCatching {listener?.close()}
        timer.shutdownNow()
        workers.shutdownNow()
        // Conscrypt close can wait on a peer. Keep it off the UI and callback threads.
        thread(name="StellaLink-close",isDaemon=true) {
            clients.forEach {runCatching{it.close()}}
        }
    }
}
