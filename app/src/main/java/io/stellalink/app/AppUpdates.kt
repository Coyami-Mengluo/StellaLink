package io.stellalink.app

import android.app.Application
import android.content.Context
import android.content.Intent
import android.net.ConnectivityManager
import android.net.NetworkCapabilities
import androidx.core.content.edit
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import kotlinx.coroutines.*
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import okhttp3.Call
import okhttp3.HttpUrl
import okhttp3.HttpUrl.Companion.toHttpUrl
import okhttp3.OkHttpClient
import okhttp3.Request
import org.json.JSONException
import java.io.ByteArrayOutputStream
import java.io.IOException
import java.io.InputStream
import java.util.concurrent.TimeUnit

internal class ReleaseClient(private val transport:OkHttpClient=http) {
    companion object {
        private val hosts=setOf("github.com","api.github.com","release-assets.githubusercontent.com",
            "objects.githubusercontent.com","github-releases.githubusercontent.com")
        private val http by lazy {
            OkHttpClient.Builder().followRedirects(false).followSslRedirects(false)
                .connectTimeout(10,TimeUnit.SECONDS).readTimeout(25,TimeUnit.SECONDS)
                .callTimeout(10,TimeUnit.MINUTES).build()
        }
        internal fun checked(url:HttpUrl):HttpUrl {
            require(url.isHttps && url.port==443 && url.username.isEmpty() && url.password.isEmpty() &&
                url.host in hosts) {"更新下载地址不可用"}
            return url
        }
    }
    @Volatile private var current:Call?=null
    @Volatile private var cancelled=false
    fun cancel() {cancelled=true;current?.cancel()}
    fun checkpoint() {if(cancelled) throw CancellationException("已取消")}

    private fun <T> get(address:String,expected:Long=0,consume:(InputStream)->T):T {
        var url=address.toHttpUrl()
        repeat(6) {
            checkpoint()
            val builder=Request.Builder().url(checked(url)).header("User-Agent","StellaLink-Android")
                .header("Accept-Encoding","identity")
            if(url.host=="api.github.com") {
                builder.header("Accept","application/vnd.github+json")
                builder.header("X-GitHub-Api-Version","2022-11-28")
            }
            val call=transport.newCall(builder.build())
            current=call
            try {
                checkpoint()
                call.execute().use { response ->
                    if(response.code in listOf(301,302,303,307,308)) {
                        val location=response.header("Location") ?: error("更新重定向地址缺失")
                        url=checked(requireNotNull(url.resolve(location)) {"更新重定向地址无效"})
                    } else {
                        if(response.code!=200) throw IOException("GitHub HTTP ${response.code}")
                        val body=response.body ?: throw IOException("GitHub 响应为空")
                        val length=body.contentLength()
                        if(expected>0 && length>=0 && expected!=length) error("下载长度与发布记录不符")
                        return consume(body.byteStream())
                    }
                }
            } finally {current=null}
        }
        error("更新重定向次数过多")
    }
    private fun metadata(url:String)=get(url){ input->
        val bytes=ByteArrayOutputStream()
        val chunk=ByteArray(8192)
        while(true) {
            checkpoint()
            val n=input.read(chunk)
            if(n<0) break
            check(bytes.size()+n<=512*1024) {"更新清单过大"}
            bytes.write(chunk,0,n)
        }
        bytes.toString("UTF-8")
    }

    fun latest():ReleaseInfo {
        // Both sources point to stable releases in the same public repository.
        return try {
            ReleaseInfo.fromGitHub(metadata(ReleaseInfo.ENDPOINT))
        } catch(e:Exception) {
            checkpoint()
            if(e !is IOException && e !is JSONException && e !is IllegalStateException) throw e
            ReleaseInfo.fromManifest(metadata(ReleaseInfo.MANIFEST))
        }
    }
    fun fetch(info:ReleaseInfo,store:UpdateStore,progress:(Long)->Unit):ReleaseInfo =
        get(info.url,info.size){stream->store.receive(info,stream){n->checkpoint();progress(n)}}
}

internal enum class UpdateStep { IDLE, CHECK, CURRENT, FOUND, DOWNLOAD, VERIFY, READY }
internal data class UpdateState(val automatic:Boolean,val step:UpdateStep=UpdateStep.IDLE,
                                val release:ReleaseInfo?=null,val done:Long=0,
                                val message:String?=null,val lastChecked:Long=0) {
    val busy get()=step==UpdateStep.CHECK || step==UpdateStep.DOWNLOAD || step==UpdateStep.VERIFY
    val hasUpdate get()=release!=null
}

internal class AppUpdates(private val app:Application):AndroidViewModel(app) {
    private val store=UpdateStore(app)
    private val prefs=app.getSharedPreferences("app-updates",Context.MODE_PRIVATE)
    private val mutable=MutableStateFlow(UpdateState(prefs.getBoolean("auto",true),
        lastChecked=prefs.getLong("success",0)))
    val state=mutable.asStateFlow()
    private var client:ReleaseClient?=null
    private var running:Job?=null
    private var background=false

    init {
        val info=runCatching { ReleaseInfo.fromManifest(prefs.getString("saved",null).orEmpty(),localCache=true) }
            .getOrNull()?.takeIf {it.newerThan(store.installed.version,store.installed.code)}
        store.prune(info)
        if(info!=null) {
            val exists=store.file(info).let{it.isFile && it.length()==info.size}
            mutable.update { it.copy(release=info,step=if(exists) UpdateStep.READY else UpdateStep.FOUND) }
        } else prefs.edit {remove("saved")}
    }

    fun automatic(value:Boolean) {
        prefs.edit {putBoolean("auto",value)}
        mutable.update{it.copy(automatic=value)}
        if(!value && background) cancel()
        if(value) foreground()
    }
    fun foreground() {
        if(!state.value.automatic || state.value.busy || state.value.step==UpdateStep.READY) return
        val now=System.currentTimeMillis()
        val last=prefs.getLong("attempt",0)
        if(last>0 && (now-last) in 0 until TimeUnit.DAYS.toMillis(1)) return
        val cm=app.getSystemService(ConnectivityManager::class.java)
        val active=cm.getNetworkCapabilities(cm.activeNetwork) ?: return
        if(active.hasTransport(NetworkCapabilities.TRANSPORT_WIFI) &&
           active.hasCapability(NetworkCapabilities.NET_CAPABILITY_NOT_METERED) &&
           active.hasCapability(NetworkCapabilities.NET_CAPABILITY_VALIDATED)) checkNow(true)
    }

    private fun work(action:UpdateStep,auto:Boolean=false,
                     task:suspend (ReleaseClient)->Unit) {
        if(state.value.busy) return
        val before=state.value
        val transport=ReleaseClient()
        client=transport
        background=auto
        mutable.update{ it.copy(step=action,message=null,done=0) }
        running=viewModelScope.launch {
            try {
                task(transport)
            } catch(e:Exception) {
                val wasCancelled=e is CancellationException || !isActive
                val message=when {
                    wasCancelled || auto -> before.message
                    e is IOException -> if(action==UpdateStep.CHECK) "暂时无法连接 GitHub，可稍后重试或查看发布页。"
                        else "下载中断，请检查网络和可用空间后重试。"
                    e is JSONException -> "无法识别 GitHub 更新清单"
                    e is IllegalStateException || e is IllegalArgumentException -> e.message?.take(100)
                    else -> "暂时无法完成更新，可稍后重试。"
                }
                if(action==UpdateStep.VERIFY && !wasCancelled) {
                    before.release?.let {store.file(it).delete()}
                    mutable.update { it.copy(step=UpdateStep.FOUND,message=message,done=0) }
                } else mutable.update { before.copy(automatic=it.automatic,message=message) }
            } finally {
                client=null
                background=false
            }
        }
    }

    fun checkNow(auto:Boolean=false) {
        if(state.value.busy) return
        prefs.edit {putLong("attempt",System.currentTimeMillis())}
        work(UpdateStep.CHECK,auto) { net->
            val info=withContext(Dispatchers.IO){net.latest()}
            val local=store.installed
            val next=info.takeIf{it.newerThan(local.version,local.code)}
            val already=next!=null && state.value.release?.sha256==next.sha256 &&
                state.value.release?.version==next.version &&
                store.file(next).let{it.exists() && it.length()==next.size}
            val now=System.currentTimeMillis()
            val saved=if(already) state.value.release else next
            store.prune(saved)
            prefs.edit {
                putLong("success",now)
                putString("saved",saved?.manifest())
            }
            mutable.update{it.copy(step=when {
                next==null -> UpdateStep.CURRENT
                already -> UpdateStep.READY
                else -> UpdateStep.FOUND
            },release=saved,lastChecked=now)}
        }
    }
    fun cancel() {running?.cancel();client?.cancel()}
    fun download() {
        val info=state.value.release ?: return
        if(state.value.step!=UpdateStep.FOUND) return
        work(UpdateStep.DOWNLOAD) { net->
            val verified=withContext(Dispatchers.IO) {
                net.fetch(info,store){bytes->mutable.update{it.copy(done=bytes)}}
            }
            prefs.edit {putString("saved",verified.manifest())}
            mutable.update{it.copy(release=verified,step=UpdateStep.READY)}
        }
    }
    fun install(launch:(Intent)->Unit) {
        val info=state.value.release ?: return
        if(state.value.step!=UpdateStep.READY) return
        work(UpdateStep.VERIFY) { net->
            withContext(Dispatchers.IO) {store.verifyFile(info,net::checkpoint)}
            mutable.update{it.copy(step=UpdateStep.READY)}
            runCatching {launch(store.installIntent(info))}.onFailure {
                mutable.update { s->s.copy(message="无法打开系统安装程序，可在发布页下载。") }
            }
        }
    }
    override fun onCleared() {cancel();super.onCleared()}
}
