package io.stellalink.app

import android.app.Application
import android.net.Uri
import androidx.core.net.toUri
import android.os.PowerManager
import android.os.SystemClock
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import java.io.ByteArrayOutputStream
import java.io.FileNotFoundException
import java.util.concurrent.Executors
import kotlin.random.Random

enum class Page { CHAT, IMAGE, MODELS, DEVICE }
enum class Stage { IDLE, CHECKING, OPENING, INPUT, OUTPUT, LAN, CLOSING, IMAGE }

data class Metrics(
    val prompt:Int, val reused:Int, val generated:Int, val ttft:Double, val speed:Double,
    val p95:Double, val hits:Long,val calls:Long,val read:Long,val cached:Long,val stopped:Boolean,
    val eos:Boolean,val gpuCalls:Long,val kvStorageBytes:Long
) {
    constructor(v:DoubleArray):this(v[0].toInt(),v[1].toInt(),v[2].toInt(),v[4],v[5],v[6],
        v[7].toLong(),v[8].toLong(),v[9].toLong(),v[10].toLong(),v[11]!=0.0,v[12]!=0.0,v[13].toLong(),v[14].toLong())
    fun summary():String=buildList {
        if(stopped) add("已停止") else if(!eos) add("达到上限")
        add("$generated token")
        if(speed>0) add(generationRate(speed))
        if(ttft>0) add("首字 ${decimal(ttft/1000,2)} s")
    }.joinToString("  ·  ")
}

data class Screen(
    val catalog:List<Model>, val config:Config,val memory:Memory,
    val page:Page=Page.CHAT,val loaded:Model?=null,val activeCache:Int=0,
    val loading:Model?=null,val backend:String="",val hardware:String="",
    val stage:Stage=Stage.IDLE,val history:List<Conversation> = emptyList(),
    val chat:Conversation=Conversation(),val metrics:Metrics?=null,val draft:String="",
    val processed:Int=0,val prompt:Int=0,val generated:Int=0,val speed:Double=0.0,
    val stopping:Boolean=false,val notice:String?=null,val probing:Boolean=false,val layer:Int=0,
    val generationStart:Long=0, val browsing:Boolean=false, val allocation:Allocation?=null,
    val layerStatus:String=""
) {
    val busy get()=stage!=Stage.IDLE
    val streaming get()=stage==Stage.INPUT || stage==Stage.OUTPUT
}

class Studio(private val app:Application) : AndroidViewModel(app) {
    internal val pictures=Pictures(app)
    private val library=Library(app)
    private val work=Executors.newSingleThreadExecutor()
    private val data=MutableStateFlow(Screen(library.models(),library.config(),app.memory()))
    val state=data.asStateFlow()
    private sealed interface KvOwner {
        data object None:KvOwner
        data object Local:KvOwner
        data class Lan(val hostId:String,val peerIp:String,val keyVersion:Int):KvOwner
    }
    @get:JvmName("lanAccess")
    internal val lan=LanAccess(app,::acceptRemote,::cancelRemote,
        library::lanKey,library::rotateLanKey,::invalidateLanKv)
    private var remoteJob:ApiCall?=null
    private var activeWorker:LayerWorker?=null
    // Both ownership and native mutable state belong to the single work thread.
    // Retain only a small delivery flag, never the request/body/keys.
    private var kvOwner:KvOwner=KvOwner.None
    private var kvDelivery:CacheDelivery?=null
    @Volatile private var engine=0L
    @Volatile private var abort=false
    @Volatile private var interrupted:String?=null
    @Volatile private var releaseOnFinish=false
    private val thermal=app.getSystemService(PowerManager::class.java)
    private val heatChanged=PowerManager.OnThermalStatusChangedListener { status ->
        refresh()
        if(status>=PowerManager.THERMAL_STATUS_SEVERE) pause("设备温度较高，已暂停推理")
    }
    init {
        thermal.addThermalStatusListener(heatChanged)
        viewModelScope.launch(Dispatchers.IO) {
            runCatching { Transfers.restore(app) }.onFailure { message("上次的下载记录无法读取") }
        }
        viewModelScope.launch {
            Transfers.status.collect { task ->
                if(task?.phase==Phase.READY && task.detail.isEmpty()) {
                    work.execute {
                        val result=runCatching {
                            val uri=task.uri.toUri()
                            check(!ModelTransfer.ownedPending(app,uri)) {"文件还在写入"}
                            if(task.choice.image) {
                                data.update {it.copy(memory=app.memory())}
                                return@runCatching "生图权重已保存，按模型类型选择用途即可。"
                            }
                            val model=library.inspect(uri,downloaded=true)
                            synchronized(this@Studio) {
                                val current=data.value.catalog
                                val previous=current.firstOrNull{it.uri==model.uri && it.size==model.size}
                                val models=(listOf(model.copy(custom=previous?.custom))+current).distinctBy {it.uri}
                                library.remember(models)
                                data.update {it.copy(catalog=models,memory=app.memory())}
                            }
                            "已加入本地模型，可以加载使用"
                        }.getOrElse {"文件已保存，未加入本地模型。"+explain(it)}
                        runCatching { Transfers.consumed(task.id,result) }.onFailure {message("下载记录保存失败")}
                    }
                }
            }
        }
        work.execute {
            val old=data.value.catalog
            if(old.any {it.needsInspection}) {
                val updated=old.map { model ->
                    if(!model.needsInspection) model
                    else runCatching {library.inspect(model.uri.toUri(),downloaded=true).copy(custom=model.custom)}.getOrDefault(model)
                }
                synchronized(this) {
                    val merged=updated.map { item->
                        val previous=data.value.catalog.firstOrNull{it.uri==item.uri}
                        item.copy(custom=previous?.custom)
                    }
                    library.remember(merged)
                    data.update {it.copy(catalog=merged)}
                }
            }
            runCatching { library.conversations() }
                .onSuccess { list -> data.update { it.copy(history=list) } }
                .onFailure { message("无法读取本地会话记录") }
        }
        probe()
    }
    fun probe() {
        if(data.value.probing || data.value.busy) return
        data.update {it.copy(probing=true)}
        work.execute {
            val device=runCatching{Native.devices()}.getOrDefault("无法获取硬件信息")
            data.update {it.copy(hardware=device,probing=false)}
        }
    }
    fun refresh() { data.update {it.copy(memory=app.memory())} }
    fun navigate(page:Page) { data.update {it.copy(page=page)};refresh() }
    fun catalog(browse:Boolean=false) {
        data.update {it.copy(page=Page.MODELS,browsing=browse)}
        refresh()
    }
    fun message(text:String?) {data.update {it.copy(notice=text)}}
    // Keep the Android instrumentation entry point identical across build variants.
    @JvmName("transfer")
    internal fun transfer(action:(Application)->Unit) {
        viewModelScope.launch(Dispatchers.IO) {
            runCatching {action(app)}.onFailure {message(networkError(it))}
        }
    }
    fun draft(text:String) {data.update {it.copy(draft=text)}}
    @Synchronized fun drawPicture() {
        if(data.value.busy) return
        if(lan.state.value.enabled) {message("请先关闭局域网 API 或分层服务，再开始生图");return}
        val draft=pictures.prepare() ?: return
        submit(Stage.IMAGE) {
            if(engine!=0L) closeEngine()
            pictures.run(draft) {abort}
        }
    }
    fun savePicture() {
        viewModelScope.launch(Dispatchers.IO) {
            runCatching {pictures.save()}.onSuccess {message("已保存到相册 · Pictures/StellaLink")}
                .onFailure {message("保存失败，请确认存储空间充足")}
        }
    }

    private fun explain(e:Throwable):String = when(e) {
        is SecurityException, is FileNotFoundException -> "文件已移动或读取授权失效，请重新导入本地模型"
        is OutOfMemoryError -> "可用内存不足，模型已释放"
        else -> e.message?.take(220) ?: "操作失败，请重新选择本地文件"
    }

    @Synchronized private fun submit(stage:Stage,model:Model?=null,block:()->Unit) {
        if(data.value.busy) return
        abort=false
        interrupted=null
        releaseOnFinish=false
        data.update {it.copy(stage=stage,loading=model,stopping=false,notice=null)}
        try { work.execute {
            try {block()}
            catch(e:Throwable) {
                if(e is OutOfMemoryError) closeEngine()
                message(explain(e))
            } finally {
                try {if(releaseOnFinish) closeEngine()}
                finally {idle()}
            }
        }} catch(_:java.util.concurrent.RejectedExecutionException) {idle()}
    }

    private fun idle() {
        // Resource accounting can fail under the very pressure that caused a
        // cleanup. Never keep the UI/engine admission gate busy because of it.
        val memory=runCatching {app.memory()}.getOrDefault(data.value.memory)
        data.update {it.copy(stage=Stage.IDLE,loading=null,stopping=false,memory=memory)}
    }

    fun importFiles(uris:List<Uri>) {
        if(uris.isEmpty()) return
        submit(Stage.CHECKING) {
            val found=mutableListOf<Model>()
            var issue:String?=null
            for(uri in uris.distinct().take(16)) {
                try {
                    val item=library.inspect(uri)
                    val previous=data.value.catalog.firstOrNull{it.uri==item.uri && it.size==item.size}
                    found+=item.copy(custom=previous?.custom)
                }
                catch(e:Exception) {issue=explain(e)}
            }
            if(found.isEmpty()) {message(issue?:"没有可用的模型");return@submit}
            val all=(found+data.value.catalog).distinctBy{it.uri}
            library.remember(all)
            data.update {it.copy(catalog=all,page=Page.MODELS,browsing=false,notice=issue)}
            if(found.size==1 && issue==null) {
                val model=found.single()
                if(model.allocation(data.value.preferences(model),app.memory()).fits &&
                    data.value.loaded==null && !releaseOnFinish) openEngine(model)
            }
        }
    }
    fun remove(model:Model) {
        submit(Stage.CLOSING) {
            if(model.uri==data.value.loaded?.uri) closeEngine()
            if(lan.state.value.layers) lan.stop()
            val next=data.value.catalog.filterNot{it.uri==model.uri}
            library.forget(model.uri)
            library.remember(next)
            data.update {it.copy(catalog=next)}
        }
    }
    @Synchronized private fun closeEngine() {
        lan.stop()
        kvOwner=KvOwner.None
        kvDelivery=null
        val old=engine
        engine=0L
        try {if(old!=0L) Native.close(old)}
        finally {data.update {it.copy(loaded=null,backend="",activeCache=0,allocation=null)}}
    }
    @Synchronized fun unload() {
        // Explicit unload invalidates queued clients immediately. The native
        // session itself is destroyed only after its running operation unwinds.
        lan.stop()
        if(data.value.busy) {releaseOnFinish=true;stop();return}
        submit(Stage.CLOSING){closeEngine()}
    }
    fun load(model:Model) = submit(Stage.OPENING,model) {openEngine(data.value.catalog.firstOrNull{it.uri==model.uri} ?: model)}

    private fun openEngine(model:Model) {
        data.update {it.copy(stage=Stage.OPENING,loading=model)}
        closeEngine()
        val selected=data.value.preferences(model)
        val config=selected.forModel(model)
        val now=app.memory()
        val plan=model.allocation(config,now)
        check(now.heat<PowerManager.THERMAL_STATUS_SEVERE) {"请等手机降温后再加载"}
        check(plan.issue==null) {requireNotNull(plan.issue)}
        check(plan.storageFits) {"存储不足，KV 缓存最多需要 ${capacity(plan.storageBytes)}，请缩短上下文"}
        check(plan.fits) {
            "预计至少需要 ${gib(plan.base)}，当前安全预算 ${gib(plan.budget)}。请减小上下文或稍后重试。"
        }
        library.withFile(model.uri) {file ->
            check(file.statSize==model.size) {"文件内容已改变，请重新导入"}
            check(!releaseOnFinish) {"已取消加载"}
            engine=if(config.engine==InferenceEngine.LLAMA)
                Native.openLlama(file.fd,config.context,config.threads,plan.budget,model.chatKind.ordinal,
                    config.llamaGpu && plan.gpuContext>0)
            else library.withScratch(plan.storageBytes>0L) { scratch ->
                val mode=if(config.gpu.fullGpu && plan.gpuContext==0) 0 else config.gpu
                Native.open(file.fd,config.context,config.threads,plan.cacheMiB,plan.budget,mode,
                    scratch,plan.streaming,config.dotOnly,plan.gpuContext,plan.gpuBytes)
            }
        }
        val path=Native.backend(engine)+if((config.llamaGpu || config.gpu.fullGpu) && plan.gpuContext==0)
            " (回退原因 Vulkan 共享内存预算不足)" else ""
        data.update {s ->
            val same=s.chat.model==model.uri
            val notice=when {
                config.engine==InferenceEngine.LLAMA -> when {
                    path.startsWith("Vulkan") -> "已加载 llama.cpp · Vulkan"
                    path.contains("回退原因") -> "llama.cpp 已使用 CPU · "+path.fallbackReason()
                    else -> "已加载 llama.cpp · Arm CPU"
                }
                path.contains("回退原因") -> "已切回 CPU · "+path.fallbackReason()
                selected.gpu!=config.gpu -> "已使用 CPU · "+(model.pathIssue(selected.gpu) ?: "可在此模型的推理设置里单独启用加速")
                selected.context>model.maxContext -> "已按模型上限使用 ${config.context} token 上下文"
                model.moe && plan.cacheMiB<selected.cacheMiB -> "专家缓存已按可用内存调至 ${plan.cacheMiB} MiB"
                path.contains("+ CPU") -> "已启用 Vulkan 与 CPU 分层计算"+if(plan.storageBytes>0) "，KV 使用存储辅助" else ""
                plan.gpuContext in 1 until config.context -> "GPU 缓存超出 ${plan.gpuContext} 个位置后转到 CPU，KV 使用"+
                    if(plan.storageBytes>0) "存储辅助" else "内存"
                plan.gpuContext>0 && plan.storageBytes>0 -> "已启用全层 Vulkan，必要时可将 KV 转入存储"
                plan.storageBytes>0 -> "已启用存储辅助 KV 缓存"
                else -> s.notice
            }
            s.copy(loaded=model,backend=path,activeCache=plan.cacheMiB,allocation=plan,
                page=Page.CHAT,metrics=null,chat=if(same) s.chat else Conversation(model=model.uri),
                draft=s.draft,notice=notice)
        }
    }
    @Synchronized fun profile(model:Model,value:Config?) {
        val s=data.value
        if(s.busy) return
        val item=s.catalog.firstOrNull {it.uri==model.uri} ?: return
        val edited=item.copy(custom=value)
        val list=s.catalog.map { if(it.uri==edited.uri) edited else it }
        val active=s.loaded?.uri==item.uri
        val old=s.effective(item)
        val now=s.effective(edited)
        library.remember(list)
        data.update {it.copy(catalog=list,loaded=if(active) edited else it.loaded)}
        if(active && old.requiresReload(now)) load(edited)
    }
    private fun Config.requiresReload(other:Config) = engine!=other.engine || llamaGpu!=other.llamaGpu ||
        threads!=other.threads || cacheMiB!=other.cacheMiB ||
        dotOnly!=other.dotOnly || context!=other.context || kvMode!=other.kvMode || gpu!=other.gpu ||
        (gpu.fullGpu && (gpuKvLimit!=other.gpuKvLimit || gpuMiB!=other.gpuMiB))

    @Synchronized fun settings(config:Config) {
        val s=data.value
        if(s.busy) return
        val old=s.config
        library.configure(config)
        data.update{it.copy(config=config)}
        val active=s.loaded
        if(active!=null && active.custom==null && old.forModel(active).requiresReload(config.forModel(active)))
            load(active)
    }
    @Synchronized fun fresh() {
        if(data.value.busy) return
        data.update {it.copy(page=Page.CHAT,chat=Conversation(model=it.loaded?.uri.orEmpty()),draft="",metrics=null)}
        work.execute {
            if(engine!=0L) {
                try {
                    resetKv()
                } catch(e:Throwable) {
                    // Failed disk reset leaves no trustworthy prefix. Release the
                    // session instead of keeping a loaded, possibly stale model.
                    closeEngine()
                    message("模型状态重置失败，已释放模型。"+explain(e))
                }
            }
        }
    }
    @Synchronized fun restore(item:Conversation) {
        val s=data.value
        if(s.busy) return
        data.update {it.copy(chat=item,draft="",page=Page.CHAT,metrics=null)}
        if(item.model!=s.loaded?.uri) {
            val m=s.catalog.find{it.uri==item.model}
            if(m!=null) load(m)
            else {
                if(s.loaded!=null) unload()
                message("模型未在本地列表中，重新导入后可继续对话")
            }
        }
    }
    @Synchronized fun delete(item:Conversation) {
        if(data.value.busy) return
        if(data.value.chat.id==item.id) fresh()
        data.update {it.copy(history=it.history.filterNot {h->h.id==item.id})}
        work.execute {save()}
    }
    private fun save() {
        try {library.save(data.value.history)}
        catch(e:Exception) {message("无法保存会话，请检查剩余空间")}
    }


    @Synchronized fun startLan(port:Int,tls:Boolean) {
        val s=data.value
        val model=s.loaded
        if(s.busy || model==null || engine==0L) {message("请先加载模型并等待当前任务结束");return}
        if(app.memory().heat>=PowerManager.THERMAL_STATUS_SEVERE) {message("请等手机降温后再开启");return}
        lan.start(model.apiName,port,tls)
    }
    fun stopLan()=lan.stop()
    @Synchronized fun startLayers(model:Model,port:Int,preferGpu:Boolean) {
        val s=data.value
        if(s.busy || lan.state.value.enabled) return
        if(!model.canServeLayers || s.catalog.none{it.uri==model.uri}) {
            message("请先导入支持分层的 GGUF")
            return
        }
        if(app.memory().heat>=PowerManager.THERMAL_STATUS_SEVERE) {message("请等手机降温后再开启");return}
        val worker=LayerWorker(app,library,model,preferGpu,::beginLayers,::finishLayers,
            {status,pos->data.update {it.copy(processed=pos,layerStatus=status)}},::message)
        fun start()=lan.start(model.apiName,port,true,worker)
        if(engine==0L) start()
        else submit(Stage.CLOSING) {
            closeEngine()
            if(!abort && !releaseOnFinish) start()
        }
    }

    @Synchronized private fun beginLayers(worker:LayerWorker,host:LanHost,version:Int):Config {
        if(!lan.owns(host) || !host.validGeneration(version)) unavailable()
        val s=data.value
        if(s.busy || engine!=0L || remoteJob!=null || activeWorker!=null) occupied()
        val model=s.catalog.firstOrNull {it.uri==worker.model.uri && it.size==worker.model.size} ?: unavailable()
        // The layer protocol carries StellaLink hidden states and uses its KV
        // planner, independently of the user's engine for local conversations.
        val config=s.preferences(model).copy(engine=InferenceEngine.STELLA).forModel(model)
        val mem=app.memory()
        if(mem.low || mem.heat>=PowerManager.THERMAL_STATUS_SEVERE) unavailable()
        abort=false;interrupted=null;releaseOnFinish=false
        activeWorker=worker
        data.update {it.copy(stage=Stage.LAN,processed=0,prompt=0,generated=0,stopping=false,
            speed=0.0,layer=0,generationStart=SystemClock.elapsedRealtime(),layerStatus="正在核对协同模型")}
        return config
    }
    @Synchronized private fun finishLayers(worker:LayerWorker) {
        if(activeWorker!==worker) return
        activeWorker=null
        if(releaseOnFinish) lan.stop()
        interrupted?.let{message(it)}
        data.update {it.copy(processed=0,layerStatus="")}
        idle()
    }
    fun rotateLanKey():String=lan.rotateKey()
    private fun resetKv() {
        kvOwner=KvOwner.None
        kvDelivery=null
        if(engine!=0L) {
            Native.reset(engine)
            val name=Native.backend(engine)
            data.update {it.copy(backend=name)}
        }
    }
    private fun invalidateLanKv() {
        // Never skip physical cleanup because the UI is busy or assign ownership
        // from another thread. New work also checks the generation before reuse.
        // A late invalidation must not erase a valid subsequent/local cache.
        try {work.execute {
            val owner=kvOwner as? KvOwner.Lan ?: return@execute
            if(!lan.ownsGeneration(owner.hostId,owner.keyVersion) || kvDelivery?.failed==true) {
                try {resetKv()}
                catch(e:Throwable) {
                    closeEngine()
                    message("模型状态重置失败，已释放模型。"+explain(e))
                }
            }
        }} catch(_:java.util.concurrent.RejectedExecutionException) {
            // onCleared has already queued engine destruction.
        }
    }

    // A reservation is shared with submit(). There is only one physical engine.
    // Never queue private prompts behind another client or another model load.
    @Synchronized private fun acceptRemote(job:ApiCall) {
        val s=data.value
        if(!lan.owns(job.host)) unavailable()
        if(!job.host.validGeneration(job.keyVersion)) throw keyRevoked()
        if(job.cancelled) unavailable()
        if(s.busy || remoteJob!=null) {
            remoteJob?.trace("reject_busy","source=studio stage=${s.stage}")
            occupied(remoteJob?.busyDetail() ?: "手机本地任务（${s.stage.name}）尚未结束，请稍后重试。")
        }
        val model=s.loaded ?: unavailable()
        if(engine==0L || model.apiName!=job.host.model) unavailable()
        val mem=app.memory()
        if(mem.low || mem.available<mem.threshold || mem.heat>=PowerManager.THERMAL_STATUS_SEVERE)
            throw ApiFault(503,"device_busy","手机内存紧张或温度过高。")
        abort=false
        interrupted=null
        releaseOnFinish=false
        remoteJob=job
        data.update { it.copy(stage=Stage.LAN,processed=0,prompt=0,generated=0,
            stopping=false,speed=0.0,layer=0,generationStart=SystemClock.elapsedRealtime()) }
        try {work.execute {runRemote(job,model,s.effective(model))}}
        catch(_:java.util.concurrent.RejectedExecutionException) {
            remoteJob=null
            idle()
            job.done=true
            unavailable()
        }
    }

    @Synchronized private fun cancelRemote(job:ApiCall) {
        if(remoteJob===job) stop()
    }

    private fun runRemote(job:ApiCall,model:Model,config:Config) {
        var wake:PowerManager.WakeLock?=null
        val owner=KvOwner.Lan(job.host.id,job.peerIp,job.keyVersion)
        try {
            job.trace("preparing")
            if(!job.host.validGeneration(job.keyVersion) && !job.host.closed) throw keyRevoked()
            if(abort || job.cancelled || !lan.owns(job.host)) unavailable()
            wake=thermal.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK,"StellaLink:LanInference").apply {
                setReferenceCounted(false)
                acquire(30*60*1000L)
            }
            var held=SystemClock.elapsedRealtime()
            val request=job.request
            val prompt=ChatTemplate.forApi(model,request)
            job.toolFormat=model.toolFormat()
            val limit=request.requestedLimit?.let {
                if(config.limit>0) minOf(config.limit,it) else it
            } ?: config.limit
            val output=AnswerFilter(request.stop,job::offer)
            // Reuse KV prefix only for consecutive requests from the same LAN client
            // within the same active server session and key version; reset otherwise.
            if(kvOwner!=owner || kvDelivery?.reusable!=true) {
                try {resetKv()}
                catch(_:Throwable) {
                    releaseOnFinish=true
                    throw ApiFault(500,"reset_failed","模型状态无法重置，服务已停止。")
                }
            }
            if(!job.host.validGeneration(job.keyVersion) && !job.host.closed) throw keyRevoked()
            if(abort || job.cancelled || !lan.owns(job.host)) unavailable()
            var checked=0L
            val stats=Metrics(Native.generate(engine,prompt.bytes,prompt.boundaries,
                limit,request.temperature ?: config.temperature,request.seed,request.topP
            ) {chunk,processed,total,count,speed,layer->
                if(job.cancelled || abort) return@generate false
                if(!job.started) {job.started=true;job.trace("started")}
                job.processed=processed;job.total=total;job.generated=count
                val now=SystemClock.elapsedRealtime()
                if(now-checked>=700) {
                    checked=now
                    val m=app.memory()
                    if(m.low || m.available<m.threshold) {
                        releaseOnFinish=true
                        interrupted="手机内存不足，已停止局域网推理并释放模型"
                        abort=true
                    } else if(m.heat>=PowerManager.THERMAL_STATUS_SEVERE) {
                        interrupted="手机温度较高，已停止局域网推理"
                        abort=true
                    }
                    if(now-held>=20*60*1000L) { wake.acquire(30*60*1000L);held=now }
                }
                if(chunk.isNotEmpty()) output.push(chunk)
                data.update {it.copy(processed=processed,prompt=total,generated=count,speed=speed,layer=layer)}
                !abort && !job.cancelled && !output.stopped
            })
            if(!job.cancelled) {
                output.push(ByteArray(0),final=true)
                job.finishOutput() // tool choice and output bounds before lease/cache commit
            }
            job.match=output.stopped
            job.result=stats
            if(interrupted!=null) job.failure=ApiFault(503,"device_busy","手机当前无法继续推理。")
        } catch(e:Throwable) {
            if(e is OutOfMemoryError) releaseOnFinish=true
            job.failure=when {
                e is ApiFault -> e
                e.message?.contains("上下文")==true -> ApiFault(400,"context_length_exceeded","输入超过手机当前上下文，请缩短消息。")
                e is IllegalArgumentException -> ApiFault(400,"invalid_request","请检查文本和生成参数。")
                else -> ApiFault(500,"inference_error","手机推理失败，请在手机上检查模型。")
            }
        } finally {
            // Even preparation/validation errors and cancelled output cannot
            // preserve a cache. External invalidations run on this same executor.
            if(engine!=0L && !releaseOnFinish) {
                val keepKv=job.failure==null && job.result?.stopped==false && !job.cancelled && !abort &&
                    interrupted==null && !job.delivery.failed && lan.owns(job.host) &&
                    job.host.validGeneration(owner.keyVersion)
                if(keepKv) {
                    kvOwner=owner
                    kvDelivery=job.delivery
                    runCatching { Native.backend(engine) }.onSuccess { name->
                        data.update {it.copy(backend=name)}
                    }
                } else {
                    try {resetKv()}
                    catch(_:Throwable) {
                        releaseOnFinish=true
                        job.failure=ApiFault(500,"reset_failed","模型状态无法重置，服务已停止。")
                    }
                }
            }
            runCatching { if(wake?.isHeld==true) wake.release() }
            synchronized(this) {
                try {
                    if(releaseOnFinish) runCatching {closeEngine()}.onFailure {
                        job.failure=ApiFault(500,"cleanup_failed","模型释放失败，请在手机上重新加载。")
                    }
                } finally {
                    if(remoteJob===job) remoteJob=null
                    try {
                        idle()
                        data.update {it.copy(processed=0,prompt=0,generated=0,speed=0.0,layer=0,
                            notice=interrupted ?: it.notice)}
                    } finally {job.done=true}
                }
            }
            job.trace("finished",(job.failure?.let {"code=${it.code}"} ?: "code=ok")+" reused=${job.result?.reused ?: 0}")
            // Outside Studio's monitor: the FIFO can reserve the next engine job.
            job.host.finish(job)
        }
    }

    @Synchronized fun stop() {
        abort=true
        if(data.value.stage==Stage.IMAGE) {
            data.update {it.copy(stopping=true)}
            pictures.cancel()
            return
        }
        activeWorker?.cancel()
        if(data.value.streaming || data.value.stage==Stage.LAN) data.update { it.copy(stopping=true) }
        Native.stop(engine)
    }
    @Synchronized fun pause(reason:String) {
        if(data.value.stage==Stage.IMAGE) {stop();message(reason);return}
        if(!data.value.streaming && data.value.stage!=Stage.LAN) return
        interrupted=reason
        stop()
    }
    @Synchronized fun releaseForPressure() {
        if(data.value.stage==Stage.IMAGE) {pause("可用内存不足，已停止生图");return}
        if(data.value.loaded==null && data.value.loading==null && activeWorker==null) return
        if(data.value.busy) {
            releaseOnFinish=true
            pause("可用内存不足，已停止生成并释放模型")
        } else {
            unload()
            message("系统内存紧张，已释放模型")
        }
    }

    fun send() {
        val s=data.value
        val text=s.draft.trim()
        if(s.busy || text.isBlank() || s.loaded==null) return
        if(app.memory().heat>=PowerManager.THERMAL_STATUS_SEVERE) {
            message("手机温度较高，请稍后再试")
            return
        }
        val input=s.chat.turns+Turn(true,text)
        val reply=Turn(false,"",thinking=s.effective(s.loaded).thinking)
        val started=s.chat.copy(model=s.loaded.uri,time=System.currentTimeMillis(),turns=input+reply)
        submit(Stage.INPUT) {
            val config=s.effective(s.loaded)
            val prompt=ChatTemplate.forModel(s.loaded,input,config.thinking)
            val raw=ByteArrayOutputStream()
            data.update {it.copy(draft="",chat=started,processed=0,prompt=0,generated=0,speed=0.0,
                metrics=null,layer=0,generationStart=SystemClock.elapsedRealtime())}
            var last=SystemClock.elapsedRealtime()
            try {
                if(kvOwner!=KvOwner.Local) {
                    try {resetKv()} catch(e:Throwable) {closeEngine();throw e}
                }
                val stats=Native.generate(engine,prompt.bytes,prompt.boundaries,
                    config.limit,config.temperature,Random.nextInt()) {chunk,processed,total,count,speed,layer->
                    raw.write(chunk)
                    val current=SystemClock.elapsedRealtime()
                    if(current-last>=700) {
                        last=current
                        val m=app.memory()
                        if(m.low || m.available<m.threshold) {
                            releaseOnFinish=true;interrupted="内存不足，已停止并释放模型";abort=true
                        }
                    }
                    if(layer>0 && chunk.isEmpty()) {
                        data.update {it.copy(processed=processed,prompt=total,generated=count,speed=speed,layer=layer)}
                        return@generate !abort
                    }
                    val output=if(count>0) raw.toString("UTF-8").trimEnd('\uFFFD') else ""
                    data.update { prev->prev.copy(stage=if(count>0) Stage.OUTPUT else Stage.INPUT,
                        chat=started.copy(turns=input+reply.copy(text=output)),processed=processed,
                        prompt=total,generated=count,speed=speed,layer=layer) }
                    !abort
                }
                val result=Metrics(stats)
                if(result.stopped || abort || releaseOnFinish) {
                    try {resetKv()} catch(e:Throwable) {closeEngine();throw e}
                } else kvOwner=KvOwner.Local
                val actual=Native.backend(engine)
                data.update {it.copy(backend=actual)}
                val answer=raw.toString("UTF-8").trimEnd('\uFFFD')
                if(answer.isBlank()) {
                    data.update {it.copy(chat=s.chat,draft=text,notice=interrupted?:
                        (if(result.stopped) "已停止" else "模型没有返回文本，请换个问题"))}
                } else {
                    val final=started.copy(turns=input+reply.copy(text=answer,note=result.summary()))
                    data.update {it.copy(chat=final,metrics=result,notice=interrupted,
                        history=listOf(final)+it.history.filterNot {h->h.id==final.id})}
                    save()
                }
            } catch(e:Throwable) {
                try {resetKv()} catch(_:Throwable) {closeEngine()}
                data.update {it.copy(chat=s.chat,draft=text)}
                throw e
            }
        }
    }
    override fun onCleared() {
        lan.stop()
        thermal.removeThermalStatusListener(heatChanged)
        stop()
        work.execute {closeEngine()}
        work.shutdown()
    }
}
