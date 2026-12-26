package io.stellalink.app

import android.app.Application
import android.content.*
import android.net.Uri
import android.os.*
import android.provider.MediaStore
import android.provider.OpenableColumns
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import java.io.File
import java.util.UUID
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.roundToInt
import kotlin.random.Random

internal enum class ImageSlot(val label:String) {
    MAIN("主模型"), CLIP_L("CLIP-L"), CLIP_G("CLIP-G"), T5("T5-XXL"),
    LLM("文本编码器 · LLM"), VAE("VAE"), LORA("LoRA")
}

internal enum class PictureMode(val label:String,val steps:Int,val cfg:String,val required:Set<ImageSlot> = emptySet()) {
    CHECKPOINT("SD 1 / 2 / XL · 整合包",20,"7"),
    TURBO("SD Turbo / XL Turbo",4,"1"),
    TURBO_UNET("SD Turbo · 分组件",4,"1",setOf(ImageSlot.CLIP_L,ImageSlot.VAE)),
    UNET("SD · 分组件",20,"7",setOf(ImageSlot.CLIP_L,ImageSlot.VAE)),
    SDXL("SDXL · 分组件",25,"6",setOf(ImageSlot.CLIP_L,ImageSlot.CLIP_G,ImageSlot.VAE)),
    FLUX("FLUX.1 Dev",20,"1",setOf(ImageSlot.CLIP_L,ImageSlot.T5,ImageSlot.VAE)),
    SCHNELL("FLUX.1 Schnell",4,"1",setOf(ImageSlot.CLIP_L,ImageSlot.T5,ImageSlot.VAE)),
    SD3("SD 3 / 3.5",25,"4.5",setOf(ImageSlot.CLIP_L,ImageSlot.CLIP_G,ImageSlot.VAE)),
    ZIMAGE("Z-Image Turbo",9,"1",setOf(ImageSlot.LLM,ImageSlot.VAE)),
    QWEN("Qwen Image",25,"4",setOf(ImageSlot.LLM,ImageSlot.VAE)),
    FLUX2("FLUX.2",20,"1",setOf(ImageSlot.LLM,ImageSlot.VAE)),
    CUSTOM("自定义分组件",20,"5",setOf(ImageSlot.VAE));
    val split get()=required.isNotEmpty()
    val diffusers get()=this==UNET || this==SDXL || this==TURBO_UNET
    fun slotLabel(slot:ImageSlot):String=when {
        slot==ImageSlot.MAIN && split -> "扩散模型"
        slot==ImageSlot.CLIP_L && this==TURBO_UNET -> "文本编码器"
        else -> slot.label
    }
    val extras get()=when (this) {
        CHECKPOINT,TURBO -> listOf(ImageSlot.VAE)
        SD3 -> required.toList()+ImageSlot.T5
        CUSTOM -> ImageSlot.entries.drop(1).dropLast(1)
        else -> required.toList()
    } + ImageSlot.LORA
}
internal enum class PictureDevice(val label:String) { AUTO("自动"),VULKAN("Vulkan"),CPU("CPU") }
internal data class PictureFile(val uri:String,val name:String)
internal data class PictureDraft(
    val mode:PictureMode=PictureMode.CHECKPOINT,val files:Map<ImageSlot,PictureFile> = emptyMap(),
    val device:PictureDevice=PictureDevice.AUTO,val prompt:String="",val negative:String="",
    val width:String="512",val height:String="512",val steps:String=mode.steps.toString(),val seed:String="",
    val cfg:String=mode.cfg,val lora:String="1",val sampler:String="",val scheduler:String="",
    val tiled:Boolean=true,val threads:String=minOf(6,Runtime.getRuntime().availableProcessors()).toString()
) {
    fun validate() {
        require(prompt.isNotBlank()) {"请输入画面描述"}
        require(prompt.length<=8000 && negative.length<=8000 && '\u0000' !in prompt && '\u0000' !in negative) {"每段提示词最多 8000 字，不能含空字符"}
        for(slot in setOf(ImageSlot.MAIN)+mode.required)
            require(!files[slot]?.uri.isNullOrEmpty()) {"请选择 "+slot.label}
        for(d in listOf(width,height)) require(d.toIntOrNull()?.let {it in 128..1536 && it%16==0}==true) {"宽和高应为 128 至 1536 之间的 16 的倍数"}
        require(steps.toIntOrNull() in 1..150) {"采样步数范围为 1 至 150"}
        require(cfg.toDoubleOrNull()?.let {it in 0.0..30.0}==true) {"CFG 应为 0 至 30"}
        require(seed.isBlank() || seed.toIntOrNull()?.let {it>=0}==true) {"种子填 0 至 2147483647，留空随机"}
        require(threads.toIntOrNull() in 1..128) {"线程数应为 1 至 128"}
        if(ImageSlot.LORA in files) require(lora.toDoubleOrNull()?.let {it in -2.0..2.0}==true) {"LoRA 强度应为 -2 至 2"}
        require(device!=PictureDevice.VULKAN || BuildConfig.IMAGE_VULKAN) {"此安装包没有 Vulkan 生图模块"}
    }
    fun payload(output:File,backend:String,actualSeed:Int,ram:Int):Bundle {
        val values=ImageSlot.entries.map {files[it]?.uri.orEmpty()}+
            listOf(prompt.trim(),negative.trim(),backend,sampler,scheduler)
        val values32=intArrayOf(width.toInt(),height.toInt(),steps.toInt(),actualSeed,
            (cfg.toDouble()*100).roundToInt(),threads.toInt(),if(mode.split)1 else 0,
            ram,if(backend=="cpu")0 else ram,if(tiled)1 else 0,
            if(ImageSlot.LORA in files)(lora.toDouble()*100).roundToInt() else 100,
            if(mode==PictureMode.FLUX)350 else 0)
        return Bundle().apply {
            putString("name",output.name)
            putBoolean("diffusers",mode.diffusers)
            putStringArray("fields",values.toTypedArray())
            putIntArray("settings",values32)
        }
    }
}

internal data class PictureState(val draft:PictureDraft=PictureDraft(),val running:Boolean=false,
    val status:String="",val ratio:Float?=null,val result:String="",val detail:String="",
    val lastSeed:Int?=null,val failure:String?=null)

internal class Pictures(private val app:Application) {
    private val prefs=app.getSharedPreferences("picture-files",Context.MODE_PRIVATE)
    private val data=MutableStateFlow(PictureState())
    val state=data.asStateFlow()
    private val cancellation=AtomicBoolean()
    @Volatile private var current:ImageSession?=null
    init {
        val mode=PictureMode.entries.firstOrNull {it.name==prefs.getString("mode",null)}?:PictureMode.CHECKPOINT
        select(mode)
        val last=File(app.filesDir,"picture-last.png")
        if(last.isFile) data.update {it.copy(result=last.path,detail=prefs.getString("detail","").orEmpty(),
            lastSeed=prefs.getInt("seed",-1).takeIf {s->s>=0})}
    }
    fun edit(change:(PictureDraft)->PictureDraft) {
        data.update { if(it.running) it else it.copy(draft=change(it.draft),failure=null) }
    }
    fun select(mode:PictureMode) {
        if(data.value.running) return
        val files=ImageSlot.entries.mapNotNull {slot->
            val key=mode.name+"/"+slot.name
            prefs.getString(key,null)?.let {slot to PictureFile(it,prefs.getString(key+".name",null)?:slot.label)}
        }.toMap()
        edit {it.copy(mode=mode,files=files,steps=mode.steps.toString(),cfg=mode.cfg,sampler="",scheduler="")}
        prefs.edit().putString("mode",mode.name).apply()
    }
    fun file(slot:ImageSlot,uri:Uri?,downloaded:Boolean=false) {
        if(data.value.running) return
        val key=data.value.draft.mode.name+"/"+slot.name
        if(uri==null) {
            edit {it.copy(files=it.files-slot)}
            prefs.edit().remove(key).remove(key+".name").apply()
            return
        }
        runCatching {
            val resolver=app.contentResolver
            val name=resolver.query(uri,arrayOf(OpenableColumns.DISPLAY_NAME),null,null,null)?.use {
                if(it.moveToFirst()) it.getString(0) else null
            } ?: uri.lastPathSegment.orEmpty()
            require(ImageWeights.supported(name)) {"请选择完整的 GGUF 或 SafeTensors 权重，暂不支持 SafeTensors 分片"}
            val persistent=downloaded || runCatching { resolver.takePersistableUriPermission(uri,Intent.FLAG_GRANT_READ_URI_PERMISSION) }.isSuccess
            edit {it.copy(files=it.files+(slot to PictureFile(uri.toString(),name)))}
            if(persistent) prefs.edit().putString(key,uri.toString()).putString(key+".name",name).apply()
            else prefs.edit().remove(key).remove(key+".name").apply()
        }.onFailure {e->data.update {it.copy(failure=e.message?:"读取文件失败")}}
    }

    fun prepare():PictureDraft? {
        val d=data.value.draft
        return try {
            d.validate()
            cancellation.set(false)
            data.update {it.copy(status="准备加载",running=true,ratio=null,failure=null)}
            d
        } catch(e:IllegalArgumentException) {data.update {it.copy(failure=e.message)};null}
    }
    fun cancel() { cancellation.set(true); current?.cancel() }
    fun run(draft:PictureDraft,aborted:()->Boolean) {
        val seed=draft.seed.toIntOrNull()?:Random.nextInt(Int.MAX_VALUE)
        val started=SystemClock.elapsedRealtime()
        val file=File(app.cacheDir,"stella-"+UUID.randomUUID().toString().replace("-","")+".png")
        var error:String?=null
        try {
            val devices=when(draft.device) {
                PictureDevice.CPU->listOf("cpu")
                PictureDevice.VULKAN->listOf("vulkan0")
                PictureDevice.AUTO->if(BuildConfig.IMAGE_VULKAN) listOf("vulkan0","cpu") else listOf("cpu")
            }
            for((attempt,backend) in devices.withIndex()) {
                val memory=app.memory()
                check(memory.heat<PowerManager.THERMAL_STATUS_SEVERE) {"请等待设备降温后再生图"}
                check(memory.usable>=384*MiB) {"可用内存较少，请先释放内存"}
                val available=(memory.usable/MiB).coerceAtMost(Int.MAX_VALUE.toLong()).toInt()
                val route=if(backend=="cpu") "CPU" else "Vulkan"
                val session=ImageSession(app) {stage,done,total->
                    val label=when(stage) {
                        "sampling" -> "采样"
                        "loading" -> "载入权重"
                        "vae_decode" -> "解码图像"
                        "tiling" -> "分块解码"
                        "encoding" -> "保存预览"
                        else -> "准备计算"
                    }
                    val ratio=if(total>0) (done.toFloat()/total).coerceIn(0f,1f) else null
                    val count=if(total>0)"  $done / $total" else ""
                    data.update {it.copy(status="$route  ·  $label$count",ratio=ratio)}
                }
                current=session
                if(cancellation.get() || aborted()) break
                val reason=session.execute(draft.payload(file,backend,seed,available))
                if(cancellation.get() || aborted()) break
                if(reason!=null) {
                    error=if(attempt==0) "$route · $reason" else "$error\n$route · $reason"
                    if(attempt+1==devices.size || session.inputError) break
                    data.update {it.copy(status="Vulkan 未能完成，尝试 CPU",ratio=null)}
                    continue
                }
                check(file.length()>64) {"生成结果不完整"}
                val result=File(app.filesDir,"picture-last.png")
                android.system.Os.rename(file.path,result.path)
                val seconds=(SystemClock.elapsedRealtime()-started)/100/10.0
                val detail=(if(attempt>0)"Vulkan 回退 · " else "")+route+"  ·  "+draft.width+" × "+draft.height+
                    "  ·  种子 "+seed+"  ·  "+seconds+" s"
                prefs.edit().putString("detail",detail).putInt("seed",seed).apply()
                data.update {it.copy(result=result.path,detail=detail,lastSeed=seed,status="已生成",failure=null)}
                error=null
                return
            }
        } catch(e:Exception) {error=e.message?:"生图失败"}
        finally {
            current=null
            file.delete()
            // Only delete the aliases owned by this request, even if its service was stopped.
            for(device in listOf("vulkan0","cpu")) {
                val aliases=File(app.cacheDir,"saf-"+file.name+"-"+device)
                for(dir in listOf("unet","vae","text_encoder","text_encoder_2")) {
                    val folder=File(aliases,dir)
                    File(folder,if(dir.startsWith("text"))"model.safetensors" else "diffusion_pytorch_model.safetensors").delete()
                    folder.delete()
                }
                aliases.delete()
            }
            val stopped=cancellation.get() || aborted()
            data.update {it.copy(running=false,ratio=null,status=when {stopped->"已停止";error!=null->"";else->it.status},
                failure=if(stopped)null else error)}
        }
    }
    fun save():Uri {
        val source=File(data.value.result)
        check(source.isFile) {"请先生成一张图"}
        val resolver=app.contentResolver
        val row=ContentValues().apply {
            put(MediaStore.Images.Media.DISPLAY_NAME,"StellaLink-"+System.currentTimeMillis()+".png")
            put(MediaStore.Images.Media.MIME_TYPE,"image/png")
            put(MediaStore.Images.Media.RELATIVE_PATH,"Pictures/StellaLink")
            put(MediaStore.Images.Media.IS_PENDING,1)
        }
        val uri=checkNotNull(resolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI,row))
        try {
            checkNotNull(resolver.openOutputStream(uri,"w")).use {out->source.inputStream().use {it.copyTo(out)}}
            check(resolver.update(uri,ContentValues().apply{put(MediaStore.Images.Media.IS_PENDING,0)},null,null)>0)
            return uri
        } catch(t:Throwable) {runCatching{resolver.delete(uri,null,null)};throw t}
    }
}

// The serial inference executor owns the reservation. Binder callbacks run on the main
// thread, so the UI stays responsive during model loading and GPU dispatch.
private class ImageSession(val app:Application,val progress:(String,Int,Int)->Unit): ServiceConnection {
    private val finished=CountDownLatch(1)
    private val complete=AtomicBoolean()
    private val cancelled=AtomicBoolean()
    @Volatile private var remote:Messenger?=null
    @Volatile private var failure:String?=null
    @Volatile var inputError=false
        private set
    private lateinit var payload:Bundle
    private fun finish(error:String?) {
        if(complete.compareAndSet(false,true)) {failure=error;finished.countDown()}
    }
    private val replies=Messenger(Handler(Looper.getMainLooper()) {msg->
        if(!complete.get()) when(msg.what) {
            ImageService.EVENT -> progress(msg.data.getString("status").orEmpty(),msg.arg1,msg.arg2)
            ImageService.READY -> finish(null)
            ImageService.FAILURE -> {
                val problem=msg.data.getString("status").orEmpty()
                inputError=problem.contains("文件") || problem.contains("授权")
                finish(problem)
            }
        }
        true
    })
    override fun onServiceConnected(name:ComponentName?,binder:IBinder?) {
        if(complete.get() || binder==null) {finish("无法连接生图服务");return}
        val api=Messenger(binder)
        remote=api
        if(cancelled.get()) {finish("已停止");return}
        try {api.send(Message.obtain(null,ImageService.START).apply{data=payload;replyTo=replies})}
        catch(_:RemoteException) {finish("无法启动生图进程")}
    }
    override fun onServiceDisconnected(name:ComponentName?) { finish("生图进程已退出，请降低分辨率或改用 CPU") }
    override fun onBindingDied(name:ComponentName?) { finish("生图进程连接已失效") }
    override fun onNullBinding(name:ComponentName?) { finish("生图服务不可用") }
    fun cancel() {
        if(!cancelled.compareAndSet(false,true) || complete.get()) return
        val api=remote
        if(api==null || runCatching {api.send(Message.obtain(null,ImageService.STOP))}.isFailure) {
            finish("已停止")
            return
        }
        // Do not rebind a new request to a process while it is still exiting.
        // onServiceDisconnected or the final message normally releases the caller.
        Handler(Looper.getMainLooper()).postDelayed({finish("已停止")},2000)
    }
    fun execute(bundle:Bundle):String? {
        payload=bundle
        if(cancelled.get())return "已停止"
        if(!app.bindService(Intent(app,ImageService::class.java),this,Context.BIND_AUTO_CREATE))
            return "不能连接本地生图服务"
        val binding=SystemClock.elapsedRealtime()
        try {
            while(!finished.await(1,TimeUnit.SECONDS)) {
                if(remote==null && SystemClock.elapsedRealtime()-binding>30_000) return "生图进程启动超时"
                if(app.memory().heat>=PowerManager.THERMAL_STATUS_SEVERE) {cancel();return "设备温度较高，本次已停止"}
            }
            return failure
        } finally {runCatching {app.unbindService(this)}}
    }
}
