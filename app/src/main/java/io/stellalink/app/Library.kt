package io.stellalink.app

import android.app.ActivityManager
import android.content.Context
import android.content.Intent
import android.net.Uri
import androidx.core.net.toUri
import androidx.core.content.edit
import android.os.Build
import android.os.ParcelFileDescriptor
import android.os.PowerManager
import android.os.StatFs
import android.provider.OpenableColumns
import android.util.AtomicFile
import android.util.Base64
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.security.SecureRandom
import java.util.Locale
import java.util.UUID

const val MiB = 1_048_576L
const val GiB = 1024L * MiB
fun decimal(value: Double, digits: Int = 1): String =
    String.format(Locale.US, "%.${digits}f",value)
fun capacity(bytes: Long): String = when {
    bytes < 1_000_000L -> "${bytes / 1000} KB"
    bytes < 1_000_000_000L -> "${bytes / 1_000_000} MB"
    else -> decimal(bytes / 1e9,2) + " GB"
}
fun gib(bytes: Long) = decimal(bytes.toDouble() / GiB) + " GiB"
fun generationRate(tokensPerSecond:Double):String = when {
    tokensPerSecond<=0 || !tokensPerSecond.isFinite() -> "计算中"
    tokensPerSecond<1 -> "${decimal(1/tokensPerSecond)} 秒/token"
    else -> "${decimal(tokensPerSecond,2)} token/s"
}

data class Model(
    val uri: String, val file: String, val size: Long, val shared: Long,
    val maxContext: Int, val perToken: Long, val layers: Int, val dim: Int,
    val experts: Int, val top: Int, val slice: Long, val quantId: Int, val vocab: Int = 151936,
    val layerBudget:Long=0,val archCode:Int=-1,val chatCode:Int=-1,val splitCode:Int=-1,
    val typeMask:Long=0,val outputCode:Int=-1,val flags:Int=-1,val recurrentBytes:Long=0,
    val custom:Config?=null,val kvLayers:Int=layers,val headBytes:Long=0,
    val q4KvBytes:Long=0,val q4PoolBytes:Long=0,val q4PoolSize:Int=0,val q4WorkspaceBytes:Long=0
) {
    val deep get() = archCode==2 || (archCode<0 && quantId==19 && vocab==129280 && layers==40 && dim==5120)
    val moe get() = experts > 0
    val title: String get() = if(deep) "DeepSeek V4.1 Flash 1214" else file.substringBeforeLast('.',file)
        .replace(Regex("(?i)[-_.](Q[0-9][A-Za-z0-9_]*|IQ[0-9][A-Za-z0-9_]*|BF16|F16|F32)$"),"")
        .replace(Regex("(?i)^qwen3[-_]"),"Qwen3 ")
    val quant: String get() = when (quantId) {
        8 -> "Q8_0"
        12 -> if(file.contains("Q4_K_M",true)) "Q4_K_M" else "Q4_K"
        14 -> "Q6_K"
        13 -> "Q5_K"
        19 -> if(deep) "UD-IQ1_S" else "IQ1_S"
        2 -> "Q4_0"
        0 -> "FP32"
        1 -> "FP16"
        30 -> "BF16"
        else -> Formats.label(quantId)
    }

    fun json() = JSONArray(listOf(uri,file,size,shared,maxContext,perToken,layers,dim,
        experts,top,slice,quantId,vocab,layerBudget,archCode,chatCode,splitCode,typeMask,outputCode,flags,recurrentBytes,
        custom?.json() ?: JSONObject.NULL,kvLayers,headBytes,q4KvBytes,q4PoolBytes,q4PoolSize,q4WorkspaceBytes))
    companion object {
        fun parse(a: JSONArray) = Model(a.getString(0),a.getString(1),a.getLong(2),a.getLong(3),
            a.getInt(4),a.getLong(5),a.getInt(6),a.getInt(7),a.getInt(8),a.getInt(9),a.getLong(10),a.getInt(11),
            a.optInt(12,151936),a.optLong(13,0),a.optInt(14,-1),a.optInt(15,-1),a.optInt(16,-1),
            a.optLong(17,0),a.optInt(18,-1),a.optInt(19,-1),a.optLong(20,0),a.optJSONArray(21)?.profile(),a.optInt(22,a.getInt(6)),a.optLong(23,0),a.optLong(24,0),a.optLong(25,0),a.optInt(26,0),a.optLong(27,0))

        fun inspected(uri:String,name:String,m:LongArray)=Model(uri,name.take(180),m[0],m[1],m[2].toInt(),m[3],
            m[4].toInt(),m[5].toInt(),m[6].toInt(),m[7].toInt(),m[8],m[9].toInt(),m[10].toInt(),m[11],
            m[12].toInt(),m[13].toInt(),m[14].toInt(),m[15],m[16].toInt(),m[17].toInt(),m[18],kvLayers=m[19].toInt(),headBytes=m[20],q4KvBytes=m.getOrElse(21){0},q4PoolBytes=m.getOrElse(22){0},
            q4PoolSize=m.getOrElse(23){0}.takeIf{it in 2L..256L}?.toInt() ?: 0,q4WorkspaceBytes=m.getOrElse(24){0})
    }
}

val cpuCount get()=Runtime.getRuntime().availableProcessors().coerceAtLeast(1)

enum class KvMode(val label:String) { AUTO("自动"), RAM("内存"), STORAGE("内存 + 存储") }
enum class InferenceEngine(val label:String) { STELLA("StellaLink"), LLAMA("llama.cpp") }
data class Config(val context: Int = 8192, val limit: Int = 0, val threads: Int = minOf(6,cpuCount),
                  val temperature: Float = 0.45f, val thinking: Boolean = false, val cacheMiB: Int = 1536,
                  val gpu: Int = 0, val kvMode:KvMode=KvMode.AUTO, val dotOnly:Boolean=false,
                  val gpuKvLimit:Int=0, val engine:InferenceEngine=InferenceEngine.STELLA,
                  val llamaGpu:Boolean=false,val gpuMiB:Int=0)

fun Config.forModel(model:Model):Config {
    val tokens=if(context==0) model.maxContext else context.coerceAtMost(model.maxContext)
    // An old global GPU preference must not silently opt a 233 GB model
    // into a new experimental path. Its own explicit settings may do so.
    val conservative=model.deep && model.custom==null
    val selected=when {
        model.llamaOnly -> InferenceEngine.LLAMA
        conservative -> InferenceEngine.STELLA
        else -> engine
    }
    if(selected==InferenceEngine.LLAMA) return copy(context=tokens,limit=limit.coerceAtMost(tokens),
        thinking=thinking && model.thoughtControl,gpu=0,kvMode=KvMode.RAM,cacheMiB=0,
        dotOnly=false,gpuKvLimit=0,engine=selected,llamaGpu=llamaGpu && BuildConfig.LLAMA_VULKAN,gpuMiB=0)
    return copy(context=tokens,limit=limit.coerceAtMost(tokens),
        engine=selected,llamaGpu=false,
        thinking=thinking && model.thoughtControl && !conservative,
        gpu=if(conservative || model.pathIssue(gpu)!=null) 0 else gpu)
}

data class Turn(val user: Boolean,val text: String,val note: String = "",val thinking:Boolean=false)
data class Conversation(
    val id: String = UUID.randomUUID().toString(),
    val model: String = "",
    val time: Long = System.currentTimeMillis(),
    val turns: List<Turn> = emptyList()
) {
    val title get() = turns.firstOrNull()?.text?.trim()?.replace('\n',' ')?.take(60).orEmpty()
    fun json() = JSONObject().put("id",id).put("model",model).put("time",time)
        .put("turns",JSONArray().apply {
            for(t in turns) put(JSONArray(listOf(t.user,t.text,t.note,t.thinking)))
        })
    companion object {
        fun parse(j: JSONObject): Conversation {
            val a=j.getJSONArray("turns")
            return Conversation(j.getString("id"),j.getString("model"),j.getLong("time"),
                List(a.length()) { i ->
                    val t=a.getJSONArray(i)
                    val user=t.getBoolean(0)
                    val text=t.getString(1)
                    val thought=if(t.length()>3) t.optBoolean(3) else !user && text.contains("</think>")
                    Turn(user,text,t.optString(2),thought)
                })
        }
    }
}

data class Memory(val available: Long, val total: Long, val threshold: Long,
                  val storage: Long, val heat: Int, val low: Boolean) {
    val usable get() = if(low) 0L else (available-maxOf(threshold*2, total/9, 896*MiB)).coerceAtLeast(0)
    val heatLabel get() = when(heat) {
        0 -> "正常"
        1 -> "轻度发热"
        2 -> "温度升高"
        else -> "需要降温"
    }
}
fun Context.memory(): Memory {
    val info=ActivityManager.MemoryInfo()
    getSystemService(ActivityManager::class.java).getMemoryInfo(info)
    return Memory(info.availMem,info.totalMem,info.threshold,StatFs(cacheDir.path).availableBytes,
        getSystemService(PowerManager::class.java).currentThermalStatus,info.lowMemory)
}

data class Allocation(val base: Long,val cacheMiB: Int,val budget: Long,
                      val storageBytes:Long=0,val storageFits:Boolean=true,val streaming:Boolean=false,
                      val gpuContext:Int=0,val issue:String?=null,val gpuBytes:Long=0) {
    val needed get()=base+cacheMiB*MiB
    val fits get()=issue==null && needed<=budget && storageFits
}

fun Model.allocation(settings: Config,memory: Memory): Allocation {
    val config=settings.forModel(this)
    if(config.engine==InferenceEngine.LLAMA) {
        // llama.cpp mmaps weights, but uses a full in-memory KV allocation.
        // Never report StellaLink disk KV or its expert cache as active here.
        val rounded=(config.context.toLong()+255)/256*256
        val fixed=384*MiB+recurrentBytes+minOf(size,layerBudget.coerceAtLeast(64*MiB))
        if(rounded<=0 || perToken<=0 || fixed<0 || perToken>(Long.MAX_VALUE-fixed)/rounded)
            return Allocation(0,0,memory.usable,issue="无法估算 llama.cpp 缓存，请重新检查模型。")
        val cpu=fixed+perToken*rounded
        val overhead=640*MiB+minOf(size,maxOf(layerBudget,headBytes,64*MiB))+recurrentBytes
        // CPU and GPU share physical memory. If the full model does not fit,
        // keep the mapped CPU route and explain why when loading.
        val fitsGpu=config.llamaGpu && overhead in 1..memory.usable &&
            size in 1..(memory.usable-overhead) && perToken*rounded<=memory.usable-overhead-size
        return if(fitsGpu) Allocation(size+overhead+perToken*rounded,0,memory.usable,gpuContext=config.context)
            else Allocation(cpu,0,memory.usable,streaming=true)
    }
    if(qwen4) return qwen4Allocation(config,memory)
    if(config.gpu.fullGpu) {
        // Weight bytes, one extra layer during growth, at most 16 × 32
        // query heads of FP32 scores, staging and command storage.
        val fixed=shared+320*MiB+2*recurrentBytes
        val step=perToken+perToken/maxOf(1,kvLayers)+2048
        val requested=if(config.gpuKvLimit==0) config.context else minOf(config.context,config.gpuKvLimit)
        val userLimit=if(config.gpuMiB>0) config.gpuMiB*MiB else memory.usable
        val slots=((minOf(memory.usable,userLimit)-fixed)/step).coerceIn(0L,requested.toLong()).toInt()
        val cpuKv=perToken*config.context
        val canStore=memory.storage>=cpuKv+512*MiB
        if(slots>=64) {
            val gpuNeed=fixed+step*slots
            val disk=config.kvMode==KvMode.STORAGE ||
                (config.kvMode==KvMode.AUTO && slots<config.context && canStore)
            if(disk) return Allocation(gpuNeed,0,memory.usable,storageBytes=cpuKv,
                storageFits=canStore,gpuContext=slots)
            // Migration frees device KV one layer at a time. The CPU graph
            // must still fit once it owns the complete remaining prefix.
            val ramNeed=maxOf(gpuNeed,shared+recurrentBytes+256*MiB+cpuKv)
            if(ramNeed<=memory.usable) return Allocation(ramNeed,0,memory.usable,gpuContext=slots)
        }
        // A phone uses one physical heap for CPU and Vulkan. Reserve the CPU
        // window and its KV first. Only the balance can hold GPU layers.
        if(!moe && kvLayers==layers && recurrentBytes==0L && layers>1 && layerBudget in 1..shared) {
            val fixedCpu=256*MiB+layerBudget
            val disk=config.kvMode==KvMode.STORAGE || (config.kvMode==KvMode.AUTO && canStore &&
                fixedCpu+cpuKv+minOf(userLimit,shared+64*MiB)>memory.usable)
            val cpu=fixedCpu+if(disk) 16*MiB else cpuKv
            val gpuBudget=minOf(userLimit,memory.usable-cpu)
            if(gpuBudget>=64*MiB && requested>=64) {
                return Allocation(cpu+gpuBudget,0,memory.usable,if(disk) cpuKv else 0L,
                    !disk || canStore,streaming=true,gpuContext=requested,gpuBytes=gpuBudget)
            }
        }
        return allocation(config.copy(gpu=0),memory)
    }
    val extra=if(config.gpu==0) 0L else outputBudget(config.gpu)
    val overhead=8*slice+256*MiB+extra+recurrentBytes
    val kv=perToken*config.context
    val canStore=memory.storage>=kv+512*MiB
    val layer=if(layerBudget in 1..shared) layerBudget else shared
    val disk=when(config.kvMode) {
        KvMode.RAM -> false
        KvMode.STORAGE -> true
        KvMode.AUTO -> kv>16*MiB && shared+overhead+kv>memory.usable &&
            (canStore || layer+overhead+kv>memory.usable)
    }
    val resident=overhead+if(disk) 16*MiB else kv
    // Leave room for a single token's active experts when keeping all
    // shared matrices resident would squeeze a requested cache to zero.
    val routing=if(moe) slice*layers*top else 0L
    val target=if(config.cacheMiB<0) routing else minOf(config.cacheMiB*MiB,routing)
    val streamed=!deep && layer<shared && shared+resident+target>memory.usable
    val minimum=resident+if(streamed) layer else shared
    // Match the native prefetch allowance. Keep sequential inference available
    // when RAM is scarce or the caller requests fewer compute threads.
    val ahead=if(deep && config.threads>=4 && minimum+320*MiB<=memory.usable) 320*MiB else 0L
    val base=minimum+ahead
    val free=((memory.usable-base)/MiB).coerceIn(0L,Int.MAX_VALUE.toLong()).toInt()
    val cache=if(moe) minOf(if(config.cacheMiB<0) free else config.cacheMiB,free) else 0
    return Allocation(base,cache,memory.usable,if(disk) kv else 0,!disk || canStore,streamed)
}
// Mirrors q4::TextEngine's checked budget. K/V and FP16 QSA pool keys can be
// backed by KvStore; recurrent state, prefix/selection arrays and bounded I/O stay RAM.
internal const val MAX_KV_STORAGE_BYTES=1L shl 42
internal val Model.qwen4StorageReady get()=qwen4 && q4KvBytes>0 && q4KvBytes<=perToken &&
    q4PoolBytes>0 && q4PoolBytes==(perToken-q4KvBytes)/2 && (perToken-q4KvBytes)%2==0L && q4PoolSize in 2..256 &&
    q4WorkspaceBytes in 16*MiB..4*GiB
internal val Model.needsInspection get()=layerBudget==0L || archCode<0 ||
    (if(qwen4) !qwen4StorageReady else headBytes==0L)

private fun Model.qwen4Allocation(config:Config,memory:Memory):Allocation {
    fun invalid(reason:String)=Allocation(0,0,memory.usable,issue=reason)
    if(!qwen4StorageReady) return invalid("Qwen4 模型索引需要更新，请等待检查或重新导入原文件。")
    return try {
        check(config.context in 64..maxContext && config.cacheMiB>=-1)
        check(shared>=0 && recurrentBytes>=0 && slice>=0)
        val tokens=config.context.toLong()
        val pools=tokens/q4PoolSize
        val store=Math.addExact(Math.multiplyExact(q4KvBytes,tokens),Math.multiplyExact(q4PoolBytes,pools))
        if(store<=0 || store>MAX_KV_STORAGE_BYTES) return invalid("Qwen4 KV 容量超出安全上限，请缩短上下文。")
        val dynamic=Math.addExact(Math.multiplyExact(32L,tokens),Math.multiplyExact(8L,pools))
        val fixed=listOf(shared,recurrentBytes,Math.multiplyExact(8L,slice),384*MiB,q4WorkspaceBytes,dynamic)
            .fold(0L,Math::addExact)
        val ram=Math.addExact(fixed,store)
        val disk=when(config.kvMode) {
            KvMode.RAM -> false
            KvMode.STORAGE -> true
            KvMode.AUTO -> ram>memory.usable
        }
        val base=if(disk) fixed else ram
        val canStore=memory.storage>=Math.addExact(store,512*MiB)
        val free=((memory.usable-base)/MiB).coerceIn(0L,Int.MAX_VALUE.toLong()).toInt()
        val cache=minOf(if(config.cacheMiB<0) free else config.cacheMiB,free)
        Allocation(base,cache,memory.usable,if(disk) store else 0,!disk || canStore)
    } catch(_:ArithmeticException) {
        invalid("Qwen4 索引容量溢出，请重新检查模型并缩短上下文。")
    } catch(_:IllegalStateException) {
        invalid("Qwen4 模型或配置参数无效，请重新检查。")
    }
}
val deviceName: String get() = if(Build.DEVICE=="lhasa") "Xiaomi 18 Fold" else Build.MODEL
val socName: String get() = if(Build.VERSION.SDK_INT >= 31) {
    if(Build.SOC_MODEL.equals("O3",true)) "玄戒 O3" else Build.SOC_MODEL
} else Build.HARDWARE

/** Metadata in app-private preferences. Conversation text and LAN key stay out of Android backup. */
internal class Library(private val ctx: Context) {
    private val prefs=ctx.getSharedPreferences("launch",0)
    private val history=AtomicFile(File(ctx.noBackupFilesDir,"chats-v1.json"))
    private val lanKeyFile=AtomicFile(File(ctx.noBackupFilesDir,"lan-key-v1.txt"))
    private val resolver=ctx.contentResolver

    private fun generateLanKey():String {
        val bytes=ByteArray(32).also { SecureRandom().nextBytes(it) }
        return "sk-sl-"+Base64.encodeToString(bytes,Base64.URL_SAFE or Base64.NO_WRAP or Base64.NO_PADDING)
    }
    @Synchronized fun lanKey():String {
        // AtomicFile.readFully also recovers an interrupted previous write.
        val existing=runCatching { String(lanKeyFile.readFully(),Charsets.UTF_8) }.getOrNull()
        if(existing!=null && Regex("sk-sl-[A-Za-z0-9_-]{43}").matches(existing)) return existing
        return rotateLanKey()
    }
    @Synchronized fun rotateLanKey():String {
        val key=generateLanKey()
        val stream=lanKeyFile.startWrite()
        try {
            stream.write(key.toByteArray(Charsets.UTF_8))
            lanKeyFile.finishWrite(stream)
        } catch(ex:Exception) {
            lanKeyFile.failWrite(stream)
            throw ex
        }
        check(String(lanKeyFile.readFully(),Charsets.UTF_8)==key) {"访问密钥未成功保存"}
        return key
    }

    fun models():List<Model> = runCatching {
        val raw=JSONArray(prefs.getString("library","[]"))
        List(raw.length()){Model.parse(raw.getJSONArray(it))}
    }.getOrDefault(emptyList())

    fun remember(models:List<Model>) {
        prefs.edit {putString("library",JSONArray(models.map{it.json()}).toString())}
    }
    fun config() = Config(prefs.getInt("context",8192),prefs.getInt("limit",0),
        prefs.getInt("threads",minOf(6,cpuCount)).coerceIn(1,cpuCount),
        prefs.getFloat("temp",0.45f),prefs.getBoolean("thinking",false),
        prefs.getInt("cache",1536),prefs.getInt("projection",0).coerceIn(0,4),
        KvMode.entries.getOrElse(prefs.getInt("kvMode",0)){KvMode.AUTO},prefs.getBoolean("dotOnly",false),
        prefs.getInt("gpuKvLimit",0).takeIf{it>=64}?:0,
        InferenceEngine.entries.getOrElse(prefs.getInt("inferenceEngine",0)){InferenceEngine.STELLA},
        prefs.getBoolean("llamaGpu",false),prefs.getInt("gpuMiB",0).takeIf{it>=64}?:0)

    fun configure(c:Config) {
        prefs.edit {
            putInt("context",c.context).putInt("limit",c.limit).putInt("threads",c.threads)
                .putFloat("temp",c.temperature).putBoolean("thinking",c.thinking)
                .putInt("cache",c.cacheMiB).putInt("projection",c.gpu).putInt("kvMode",c.kvMode.ordinal)
                .putBoolean("dotOnly",c.dotOnly).putInt("gpuKvLimit",c.gpuKvLimit)
                .putInt("inferenceEngine",c.engine.ordinal).putBoolean("llamaGpu",c.llamaGpu)
                .putInt("gpuMiB",c.gpuMiB)
        }
    }
    fun inspect(uri:Uri,downloaded:Boolean=false):Model {
        require(uri.scheme=="content") { "请使用系统文件选择器打开 GGUF" }
        val name=resolver.query(uri,arrayOf(OpenableColumns.DISPLAY_NAME),null,null,null)?.use {
            if(it.moveToFirst()) it.getString(0) else null
        } ?: "model.gguf"
        require(!name.endsWith(".stellalink-part",true) && !name.endsWith(".stellalink-merge",true)) {
            "文件仍在下载或合并，请等到 GGUF 校验完成"
        }
        require(!Regex("""-\d{5}-of-\d{5}\.gguf$""",RegexOption.IGNORE_CASE).containsMatchIn(name)) {
            "请选合并完成的单个 GGUF 文件"
        }
        val m=withFile(uri.toString()) { Native.inspect(it.fd) }
        if(!downloaded) resolver.takePersistableUriPermission(uri,Intent.FLAG_GRANT_READ_URI_PERMISSION)
        return Model.inspected(uri.toString(),name,m)
    }
    fun forget(uri:String) {
        runCatching{resolver.releasePersistableUriPermission(uri.toUri(),Intent.FLAG_GRANT_READ_URI_PERMISSION)}
    }
    fun <T> withFile(uri:String,run:(ParcelFileDescriptor)->T):T =
        (resolver.openFileDescriptor(uri.toUri(),"r") ?: error("请重新选择模型文件")).use(run)
    fun <T> withScratch(enabled:Boolean,block:(Int)->T):T {
        if(!enabled) return block(-1)
        val file=File.createTempFile("stella-kv-",".tmp",ctx.cacheDir)
        try {
            return ParcelFileDescriptor.open(file,ParcelFileDescriptor.MODE_READ_WRITE).use {
                // The descriptor lives only as long as the native session. No cache survives a crash.
                check(file.delete()) {"无法创建匿名 KV 临时文件"}
                block(it.fd)
            }
        } finally {if(file.exists()) file.delete()}
    }
    fun conversations():List<Conversation> {
        if(!history.baseFile.exists()) return emptyList()
        val raw=JSONArray(String(history.readFully(),Charsets.UTF_8))
        return List(raw.length()){Conversation.parse(raw.getJSONObject(it))}
    }
    fun save(data:List<Conversation>) {
        val stream=history.startWrite()
        try {
            stream.write(JSONArray(data.map{it.json()}).toString().toByteArray())
            history.finishWrite(stream)
        } catch(ex:Exception) {
            history.failWrite(stream)
            throw ex
        }
    }
}
