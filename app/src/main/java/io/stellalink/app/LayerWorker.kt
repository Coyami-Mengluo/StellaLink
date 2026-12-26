package io.stellalink.app

import android.app.Application
import android.os.ParcelFileDescriptor
import android.os.PowerManager
import android.os.SystemClock
import android.system.Os
import android.system.OsConstants
import android.system.StructStat
import java.io.IOException
import java.io.InputStream
import java.net.Socket
import java.security.MessageDigest
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference
import kotlin.concurrent.thread

/** The cache belongs to one selected document on one HTTPS server. Only
 * regular files with a stable inode and sub-second change time may reuse
 * the digest. A model replacement, edit or server restart forces a re-read. */
internal class LayerDigest {
    private data class Identity(val dev:Long,val inode:Long,val bytes:Long,val mtime:Long,
        val mtimeNs:Long,val ctime:Long,val ctimeNs:Long)
    private fun StructStat.identity()=Identity(st_dev,st_ino,st_size,st_mtim.tv_sec,st_mtim.tv_nsec,
        st_ctim.tv_sec,st_ctim.tv_nsec)
    private var verified:Pair<Identity,String>?=null
    fun read(file:ParcelFileDescriptor,size:Long,checkLive:()->Unit,progress:(Int)->Unit):String {
        checkLive()
        val fd=file.fileDescriptor
        val info=Os.fstat(fd)
        val before=info.identity()
        check(size==before.bytes && size>0) {"模型大小已变化，请重新导入"}
        val stable=OsConstants.S_ISREG(info.st_mode) && before.inode>0 && before.ctimeNs!=0L
        if(stable) verified?.takeIf{it.first==before}?.let{return it.second}
        verified=null
        val hash=MessageDigest.getInstance("SHA-256")
        val block=ByteArray(1024*1024)
        var offset=0L
        var percent=-1
        while(offset<size) {
            checkLive()
            val next=(100L*offset/size).toInt()
            if(next!=percent) {progress(next);percent=next}
            val n=Os.pread(fd,block,0,minOf(block.size.toLong(),size-offset).toInt(),offset)
            check(n>0) {"无法完整读取协同模型"}
            hash.update(block,0,n)
            offset+=n
        }
        check(before==Os.fstat(fd).identity()) {"校验时文件发生变化，请重试"}
        val value=hash.digest().joinToString("") {"%02x".format(it)}
        if(stable) verified=before to value
        return value
    }
}

/** Owned by one dedicated HTTPS listener. No plaintext, model path or
 * arbitrary native handle is accepted from the peer. */
internal class LayerWorker(
    private val app:Application,private val library:Library,val model:Model,private val preferGpu:Boolean,
    private val begin:(LayerWorker,LanHost,Int)->Config,private val finish:(LayerWorker)->Unit,
    private val progress:(String,Int)->Unit,private val notice:(String)->Unit
) {
    private class Run(val socket:Socket,val version:Int) {
        val cancelled=AtomicBoolean()
        @Volatile var engine=0L
        fun cancel() {
            if(!cancelled.compareAndSet(false,true)) return
            if(engine!=0L) Native.stop(engine)
            thread(isDaemon=true,name="StellaLink-layer-close") {runCatching {socket.close()}}
        }
        fun checkpoint(server:LanHost) {
            if(cancelled.get() || server.closed) throw IOException("分层推理已停止")
            if(!server.validGeneration(version)) throw keyRevoked()
        }
    }
    private val active=AtomicReference<Run?>(null)
    fun cancel(except:Int?=null) {active.get()?.takeUnless{it.version==except}?.cancel()}

    private val digest=LayerDigest()

    private fun open(file:ParcelFileDescriptor,plan:LayerPlan,config:Config):LongArray {
        val memory=app.memory()
        check(!memory.low && memory.heat<PowerManager.THERMAL_STATUS_SEVERE) {"请等手机降温或释放内存后再试"}
        val budget=memory.usable
        val kv=model.perToken/model.layers*(model.layers-plan.cut)*plan.context
        val base=256*MiB+model.layerBudget+8*model.slice
        val disk=config.kvMode==KvMode.STORAGE || (config.kvMode==KvMode.AUTO && base+kv>budget)
        val free=budget-base-if(disk) 16*MiB else kv
        check(free>=0 && budget>=320*MiB) {"分层可用内存不足，请减小上下文或使用存储辅助"}
        val cache=if(model.moe) minOf(config.cacheMiB.toLong(),free/MiB).toInt() else 0
        return library.withScratch(disk) {scratch->
            Native.openSuffix(file.fd,plan.context,config.threads,cache,budget,scratch,plan.cut,
                plan.layers,plan.width,preferGpu,config.gpu==4)
        }
    }

    fun serve(server:LanHost,socket:Socket,version:Int,plan:LayerPlan,input:InputStream,
              accept:(String)->Unit,write:(ByteArray)->Unit) {
        val job=Run(socket,version)
        if(!active.compareAndSet(null,job)) occupied()
        var admitted=false
        var wake:PowerManager.WakeLock?=null
        val ack:ByteArray
        try {
            job.checkpoint(server)
            val config=begin(this,server,version)
            admitted=true
            plan.verify(model,config.context)
            wake=app.getSystemService(PowerManager::class.java)
                .newWakeLock(PowerManager.PARTIAL_WAKE_LOCK,"StellaLink:Layers")
            wake.setReferenceCounted(false)
            wake.acquire(30*60*1000L)
            var held=SystemClock.elapsedRealtime()
            val stats=library.withFile(model.uri) {file->
                val hash=digest.read(file,model.size,{job.checkpoint(server)}){progress("校验模型  $it%",0)}
                if(hash!=plan.fileHash)
                    throw ApiFault(409,"model_mismatch","两端 GGUF 的 SHA-256 不同，请核对文件。")
                job.checkpoint(server)
                progress("正在准备后 ${plan.layers-plan.cut} 层",0)
                open(file,plan,config).also {job.engine=it[0]}
            }
            job.checkpoint(server)
            val backend=Native.backend(job.engine)
            val route="第 ${plan.cut+1}–${plan.layers} 层  ·  "+backend
            progress(route,0)
            socket.soTimeout=120_000
            accept(plan.accepted(stats[1],stats[2],backend.startsWith("Vulkan")))
            ack=LayerFrames(plan).run(input,{job.checkpoint(server)},write) {pos,n,rows,reply->
                if(SystemClock.elapsedRealtime()-held>=25*60*1000L) {
                    wake.acquire(30*60*1000L)
                    held=SystemClock.elapsedRealtime()
                }
                Native.suffixStep(job.engine,pos,n,rows,reply)
                progress(route,pos+n)
            }
        } catch(e:ApiFault) {
            if(admitted && e.status in listOf(409,422)) notice(e.message)
            throw e
        } catch(e:IOException) {
            throw e
        } catch(e:Throwable) {
            if(!job.cancelled.get() && admitted) notice(e.message?.take(180) ?: "手机无法准备分层推理")
            throw ApiFault(503,"worker_unavailable","无法准备后段模型，请查看手机。")
        } finally {
            try {
                if(job.engine!=0L) Native.close(job.engine)
            } finally {
                runCatching {wake?.takeIf{it.isHeld}?.release()}
                if(admitted) finish(this)
                active.compareAndSet(job,null)
            }
        }
        job.checkpoint(server)
        write(ack)
        server.completed(true)
    }
}
