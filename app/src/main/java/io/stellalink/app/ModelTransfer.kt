package io.stellalink.app

import android.content.ContentValues
import android.content.Context
import android.net.ConnectivityManager
import android.net.NetworkCapabilities
import android.net.Uri
import androidx.core.net.toUri
import android.os.Environment
import android.os.StatFs
import android.os.SystemClock
import android.provider.MediaStore
import android.system.Os
import android.util.AtomicFile
import org.json.JSONObject
import java.io.EOFException
import java.io.File
import java.io.FileDescriptor
import java.io.IOException
import java.security.MessageDigest
import java.util.UUID
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference
import kotlin.math.min

internal fun storageReserve(bytes:Long)=minOf(2*GiB,maxOf(256*MiB,bytes/32))
internal fun timeLeft(bytes:Long,rate:Long):String {
    if(rate<=0 || bytes<=0) return ""
    val seconds=bytes/rate+if(bytes%rate>0) 1 else 0
    val mins=(seconds+59)/60
    return when {
        seconds<60 -> "约 $seconds 秒"
        mins<60 -> "约 $mins 分钟"
        mins<1440 -> "约 ${mins/60} 小时"+if(mins%60>0) " ${mins%60} 分钟" else ""
        else -> "约 ${decimal(mins/1440.0)} 天"
    }
}
internal enum class Phase { QUEUED, INDEX, WRITING, VERIFYING, PAUSING, PAUSED, ERROR, READY }
internal data class Transfer(
    val choice:ChoiceFile,val wifiOnly:Boolean=true,val id:String=UUID.randomUUID().toString(),
    val uri:String="",val phase:Phase=Phase.QUEUED,val done:Long=0,val total:Long=choice.size,
    val speed:Long=0,val detail:String="",val checked:Long=0,
    val connections:Int=4,val received:Long=done
) {
    init { require(connections in listOf(1,2,4)) }
    val visibleBytes get()=if(phase==Phase.WRITING) maxOf(received,done) else done
    val eta get()=if(phase==Phase.WRITING && speed>0 && visibleBytes>MiB) timeLeft(total-visibleBytes,speed) else ""
    val active get()=phase in listOf(Phase.QUEUED,Phase.INDEX,Phase.WRITING,Phase.VERIFYING,Phase.PAUSING)
    val progress get()=((if(phase==Phase.VERIFYING) checked else visibleBytes).toDouble()/total.coerceAtLeast(1)).coerceIn(0.0,1.0).toFloat()
    val label get()=when(phase) {
        Phase.QUEUED -> "准备下载"
        Phase.INDEX -> if(choice.expected>1) "读取分片索引" else "准备文件"
        Phase.WRITING -> if(choice.expected>1) "正在下载并合并" else "正在下载"
        Phase.VERIFYING -> if(choice.verifiedSource) "正在校验 SHA-256" else "正在检查文件"
        Phase.PAUSING -> "正在暂停"
        Phase.PAUSED -> "已暂停"
        Phase.ERROR -> "下载未完成"
        Phase.READY -> "已保存到下载目录"
    }
    fun json():JSONObject=JSONObject().put("choice",choice.json()).put("wifi",wifiOnly).put("id",id)
        .put("uri",uri).put("done",done).put("total",total).put("ready",phase==Phase.READY)
        .put("receipt",if(phase==Phase.READY) detail else "").put("connections",connections)
    companion object {
        fun restore(o:JSONObject)=Transfer(ChoiceFile.parse(o.getJSONObject("choice")),o.optBoolean("wifi",true),
            o.getString("id"),o.optString("uri"),if(o.optBoolean("ready")) Phase.READY else Phase.PAUSED,
            o.optLong("done"),o.getLong("total"),detail=o.optString("receipt"),connections=o.optInt("connections",1))
    }
}

internal class PendingDownload(ctx:Context) {
    private val file=AtomicFile(File(ctx.noBackupFilesDir,"model-transfer.json"))
    @Synchronized fun read():Transfer? {
        if(!file.baseFile.exists()) return null
        val data=file.readFully()
        return try { Transfer.restore(JSONObject(data.decodeToString())) }
        catch(e:Exception) {
            // Keep an unreadable ticket for recovery. Never touch a file named by invalid data.
            val backup=File(file.baseFile.parentFile,"model-transfer-${UUID.randomUUID()}.invalid")
            if(!file.baseFile.renameTo(backup)) throw e
            throw IllegalStateException("上次的下载记录已损坏并隔离，请重新选择下载",e)
        }
    }
    @Synchronized fun save(value:Transfer?) {
        if(value==null) {file.delete();return}
        val stream=file.startWrite()
        try {
            stream.write(value.json().toString().encodeToByteArray())
            file.finishWrite(stream)
        } catch(t:Throwable) {
            file.failWrite(stream)
            throw t
        }
    }
}
internal class Paused(message:String):IOException(message)
private class BadDigest(val start:Long):IOException("校验未通过，已保留通过验证的部分。请重试")
internal class ModelTransfer(
    ctx:Context,
    initial:Transfer,
    private val stop:()->Boolean,
    private val report:(Transfer,Boolean)->Unit
) {
    private val ctx=ctx.applicationContext as android.app.Application
    private val resolver=this.ctx.contentResolver
    private val net=ctx.getSystemService(ConnectivityManager::class.java)
    private val choice=initial.choice
    private val http=HubClient(stop)
    private val activeConnections=ConcurrentHashMap.newKeySet<HubClient>()
    private val wifiOnly=initial.wifiOnly
    private var task=initial
    @Volatile private var lastChecked=0L
    private var savedAt=initial.done
    private var sampleStart=0L
    private var sampleBytes=0L
    private var lastUi=0L
    private val buffer=ByteArray(512*1024)
    fun interrupt() {
        http.cancel()
        activeConnections.forEach { runCatching {it.cancel()} }
    }
    private fun send(t:Transfer,persist:Boolean=false) {
        task=t
        if(persist) savedAt=t.done
        report(t,persist)
    }
    private fun checkRunning(network:Boolean=true,force:Boolean=false) {
        if(stop() || Thread.currentThread().isInterrupted) throw Paused("已保留进度")
        val now=SystemClock.elapsedRealtime()
        if(network && (force || now-lastChecked>=750)) {
            lastChecked=now
            val caps=net.getNetworkCapabilities(net.activeNetwork)
            if(caps==null || !caps.hasCapability(NetworkCapabilities.NET_CAPABILITY_INTERNET))
                throw Paused("连接网络后可继续")
            if(wifiOnly && !(caps.hasTransport(NetworkCapabilities.TRANSPORT_WIFI) ||
                        caps.hasTransport(NetworkCapabilities.TRANSPORT_ETHERNET)))
                throw Paused("请连接 Wi-Fi 后继续下载")
        }
    }
    private fun room(bytes:Long) {
        val folder=ctx.getExternalFilesDir(null) ?: error("本机存储不可用")
        val available=StatFs(folder.path).availableBytes
        val reserve=storageReserve(choice.size)
        if(available<bytes+reserve) throw Paused("空间不足，还需要腾出 "+capacity(bytes+reserve-available))
    }
    private fun create():Uri {
        val clean=choice.name.replace(Regex("""[\\/:*?"<>|\p{Cc}]"""),"_")
        require(clean.encodeToByteArray().size<=240 && !clean.startsWith(".")) {"文件名过长或无效"}
        val values=ContentValues().apply {
            put(MediaStore.Downloads.DISPLAY_NAME,clean)
            put(MediaStore.Downloads.MIME_TYPE,"application/octet-stream")
            put(MediaStore.Downloads.RELATIVE_PATH,FOLDER)
            put(MediaStore.Downloads.IS_PENDING,1)
        }
        return resolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI,values) ?: error("无法创建下载文件")
    }
    private fun read(fd:FileDescriptor,offset:Long,count:Int) {
        var done=0
        while(done<count) {
            val n=Os.pread(fd,buffer,done,count-done,offset+done)
            if(n<=0) throw EOFException("文件尾部不完整")
            done+=n
        }
    }
    private fun write(fd:FileDescriptor,offset:Long,data:ByteArray,n:Int) {
        var written=0
        while(written<n) {
            val count=Os.pwrite(fd,data,written,n-written,offset+written)
            if(count<=0) throw IOException("写入失败")
            written+=count
        }
    }
    private fun progress(done:Long,checking:Boolean=false,force:Boolean=false,received:Long=done,retry:String="") {
        val now=SystemClock.elapsedRealtime()
        if(!force && now-lastUi<300) return
        lastUi=now
        if(checking) send(task.copy(checked=done,phase=Phase.VERIFYING,speed=0))
        else {
            val rate=(received-sampleBytes)*1000/(now-sampleStart).coerceAtLeast(1)
            send(task.copy(done=done,received=received,speed=rate.coerceAtLeast(0),phase=Phase.WRITING,detail=retry),
                done-savedAt>=64*MiB || force)
            if(now-sampleStart>3000) {sampleBytes=received; sampleStart=now}
        }
    }
    private fun prefix(fd:FileDescriptor,plan:GgufLayout,have:Long):Long {
        val header=plan.prefix
        if(header.isEmpty()) return have
        var at=0
        while(at<min(have,header.size.toLong())) {
            checkRunning(false)
            val length=min(buffer.size.toLong(),min(have,header.size.toLong())-at).toInt()
            read(fd,at.toLong(),length)
            for(i in 0 until length) require(buffer[i]==header[at+i]) {"远端索引已改变，请取消后重新选择"}
            at+=length
        }
        if(have<header.size) write(fd,0,header,header.size)
        return maxOf(have,header.size.toLong())
    }
    private fun download(fd:FileDescriptor,plan:GgufLayout,have:Long) {
        var at=prefix(fd,plan,have)
        sampleStart=SystemClock.elapsedRealtime()
        sampleBytes=at
        progress(at,force=true)
        for(part in plan.sections) {
            if(at>=part.end) continue
            if(at<part.destination) {
                require(part.destination-at<=65536)
                val padding=ByteArray((part.destination-at).toInt())
                write(fd,at,padding,padding.size)
                at=part.destination
            }
            if(task.connections>1 && part.end-at>=4*MiB) {
                parallel(fd,part,at,plan.size)
                at=part.end
                continue
            }
            var retries=0
            while(at<part.end) {
                checkRunning(force=true)
                room(plan.size-at)
                val end=minOf(part.end,at+64*MiB)
                fun source(position:Long)=position-part.destination+part.sourceHeader.size
                try {
                    http.range(choice.repo,part.file,source(at),source(end)) { input ->
                        while(at<end) {
                            checkRunning()
                            val n=input.read(buffer,0,min(buffer.size.toLong(),end-at).toInt())
                            if(n<=0) throw EOFException("连接中断")
                            checkRunning()
                            write(fd,at,buffer,n)
                            at+=n
                            progress(at)
                        }
                    }
                    retries=0
                } catch(problem:IOException) {
                    checkRunning(force=true)
                    if(problem is Paused || (problem is NetStatus && problem.status in listOf(401,403,404)) ||
                        ++retries>4) throw problem
                    send(task.copy(done=at,detail="网络中断，正在重试 $retries / 4",speed=0),true)
                    repeat(5 shl retries) {checkRunning(); Thread.sleep(100)}
                }
            }
        }
        progress(at,force=true)
        Os.fsync(fd)
        require(Os.fstat(fd).st_size==plan.size) {"文件大小异常"}
    }
    private class Slice(val first:Long,val end:Long) {
        val written=AtomicLong(first)
        @Volatile var retry=0
    }
    /**
     * The file is shared only by non-overlapping positional writes. A ticket always
     * records the contiguous prefix. File length alone can include unwritten holes.
     */
    private fun parallel(fd:FileDescriptor,part:Section,from:Long,total:Long) {
        val threads=task.connections
        val pool=Executors.newFixedThreadPool(threads)
        val abort=AtomicBoolean()
        val failure=AtomicReference<Throwable?>()
        var prefix=from
        var jobs=listOf<Slice>()
        fun frontier():Long {
            for(job in jobs) {
                val at=job.written.get()
                if(at<job.end) return at
            }
            return jobs.lastOrNull()?.end ?: prefix
        }
        try {
            while(prefix<part.end) {
                checkRunning(force=true)
                room(total-prefix)
                val length=minOf(part.end-prefix,threads*32*MiB)
                val start=prefix
                jobs=List(threads){i -> Slice(start+length*i/threads,start+length*(i+1)/threads)}
                val latch=java.util.concurrent.CountDownLatch(jobs.size)
                for(job in jobs) pool.execute {
                    val source=HubClient {stop() || abort.get()}
                    activeConnections.add(source)
                    try {
                        val data=ByteArray(512*1024)
                        var at=job.first
                        fun pos(p:Long)=p-part.destination+part.sourceHeader.size
                        while(at<job.end && !abort.get()) {
                            checkRunning(force=true)
                            try {
                                source.range(choice.repo,part.file,pos(at),pos(job.end)) { input ->
                                    while(at<job.end && !abort.get()) {
                                        checkRunning()
                                        val n=input.read(data,0,minOf(data.size.toLong(),job.end-at).toInt())
                                        if(n<=0) throw EOFException("连接中断")
                                        checkRunning()
                                        write(fd,at,data,n)
                                        at+=n
                                        job.written.set(at)
                                    }
                                }
                            } catch(e:IOException) {
                                if(abort.get()) break
                                checkRunning(force=true)
                                if(e is Paused || (e is NetStatus && e.status in listOf(401,403,404)) ||
                                    ++job.retry>4) throw e
                                repeat(5 shl job.retry) {if(!abort.get()){checkRunning();Thread.sleep(100)}}
                            }
                        }
                    } catch(e:Throwable) {
                        failure.compareAndSet(null,e)
                        abort.set(true)
                    } finally {
                        activeConnections.remove(source)
                        latch.countDown()
                    }
                }
                while(!latch.await(160,TimeUnit.MILLISECONDS)) {
                    failure.get()?.let{throw it}
                    checkRunning()
                    val retry=jobs.maxOf{it.retry}
                    val received=start+jobs.sumOf{it.written.get()-it.first}
                    progress(frontier(),received=received,retry=if(retry>0) "连接已重试 $retry 次" else "")
                }
                failure.get()?.let{throw it}
                prefix=frontier()
                check(prefix==start+length) {"分段下载未完成"}
                progress(prefix,force=true)
            }
        } finally {
            abort.set(true)
            activeConnections.forEach { runCatching {it.cancel()} }
            pool.shutdownNow()
            // Never close or trim a descriptor while a worker can still write to it.
            var interrupted=false
            while(!pool.isTerminated) {
                try {pool.awaitTermination(1,TimeUnit.SECONDS)} catch(_:InterruptedException){interrupted=true}
            }
            val safe=frontier()
            if(Os.fstat(fd).st_size>safe) Os.ftruncate(fd,safe)
            if(interrupted) Thread.currentThread().interrupt()
        }
    }
    private fun verify(fd:FileDescriptor,plan:GgufLayout) {
        progress(0,checking=true,force=true)
        if(choice.image) {
            val kind=try {ImageWeights.inspect(fd,plan.size)} catch(_:IllegalArgumentException) {throw BadDigest(0)}
            if((kind==ImageWeights.Kind.GGUF)==choice.safeTensors) throw BadDigest(0)
        } else {
            read(fd,0,4)
            if(buffer[0]!=71.toByte() || buffer[1]!=71.toByte() || buffer[2]!=85.toByte() || buffer[3]!=70.toByte())
                throw BadDigest(0)
        }
        prefix(fd,plan,plan.size)
        for(part in plan.sections) {
            checkRunning(false)
            val sha=MessageDigest.getInstance("SHA-256")
            sha.update(part.sourceHeader)
            var at=part.destination
            while(at<part.end) {
                checkRunning(false)
                val n=min(buffer.size.toLong(),part.end-at).toInt()
                read(fd,at,n)
                sha.update(buffer,0,n)
                at+=n
                progress(at,checking=true)
            }
            if(part.file.digest.isNotEmpty()) {
                val actual=sha.digest().joinToString(""){(it.toInt() and 255).toString(16).padStart(2,'0')}
                if(actual!=part.file.digest) throw BadDigest(if(part.length>0) part.destination else 0)
            }
        }
        progress(plan.size,checking=true,force=true)
    }
    fun run():Transfer {
        checkRunning(force=true)
        send(task.copy(phase=Phase.INDEX,detail="",speed=0,checked=0),true)
        if(task.uri.isEmpty()) room(choice.size)
        val plan=http.plan(choice)
        require(plan.size>=24)
        checkRunning()
        val uri=if(task.uri.isEmpty()) create() else task.uri.toUri()
        send(task.copy(uri=uri.toString(),total=plan.size),true)
        val pending=ownedPending(ctx,uri)
        if(pending) {
            val descriptor=resolver.openFileDescriptor(uri,"rw") ?: error("无法打开本次下载")
            descriptor.use {
                val fd=it.fileDescriptor
                val length=Os.fstat(fd).st_size
                require(length in 0..plan.size && task.done in 0..plan.size) {"临时文件大小异常"}
                // A killed parallel download can leave sparse ranges past the durable frontier.
                val have=minOf(task.done,length)
                if(length!=have) Os.ftruncate(fd,have)
                room(plan.size-have)
                try {
                    download(fd,plan,have)
                    verify(fd,plan)
                    checkRunning(false)
                } catch(e:BadDigest) {
                    Os.ftruncate(fd,e.start)
                    send(task.copy(done=e.start,checked=0),true)
                    throw e
                } finally {
                    val saved=Os.fstat(fd).st_size
                    send(task.copy(done=saved,received=saved,speed=0),true)
                }
            }
            checkRunning(false)
            val values=ContentValues().apply {put(MediaStore.Downloads.IS_PENDING,0)}
            check(resolver.update(uri,values,null,null)==1) {"无法发布已校验的文件"}
        } else {
            // A process can die between publishing and saving its READY state.
            resolver.openFileDescriptor(uri,"r")?.use {
                require(it.statSize==plan.size)
                verify(it.fileDescriptor,plan)
            } ?: error("找不到已下载文件")
        }
        return task.copy(phase=Phase.READY,speed=0,done=plan.size,detail="")
    }
    companion object {
        val FOLDER=Environment.DIRECTORY_DOWNLOADS+"/StellaLink/"
        fun ownedPending(ctx:Context,uri:Uri):Boolean {
            require(uri.scheme=="content" && uri.authority==MediaStore.AUTHORITY)
            val columns=arrayOf(MediaStore.Downloads.OWNER_PACKAGE_NAME,MediaStore.Downloads.RELATIVE_PATH,
                MediaStore.Downloads.IS_PENDING)
            return ctx.contentResolver.query(uri,columns,null,null,null)?.use {
                if(!it.moveToFirst()) return@use false
                require(it.getString(0)==ctx.packageName && it.getString(1)==FOLDER) {"文件归属已改变"}
                it.getInt(2)==1
            } ?: error("无法检查下载文件")
        }
    }
}
