package io.stellalink.app

import android.net.ConnectivityManager
import android.net.NetworkCapabilities
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import java.io.RandomAccessFile
import java.security.MessageDigest
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith

/** Explicit opt-in only. Uses the app's private test cache, never a library URI.
 * Pass -e corpus owner/repo:quant[,owner/repo:quant...] to fetch selected samples.
 */
@RunWith(AndroidJUnit4::class)
class CorpusPhoneTest {
    private val app=InstrumentationRegistry.getInstrumentation().targetContext
    private val args=InstrumentationRegistry.getArguments()
    private val base=File(app.cacheDir,"stella-gguf-fixtures-v1")
    private val cm=app.getSystemService(ConnectivityManager::class.java)
    private val hub=Hub.valueOf(args.getString("source")?:"MS")
    private fun networkOK():Boolean {
        val caps=cm.getNetworkCapabilities(cm.activeNetwork) ?: return false
        return caps.hasTransport(NetworkCapabilities.TRANSPORT_WIFI) &&
            caps.hasCapability(NetworkCapabilities.NET_CAPABILITY_NOT_METERED)
    }
    private fun specs():List<String> {
        val raw=args.getString("corpus").orEmpty()
        assumeTrue(raw.isNotBlank())
        return raw.split(',').also {require(it.size<=16)}
    }
    private fun note(line:String) { Log.i("StellaCorpus",line) }
    @Test fun catalog() {
        for(spec in specs()) {
            check(networkOK())
            runCatching {
                val client=HubClient()
                if('/' in spec) {
                    val items=client.files(Repo(hub,spec))
                    note(spec+" "+items.filter{it.complete && it.verifiedSource}.joinToString(" "){it.quant+"="+it.size/MiB})
                } else note(spec+" "+client.search(hub,spec,true,false).items.take(8).joinToString(" "){it.id})
            }.onFailure {note(spec+" "+it.message)}
        }
    }
    @Test fun remoteIndex() {
        val failures=mutableListOf<String>()
        for(spec in specs()) {
            check(networkOK())
            runCatching {
                val client=HubClient()
                val q=spec.substringAfter(':')
                val repo=Repo(hub,spec.substringBefore(':'))
                val choice=client.files(repo).first {it.complete && it.verifiedSource &&
                    !it.name.contains("mmproj",true) && (it.quant.equals(q,true) || it.name==q)}
                val model=ModelPreview.inspect(client,choice)
                note("index $spec "+model.family+" "+model.templateLabel+" "+model.tensorSummary+
                    " head="+model.headFormat+" full="+model.denseSupported)
            }.onFailure {note("index $spec ERROR $it");failures.add("$spec $it")}
        }
        check(failures.isEmpty()){failures.joinToString()}
    }
    private fun digest(file:File):String {
        val d=MessageDigest.getInstance("SHA-256")
        file.inputStream().use {input->
            val buf=ByteArray(256*1024)
            while(true) {
                val n=input.read(buf)
                if(n<0) break
                d.update(buf,0,n)
            }
        }
        return d.digest().joinToString(""){"%02x".format(it)}
    }
    private fun download(repo:Repo,f:Artifact,target:File) {
        val tmp=File(base,f.digest+".part")
        check(tmp.createNewFile())
        val pool=Executors.newFixedThreadPool(4)
        try {
            RandomAccessFile(tmp,"rw").use {it.setLength(f.size)}
            val step=16*MiB
            val jobs=(0L until f.size step step).map { start ->
                pool.submit {
                    var pos=start
                    val end=minOf(f.size,start+step)
                    val buf=ByteArray(128*1024)
                    RandomAccessFile(tmp,"rw").use {output->
                        for(attempt in 0..3) {
                            if(pos==end) break
                            check(networkOK() && !Thread.currentThread().isInterrupted)
                            try {
                                output.seek(pos)
                                HubClient().range(repo,f,pos,end) {input->
                                    while(pos<end) {
                                        val n=input.read(buf,0,minOf(end-pos,buf.size.toLong()).toInt())
                                        if(n<=0) throw java.io.EOFException()
                                        output.write(buf,0,n)
                                        pos+=n
                                    }
                                }
                            } catch(e:java.io.IOException) { if(attempt==3) throw e }
                        }
                    }
                    check(pos==end)
                }
            }
            jobs.forEach { it.get() }
            check(digest(tmp)==f.digest && tmp.renameTo(target))
        } finally {
            pool.shutdownNow()
            pool.awaitTermination(60,TimeUnit.SECONDS)
            if(tmp.exists()) tmp.delete()
        }
    }
    @Test fun fetch() {
        val requests=specs()
        check((base.isDirectory || base.mkdirs()) && networkOK())
        for(spec in requests) {
            val repo=Repo(hub,spec.substringBefore(':'))
            val q=spec.substringAfter(':')
            val file=HubClient().files(repo).first { it.expected==1 && it.verifiedSource &&
                !it.name.contains("mmproj",true) && (it.quant.equals(q,true) || it.name==q) }.files.single()
            check(file.size<=3*GiB && base.usableSpace>file.size+4*GiB && networkOK())
            val target=File(base,file.digest+".gguf")
            note("start "+file.path+" "+file.size)
            if(!target.exists()) download(repo,file,target) else check(digest(target)==file.digest)
            note("verified "+file.path+" "+file.digest)
        }
    }
    private fun samples():List<File> {
        val select=specs()
        return base.listFiles().orEmpty().filter { f ->
            f.name.matches(Regex("[a-f0-9]{64}\\.gguf")) &&
                ("all" in select || select.any { f.name.startsWith(it) })
        }.also {check(it.isNotEmpty())}
    }
    /** Diagnostics for public, hash-verified fixtures, never for a user-selected document. */
    @Test fun describe() {
        for(file in samples()) {
            val n=minOf(file.length(),32*MiB).toInt()
            val data=ByteArray(n)
            RandomAccessFile(file,"r").use {it.readFully(data)}
            val b=java.nio.ByteBuffer.wrap(data).order(java.nio.ByteOrder.LITTLE_ENDIAN)
            fun str():String {
                val len=b.long
                require(len in 0..b.remaining().toLong())
                val x=String(data,b.position(),len.toInt(),Charsets.UTF_8)
                b.position(b.position()+len.toInt())
                return x
            }
            fun value(t:Int):Any=when(t) {
                0,1,7->b.get()
                2,3->b.short
                4,5->b.int
                6->b.float
                8->str()
                10,11->b.long
                12->b.double
                else->error("metadata $t")
            }
            check(b.int==0x46554747)
            b.int
            val count=b.long
            val nk=b.long
            val id=file.name.take(8)
            val props=mutableListOf<String>()
            val tokens=mutableListOf<String>()
            repeat(nk.toInt()) {
                val key=str()
                val type=b.int
                if(type==9) {
                    val elem=b.int
                    val len=b.long
                    if(key.startsWith("tokenizer.")) props+=key.substringAfterLast('.')+"[$len]"
                    val sample=mutableListOf<String>()
                    repeat(len.toInt()) { j->
                        val v=value(elem)
                        if(key=="tokenizer.ggml.tokens" && v is String && v.length<=40 && (j<4 ||
                            v in listOf("<|im_start|>","<|user|>","<|end|>","<think>","</think>","<start_of_turn>","<end_of_turn>","<|start_header_id|>","<|eot_id|>","<｜User｜>","[INST]","<|im_end|>","<|endoftext|>")))
                            tokens+="$j=$v"
                        if(len<100) sample+=v.toString()
                    }
                    if(!key.startsWith("tokenizer.")) props+="$key="+sample.joinToString(",")
                } else {
                    val v=value(type).toString()
                    if(!key.startsWith("general.") || key=="general.architecture" || key=="general.name")
                        props+="$key="+v.take(210).replace("\n"," ")
                }
            }
            val descriptors=mutableListOf<String>()
            val types=mutableSetOf<Int>()
            repeat(count.toInt()) {
                val key=str()
                val shape=List(b.int){b.long}
                val t=b.int
                types+=t
                b.long
                if(!key.startsWith("blk.") || key.split('.')[1] in listOf("0","3"))
                    descriptors+=key.removeSuffix(".weight")+"="+shape.joinToString("x")+"/$t"
            }
            note("$id META "+props.joinToString(" "))
            note("$id CONTROL "+tokens.joinToString(" "))
            note("$id INDEX "+types.joinToString(",")+" "+descriptors.joinToString(" "))
        }
    }
    @Test fun generate()=checkResponses(0)
    @Test fun outputLayer()=checkResponses(1)
    @Test fun automatic()=checkResponses(3)
    @Test fun portable()=checkResponses(4)
    private fun checkResponses(gpu:Int) {
        val failures=mutableListOf<String>()
        var count=0
        for(file in samples()) {
            val key=file.name.take(8)
            runCatching {
                android.os.ParcelFileDescriptor.open(file,android.os.ParcelFileDescriptor.MODE_READ_ONLY).use { fd ->
                    val fields=Native.inspect(fd.fd)
                    val model=Model.inspected("test",key,fields)
                    val prefix=ByteArray(minOf(file.length(),16*MiB).toInt())
                    RandomAccessFile(file,"r").use {it.readFully(prefix)}
                    check(Native.preview(prefix,file.length()).contentEquals(fields))
                    check(Native.preview(prefix.copyOf(512),file.length()).isEmpty())
                    check(model==Model.parse(model.json()))
                    note("$key "+model.family+" "+model.templateLabel+" "+model.tensorSummary)
                    check(model.pathIssue(gpu)==null) {model.pathIssue(gpu).orEmpty()}
                    val id=Native.open(fd.fd,1024,minOf(6,cpuCount),0,app.memory().usable,gpu)
                    try {
                        val question=if(model.archCode in listOf(0,1,3,4,10,11)) "中国的首都是哪里？只回答城市名。"
                            else "What is the capital of France? Answer in one word."
                        val prompt=ChatTemplate.forModel(model,listOf(Turn(true,question)),false)
                        fun infer():Pair<String,Metrics> {
                            val bytes=java.io.ByteArrayOutputStream()
                            val result=Metrics(Native.generate(id,prompt.bytes,prompt.boundaries,
                                if(model.chatKind==ChatKind.DISTILL) 384 else 24,0f,42) { data,_,_,_,_,_ ->
                                bytes.write(data)
                                true
                            })
                            return bytes.toString("UTF-8") to result
                        }
                        val (text,metrics)=infer()
                        note("$key "+Native.backend(id)+" prompt="+metrics.prompt+" tokens="+metrics.generated+
                            " result="+text.take(150).replace("\n"," "))
                        check(metrics.generated>0 && text.isNotBlank())
                        if(gpu!=0) {
                            val path=Native.backend(id)
                            check(path.contains(if(gpu==1) "Vulkan 输出层" else "Vulkan · 全层") && metrics.gpuCalls>0){path}
                            if(gpu==4) check(path.contains("通用工作组"))
                        }
                        val body=Turn(false,text).replyParts().body
                        note("$key gpu="+metrics.gpuCalls+" body="+body.take(100).replace("\n"," "))
                        when(key) {
                            "0ed6dab0","0b2e1747","bd258782","f3bdf9cf" -> check(body.contains("北京"))
                            "b1baabd6","ec461c4d","69e85c87","37d43807","2e8040ce","0cf261fa","8d3de552" -> check(body.contains("Paris",true))
                        }
                        Native.reset(id)
                        val second=infer()
                        check(second.first==text && second.second.reused==0)
                        count++
                    } finally {Native.close(id)}
                }
            }.onFailure { note("$key ERROR $it");failures.add("$key $it") }
        }
        note("mode=$gpu passed=$count failed="+failures.size)
        check(failures.isEmpty() && count>0) {failures.joinToString()}
    }
    @Test fun hybridState() {
        val file=samples().single()
        android.os.ParcelFileDescriptor.open(file,android.os.ParcelFileDescriptor.MODE_READ_ONLY).use {fd->
            val model=Model.inspected("test","hybrid",Native.inspect(fd.fd))
            check(model.archCode==10 && model.denseSupported && model.kvLayers in 1 until model.layers)
            val short="中国的首都是哪里？只回答城市名。"
            val long="阅读下面的重复内容，回答最后的问题。\n"+"测试。".repeat(160)+"\n"+short
            for(gpuCap in listOf(0,1024,272)) {
                val mode=if(gpuCap==0) 0 else 4
                val id=Native.open(fd.fd,1024,minOf(6,cpuCount),0,app.memory().usable,mode,gpuContext=gpuCap)
                try {
                    fun ask(turns:List<Turn>,stop:Boolean=false):Pair<String,Metrics> {
                        val p=ChatTemplate.forModel(model,turns,false)
                        val response=java.io.ByteArrayOutputStream()
                        val metrics=Metrics(Native.generate(id,p.bytes,p.boundaries,12,0f,42){bytes,done,_,_,_,_->
                            response.write(bytes)
                            !stop || done<16
                        })
                        return response.toString("UTF-8") to metrics
                    }
                    check(mode==0 || Native.backend(id).contains("通用工作组")){ Native.backend(id) }
                    val first=ask(listOf(Turn(true,short)))
                    check(first.first.contains("北京"))
                    val follow=ask(listOf(Turn(true,short),Turn(false,first.first),Turn(true,"法国的首都呢？只回答城市名。")))
                    note("hybrid cap=$gpuCap follow="+follow.first+" reused="+follow.second.reused)
                    check(follow.second.reused>=first.second.prompt && follow.first.contains("巴黎"))
                    val changed=ask(listOf(Turn(true,short)))
                    check(changed.second.reused==0 && changed.first==first.first)
                    check(ask(listOf(Turn(true,long)),true).second.stopped)
                    val resumed=ask(listOf(Turn(true,short)))
                    check(resumed.second.reused==0 && resumed.first==first.first)
                    Native.reset(id)
                    val (answer,m)=ask(listOf(Turn(true,long)))
                    note("hybrid cap=$gpuCap prompts="+m.prompt+" answer="+answer+" gpu="+m.gpuCalls+" "+Native.backend(id))
                    check(m.reused==0 && m.prompt>272 && answer.contains("北京"))
                    check((mode==0)==(m.gpuCalls==0L))
                    if(gpuCap==272) check(Native.backend(id).contains("KV 已转到内存"))
                    if(gpuCap==1024) check(Native.backend(id).contains("通用工作组"))
                } finally {Native.close(id)}
            }
        }
    }
    @Test fun cleanup() {
        assumeTrue(args.getString("corpus")=="clear-test-cache")
        base.listFiles().orEmpty().filter {it.name.matches(Regex("[a-f0-9]{64}\\.(gguf|part)"))}
            .forEach {check(it.isFile && it.delete())}
        if(base.isDirectory) check(base.delete())
    }
}
