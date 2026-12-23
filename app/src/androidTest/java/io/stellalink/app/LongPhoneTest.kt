package io.stellalink.app

import android.os.SystemClock
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.*
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.io.ByteArrayOutputStream

@RunWith(AndroidJUnit4::class)
class LongPhoneTest {
    private val app=InstrumentationRegistry.getInstrumentation().targetContext
    private val library=Library(app)
    private fun stat(fd:Int)=android.os.ParcelFileDescriptor.fromFd(fd).use{android.system.Os.fstat(it.fileDescriptor)}
    private fun model(file:String):Model {
        val item=library.models().firstOrNull {it.file==file}
        assumeTrue("Import "+file,item!=null)
        return item!!
    }
    private fun run(m:Model,mode:KvMode,query:String,context:Int,limit:Int,stopAfter:Int,
                    cache:Int=0,stream:Boolean=false,minimumInput:Int=0):Pair<String,Metrics> {
        val c=Config(context=context,limit=limit,threads=minOf(6,cpuCount),kvMode=mode,cacheMiB=cache)
        val effective=c.forModel(m)
        val p=m.allocation(c,app.memory())
        check(p.fits)
        val input=ChatTemplate.encode(listOf(Turn(true,query)),false,m.deep)
        val t=SystemClock.elapsedRealtime()
        return library.withScratch(p.storageBytes>0) { file ->
            val id=library.withFile(m.uri){Native.open(it.fd,effective.context,c.threads,p.cacheMiB,p.budget,0,file,stream || p.streaming)}
            try {
                val out=ByteArrayOutputStream()
                var logged=-1
                val stats=Metrics(Native.generate(id,input.bytes,input.boundaries,limit,0f,17){chunk,done,total,count,_,layer->
                    if(minimumInput>0 && layer==0 && (logged<0 || done-logged>=if(m.deep) 32 else 1024)) {
                        android.util.Log.i("StellaLinkTest","prefill="+done+"/"+total+" ms="+(SystemClock.elapsedRealtime()-t))
                        logged=done
                    }
                    out.write(chunk)
                    total>=minimumInput && count<stopAfter
                })
                assertTrue("Prompt length "+stats.prompt+" below threshold "+minimumInput,stats.prompt>=minimumInput)
                val diskBytes=if(file>=0) stat(file).st_blocks*512L else 0L
                if(file>=0 && stopAfter>0) assertTrue(diskBytes>0)
                assertEquals(diskBytes,stats.kvStorageBytes)
                val text=out.toString("UTF-8")
                android.util.Log.i("StellaLinkTest","model="+m.file+" mode="+mode+" ctx="+effective.context+
                    " input="+stats.prompt+" output="+stats.generated+" cache="+p.cacheMiB+" disk="+diskBytes+
                    " ms="+(SystemClock.elapsedRealtime()-t)+" answer="+text.take(80))
                Native.reset(id)
                if(file>=0) assertEquals(0L,stat(file).st_size)
                text to stats
            } finally {Native.close(id)}
        }
    }

    @Test fun qwenLongKvMatchesRam() {
        val m=model("Qwen3-0.6B-Q8_0.gguf")
        val prompt="天空是蓝色的。".repeat(300)+"中国的首都是哪里？"
        val a=run(m,KvMode.RAM,prompt,16384,12,12)
        val b=run(m,KvMode.STORAGE,prompt,16384,12,12,stream=true)
        assertTrue(a.second.prompt>1024)
        assertEquals(a.second.prompt,b.second.prompt)
        assertTrue(a.first.isNotBlank())
        assertEquals(a.first,b.first)
    }
    @Test fun qwenCustomAndNoOutputCap() {
        val m=model("Qwen3-0.6B-Q8_0.gguf")
        assertTrue(m.maxContext>8192)
        val long="星空。".repeat(4600)
        val accepted=run(m,KvMode.STORAGE,long,0,10000,0)
        assertTrue(accepted.second.stopped)
        assertTrue(accepted.second.prompt>8192)
        val sample=run(m,KvMode.STORAGE,"请用一句话介绍地球。",10007,0,6)
        assertTrue(sample.first.isNotBlank())
        assertTrue(sample.second.stopped || sample.second.eos)
    }
    @Test fun qwen30MaximumContextAndExpertCache() {
        val m=model("Qwen3-30B-A3B-Q4_K_M.gguf")
        val out=run(m,KvMode.STORAGE,"中国的首都是哪里？",0,12,12,4096)
        assertTrue(out.first.contains("北京"))
    }
    @Test fun qwenOverEightThousand() {
        val m=model("Qwen3-0.6B-Q8_0.gguf")
        val q="星空。".repeat(4190)+"\n中国的首都是哪里？"
        val out=run(m,KvMode.STORAGE,q,0,12,12,minimumInput=8193)
        assertTrue(out.second.prompt>8192)
        assertTrue(out.first.isNotBlank())
    }
    @Test fun qwenNewConversationKeepsWeightsButDropsHistory() {
        checkReset(model("Qwen3-30B-A3B-Q4_K_M.gguf"))
    }
    @Test fun deepNewConversationKeepsWeightsButDropsHistory() {
        val m=library.models().firstOrNull {it.deep}
        assumeTrue(m!=null)
        checkReset(requireNotNull(m))
    }
    private fun checkReset(m:Model) {
        val mem=app.memory()
        val c=Config(context=512,threads=minOf(6,cpuCount),cacheMiB=1536,kvMode=KvMode.STORAGE)
        val a=m.allocation(c,mem)
        assertTrue("Need one expert per layer for this test. Plan=$a available="+mem.available,
            a.fits && a.cacheMiB*MiB>=m.slice*m.layers)
        library.withScratch(true) { fd ->
            val id=library.withFile(m.uri){Native.open(it.fd,512,c.threads,a.cacheMiB,a.budget,0,fd,a.streaming)}
            try {
                val p=ChatTemplate.encode(listOf(Turn(true,"你好")),false,m.deep)
                fun once():Pair<Metrics,String> {
                    val out=ByteArrayOutputStream()
                    val stats=Native.generate(id,p.bytes,p.boundaries,1,0f,17){chunk,_,_,_,_,_->
                        out.write(chunk)
                        true
                    }
                    return Metrics(stats) to out.toString("UTF-8")
                }
                val first=once()
                assertTrue(first.first.cached>0 && first.first.kvStorageBytes>0)
                Native.reset(id)
                assertEquals(0L,stat(fd).st_size)
                val again=once()
                assertEquals(0,again.first.reused)
                assertEquals(first.second,again.second)
                assertTrue(again.first.hits>first.first.hits)
                assertTrue(again.first.read<first.first.read)
                android.util.Log.i("StellaLinkTest",m.title+" weights after reset: cold="+first.first+" warm="+again.first)
            } finally {Native.close(id)}
        }
    }

    @Test fun deepSeekPastIndexerThreshold() {
        val m=library.models().firstOrNull{it.deep}
        assumeTrue(m!=null)
        val q="蓝色盒子里有五支铅笔。".repeat(82)+"请只回答数字，蓝色盒子里有几支铅笔？"
        val out=run(m!!,KvMode.STORAGE,q,0,16,16,1024,minimumInput=513)
        assertTrue(out.second.prompt>512)
        assertTrue(out.first,out.first.trim().trimEnd('。','.') in listOf("5","五"))
    }

    @Test fun denseGpuEightThousand() {
        val m=model("Qwen3-0.6B-Q8_0.gguf")
        val c=Config(context=12288,threads=minOf(6,cpuCount),cacheMiB=0,gpu=3)
        val plan=m.allocation(c,app.memory())
        assertTrue(plan.fits && plan.gpuContext>=c.context)
        val input=ChatTemplate.encode(listOf(Turn(true,"星空。".repeat(4190)+"\n中国的首都是哪里？")),false)
        val id=library.withFile(m.uri){Native.open(it.fd,c.context,c.threads,0,plan.budget,3,gpuContext=plan.gpuContext)}
        try {
            val out=ByteArrayOutputStream()
            val start=SystemClock.elapsedRealtime()
            var last=-1
            val stats=Metrics(Native.generate(id,input.bytes,input.boundaries,12,0f,17){chunk,done,total,_,_,_->
                if(last<0 || done-last>=1024) {
                    android.util.Log.i("StellaLinkTest","GPU input="+done+"/"+total+" ms="+(SystemClock.elapsedRealtime()-start))
                    last=done
                }
                out.write(chunk)
                true
            })
            val text=out.toString("UTF-8")
            android.util.Log.i("StellaLinkTest","GPU long "+Native.backend(id)+" "+stats+" answer="+text.take(60))
            assertTrue(Native.backend(id).startsWith("Vulkan · 全层"))
            assertTrue(stats.prompt>8192 && stats.gpuCalls>512)
            assertTrue(text,text.contains("北京"))
            Native.reset(id)
            assertTrue(Native.backend(id).contains("KV 256/"))
        } finally {Native.close(id)}
    }
}
