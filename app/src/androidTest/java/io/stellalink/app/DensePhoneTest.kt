package io.stellalink.app

import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.*
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.io.ByteArrayOutputStream

/** Requires the real GGUF files and persisted Android document permissions. */
@RunWith(AndroidJUnit4::class)
class DensePhoneTest {
    private val app=InstrumentationRegistry.getInstrumentation().targetContext
    private val library=Library(app)
    private val small="Qwen3-0.6B-Q8_0.gguf"
    private val large="Qwen3-4B-Q4_K_M.gguf"

    private fun use(file:String,config:Config,withoutGpuBudget:Boolean=false,body:(Long)->Unit) {
        val model=library.models().firstOrNull {it.file==file}
        assumeTrue("Import "+file,model!=null)
        val item=requireNotNull(model)
        val plan=item.allocation(config,app.memory())
        assertTrue("Insufficient memory for "+file,plan.fits)
        library.withScratch(plan.storageBytes>0) { scratch ->
            val id=library.withFile(item.uri) {
                Native.open(it.fd,config.context,config.threads,0,plan.budget,config.gpu,
                    scratch,plan.streaming,config.dotOnly,if(withoutGpuBudget) 0 else plan.gpuContext)
            }
            try {body(id)} finally {Native.close(id)}
        }
    }

    private fun ask(id:Long,question:String,stop:Int=20):Pair<String,Metrics> {
        val p=ChatTemplate.encode(listOf(Turn(true,question)),false,false)
        val out=ByteArrayOutputStream()
        val m=Metrics(Native.generate(id,p.bytes,p.boundaries,12,0f,5){bytes,_,_,n,_,_->
            out.write(bytes)
            n<stop
        })
        val answer=out.toString("UTF-8")
        Log.i("StellaLinkTest",Native.backend(id)+" "+m+" answer="+answer.take(60))
        return answer to m
    }

    private fun compare(file:String) {
        val c=Config(context=1024,cacheMiB=0,gpu=3)
        use(file,c) { id ->
            val path=Native.backend(id)
            assertTrue(path,path.startsWith("Vulkan · 全层常驻"))
            val question="中国的首都是哪里？"
            val first=ask(id,question)
            assertTrue(first.first,first.first.contains("北京"))
            val m=first.second
            val submissions=(m.prompt+15)/16+m.generated-1+if(m.eos) 1 else 0
            assertEquals(submissions.toLong(),m.gpuCalls)
            val again=ask(id,question)
            assertEquals(m.prompt-1,again.second.reused)
            assertEquals(first.first,again.first)
            Native.reset(id)
            val stopped=ask(id,"请介绍月球。",2)
            assertEquals(0,stopped.second.reused)
            assertTrue(stopped.second.stopped)
            val restarted=ask(id,question)
            assertEquals(first.first,restarted.first)
            assertEquals(path,Native.backend(id))
        }
    }

    @Test fun qwenSmallFullGraph()=compare(small)
    @Test fun qwenFourFullGraph()=compare(large)
    @Test fun fullModelLimitStartsSmallOnFourB() {
        val item=library.models().firstOrNull {it.file==large}
        assumeTrue(item!=null)
        val config=Config(context=0,cacheMiB=0,gpu=3).forModel(requireNotNull(item))
        assertEquals(item.maxContext,config.context)
        use(large,config) { id ->
            val path=Native.backend(id)
            assertTrue(path,path.contains("KV 256/"))
            val (answer,stats)=ask(id,"中国的首都是哪里？")
            assertTrue(answer,answer.contains("北京"))
            assertTrue(stats.gpuCalls>0)
            assertEquals(0L,stats.kvStorageBytes)
        }
    }
    @Test fun liveThinkingNeverExposesPartialThought() {
        use(small,Config(context=1024,cacheMiB=0,gpu=3)) { id ->
            val p=ChatTemplate.encode(listOf(Turn(true,"一加一等于几？只回答数字。")),true,false)
            val out=ByteArrayOutputStream()
            var sawThought=false
            var earlyBody=false
            val stats=Metrics(Native.generate(id,p.bytes,p.boundaries,512,0f,17){bytes,_,_,n,_,_->
                out.write(bytes)
                val text=out.toString("UTF-8")
                val parts=Turn(false,text,thinking=true).replyParts(live=true)
                if(n>0 && "</think>" !in text) {
                    sawThought=sawThought || !parts.thought.isNullOrEmpty()
                    earlyBody=earlyBody || parts.body.isNotEmpty()
                }
                true
            })
            val final=Turn(false,out.toString("UTF-8"),thinking=true).replyParts()
            Log.i("StellaLinkTest","thinking tokens="+stats.generated+" answer="+final.body.take(40))
            assertFalse(earlyBody)
            assertTrue(sawThought)
            assertTrue(final.complete && final.body.contains("2"))
            assertFalse(final.body.contains("<think>"))
        }
    }
    @Test fun crossAttentionGrid() {
        use(small,Config(context=2048,cacheMiB=0,gpu=3)) { id ->
            val q="今天是晴天。".repeat(88)+"\n中国的首都是哪里？"
            val sample=ask(id,q)
            assertTrue(sample.second.prompt>256)
            assertTrue(sample.second.gpuCalls>8)
            assertTrue(sample.first,sample.first.contains("北京"))
            Native.reset(id)
            assertTrue(Native.backend(id).contains("KV 256/"))
            val next=ask(id,q)
            assertEquals(0,next.second.reused)
            assertEquals(sample.first,next.first)
        }
    }
    @Test fun manualGpuLimitWithStorage() {
        use(small,Config(context=40960,cacheMiB=0,gpu=4,kvMode=KvMode.STORAGE,gpuKvLimit=272)) { id ->
            assertTrue(Native.backend(id).contains("KV 256/272"))
            val (answer,stats)=ask(id,"今天是晴天。".repeat(88)+"\n中国的首都是哪里？")
            assertTrue(answer,answer.contains("北京"))
            assertTrue(stats.gpuCalls>0 && stats.kvStorageBytes>0)
            assertTrue(Native.backend(id).contains("KV 已转到存储"))
        }
    }
    @Test fun storageUsesSafeCpuFallback() {
        use(small,Config(context=512,cacheMiB=0,gpu=3,kvMode=KvMode.STORAGE),withoutGpuBudget=true) { id ->
            assertTrue(Native.backend(id).contains("回退原因"))
            val sample=ask(id,"中国的首都是哪里？")
            assertTrue(sample.first.contains("北京"))
            assertEquals(0L,sample.second.gpuCalls)
            assertTrue(sample.second.kvStorageBytes>0)
        }
    }
    @Test fun spillDeviceKvToStorageAndKeepContext() {
        val model=library.models().firstOrNull {it.file==small}
        assumeTrue("Import "+small,model!=null)
        val item=requireNotNull(model)
        val query="今天是晴天。".repeat(88)+"\n中国的首都是哪里？"
        library.withScratch(true) { scratch ->
            // 272 forces one growth past 256 followed by a handoff between
            // batches. No application preferences or model data are changed.
            val id=library.withFile(item.uri) {
                Native.open(it.fd,2048,6,0,app.memory().usable,3,scratch,gpuContext=272)
            }
            try {
                assertTrue(Native.backend(id).contains("KV 256/272"))
                val (text,stats)=ask(id,query)
                assertTrue(stats.prompt>272)
                assertTrue(text,text.contains("北京"))
                assertEquals(17L,stats.gpuCalls)
                assertTrue(stats.kvStorageBytes>=272L*item.perToken)
                assertTrue(Native.backend(id).contains("KV 已转到存储"))
                val again=ask(id,query)
                assertEquals(stats.prompt-1,again.second.reused)
                assertEquals(text,again.first)
                Native.reset(id)
                android.os.ParcelFileDescriptor.fromFd(scratch).use {
                    assertEquals(0L,android.system.Os.fstat(it.fileDescriptor).st_size)
                }
            } finally {Native.close(id)}
        }
    }
    @Test fun selectCpuKernel() {
        val device=Native.devices()
        var reference=""
        for(only in listOf(true,false)) {
            use(small,Config(context=512,cacheMiB=0,dotOnly=only)) { id ->
                val sample=ask(id,"中国的首都是哪里？")
                if(only) reference=sample.first
                assertTrue(sample.first.contains("北京"))
                assertEquals(reference,sample.first)
                assertEquals(!only && device.contains("I8MM") && device.contains("DotProd"),
                    Native.backend(id).contains("I8MM"))
            }
        }
    }
}
