package io.stellalink.app

import android.net.Uri
import android.content.Intent
import android.os.ParcelFileDescriptor
import android.system.Os
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.io.ByteArrayOutputStream
import java.io.File
import org.junit.Assert.*
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith

/** Explicitly opt-in, isolated package only. Never writes/copies the actual GGUF. */
@RunWith(AndroidJUnit4::class)
class Qwen4StoragePhoneTest {
    private val runner=InstrumentationRegistry.getInstrumentation()
    private val app=runner.targetContext
    private val library=Library(app)
    private val source=File("/sdcard/Download/StellaLink/Qwen4-35B-A3B-UD-IQ1_M.gguf")
    private fun model():Model {
        assumeTrue(app.packageName.endsWith(".tooltest") && InstrumentationRegistry.getArguments().getString("tool_fixture")=="yes")
        runner.runOnMainSync {app.startActivity(Intent(app,MainActivity::class.java)
            .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_SINGLE_TOP))}
        assertTrue("Actual completed handset model required",source.isFile)
        return ParcelFileDescriptor.open(source,ParcelFileDescriptor.MODE_READ_ONLY).use {
            val fields=Native.inspect(it.fd)
            assertEquals("Native hybrid metadata contract",25,fields.size)
            Model.inspected(Uri.fromFile(source).toString(),source.name,fields).also {m->
                assertTrue(m.qwen4StorageReady)
                assertEquals(m.perToken,m.q4KvBytes+2*m.q4PoolBytes)
            }
        }
    }
    private fun stat(fd:Int)=ParcelFileDescriptor.fromFd(fd).use {Os.fstat(it.fileDescriptor)}
    private fun files()=app.cacheDir.list().orEmpty().filter{it.startsWith("stella-kv-")}.toSet()
    private fun <T> session(m:Model,mode:KvMode,body:(Long,Int)->T):T {
        val config=Config(context=4096,limit=1,threads=4,cacheMiB=256,kvMode=mode)
        val plan=m.allocation(config,app.memory())
        assertTrue("Insufficient safe phone resources: $plan",plan.fits)
        return library.withScratch(plan.storageBytes>0) {scratch->
            val id=ParcelFileDescriptor.open(source,ParcelFileDescriptor.MODE_READ_ONLY).use {
                // Using the exact predicted need also checks native/Kotlin budget parity.
                Native.open(it.fd,config.context,config.threads,plan.cacheMiB,plan.needed,0,scratch)
            }
            try {
                val backend=Native.backend(id)
                assertTrue(backend.startsWith("Stella Qwen4 CPU / "))
                assertTrue(backend.contains(if(mode==KvMode.STORAGE) "KV storage + QSA pools" else "KV RAM + QSA pools"))
                body(id,scratch)
            } finally {Native.close(id)}
        }
    }
    private fun generate(id:Long,m:Model,text:String,cancelAt:Int=Int.MAX_VALUE):Pair<String,Metrics> {
        val prompt=ChatTemplate.forModel(m,listOf(Turn(true,text)),false)
        val output=ByteArrayOutputStream()
        val values=Native.generate(id,prompt.bytes,prompt.boundaries,1,0f,17) {bytes,done,total,_,_,_->
            output.write(bytes)
            !(total>0 && done>=cancelAt && done<total)
        }
        return output.toString("UTF-8") to Metrics(values)
    }

    @Test fun realRamAndStorageMatchAndResetTruncates() {
        val m=model()
        val before=files()
        val text="word ".repeat(m.q4PoolSize*2+7)+"Reply exactly OK."
        var expected=""
        var count=0
        for(mode in listOf(KvMode.RAM,KvMode.STORAGE)) session(m,mode) {id,fd->
            val first=generate(id,m,text)
            assertTrue(first.first.isNotBlank())
            assertTrue(first.second.prompt>m.q4PoolSize)
            assertTrue("Exercise the unfinished final QSA pool",first.second.prompt%m.q4PoolSize!=0)
            if(mode==KvMode.RAM) {
                expected=first.first;count=first.second.prompt
                assertEquals(0L,first.second.kvStorageBytes)
            } else {
                assertEquals(expected,first.first)
                assertEquals(count,first.second.prompt)
                val actual=stat(fd).st_blocks*512L
                assertTrue(actual>0)
                assertEquals(actual,first.second.kvStorageBytes)
            }
            Native.reset(id)
            if(fd>=0) assertEquals(0L,stat(fd).st_size)
            val again=generate(id,m,text)
            assertEquals(first.first,again.first)
            assertEquals(0,again.second.reused)
            Log.i("StellaLinkTest","Qwen4 actual native $mode prompt=${first.second.prompt} generated=${first.second.generated} storage=${first.second.kvStorageBytes} reset=PASS")
        }
        assertEquals(before,files())
    }

    @Test fun storagePrefillCancelCanStartFresh() {
        val m=model()
        val before=files()
        session(m,KvMode.STORAGE) {id,fd->
            val threshold=maxOf(32,m.q4PoolSize*2)
            val canceled=generate(id,m,"word ".repeat(threshold*3)+"Reply exactly OK.",threshold)
            assertTrue("Cancellation must occur during prefill",canceled.second.stopped)
            assertEquals(0,canceled.second.generated)
            assertEquals("Cancelled generation must immediately reclaim its private storage",0L,stat(fd).st_size)
            assertEquals(0L,canceled.second.kvStorageBytes)
            Native.reset(id)
            assertEquals(0L,stat(fd).st_size)
            val fresh=generate(id,m,"Reply exactly OK.")
            assertEquals("OK",fresh.first.trim())
            assertEquals(0,fresh.second.reused)
            assertTrue(fresh.second.kvStorageBytes>0)
            Log.i("StellaLinkTest","Qwen4 native storage prefill cancel / truncate / fresh request PASS")
        }
        assertEquals(before,files())
    }

    @Test fun realThinkingTextArrivesBeforeCompletionWithNoStaleLayer() {
        val m=model()
        session(m,KvMode.STORAGE) {id,_->
            val prompt=ChatTemplate.forModel(m,listOf(Turn(true,"Calculate 17 times 23 and briefly verify the result.")),true)
            val out=ByteArrayOutputStream();val started=android.os.SystemClock.elapsedRealtime()
            val points=mutableListOf<Pair<Long,Int>>()
            var returned=false
            val result=Metrics(Native.generate(id,prompt.bytes,prompt.boundaries,128,0f,17) {bytes,_,_,_,_,layer->
                if(bytes.isNotEmpty()) {
                    assertFalse(returned)
                    assertEquals("Text chunks are not layer-only progress",0,layer)
                    out.write(bytes)
                    val part=Turn(false,out.toString("UTF-8").trimEnd('\uFFFD'),thinking=true).replyParts(live=true)
                    if(!part.complete && part.thoughtCharacters>0 && points.lastOrNull()?.second!=part.thoughtCharacters)
                        points+=android.os.SystemClock.elapsedRealtime()-started to part.thoughtCharacters
                }
                true
            })
            returned=true
            assertTrue("Several live reasoning text updates required",points.size>=3)
            assertTrue("Reasoning must arrive over time, not in one final flush",points.last().first>points.first().first)
            assertTrue(points.zipWithNext().all{(a,b)->b.second>a.second})
            assertTrue(result.generated>3);assertTrue(result.kvStorageBytes>0)
            Log.i("StellaLinkTest","Qwen4 live thinking timestamps_ms_chars=${points.joinToString()} generated=${result.generated} storage=${result.kvStorageBytes}")
            Native.reset(id)
        }
    }

    @Test fun failedOpenPreservesModelAndLeavesNoScratchPath() {
        val m=model()
        val size=source.length();val time=source.lastModified();val before=files()
        val config=Config(context=4096,threads=4,cacheMiB=256,kvMode=KvMode.STORAGE)
        val plan=m.allocation(config,app.memory())
        assertTrue(plan.fits)
        library.withScratch(true) {scratch->
            val failure=runCatching {
                ParcelFileDescriptor.open(source,ParcelFileDescriptor.MODE_READ_ONLY).use {
                    val id=Native.open(it.fd,4096,4,256,plan.needed-1,0,scratch)
                    Native.close(id)
                }
            }
            assertTrue("One byte below the exact budget must be rejected",failure.isFailure)
            assertEquals(0L,stat(scratch).st_size)
        }
        assertEquals(before,files())
        assertEquals(size,source.length());assertEquals(time,source.lastModified())
    }
}
