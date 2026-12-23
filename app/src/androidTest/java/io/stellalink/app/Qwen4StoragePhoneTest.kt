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
import org.json.JSONArray
import org.json.JSONObject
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

    private data class PrefixRun(val bytes:ByteArray,val stats:Metrics,val prefillMs:Double,val initialProcessed:Int)

    private fun prefixRun(id:Long,prompt:Prompt,limit:Int=3,cancelAt:Int=Int.MAX_VALUE):PrefixRun {
        val output=ByteArrayOutputStream()
        var initial=-1
        val values=Native.generate(id,prompt.bytes,prompt.boundaries,limit,0f,17) {bytes,done,total,_,_,_->
            if(initial<0) initial=done
            output.write(bytes)
            !(total>0 && done>=cancelAt && done<total)
        }
        return PrefixRun(output.toByteArray(),Metrics(values),values[3],initial)
    }

    private fun assertSameGeneration(expected:PrefixRun,actual:PrefixRun) {
        assertEquals(expected.stats.prompt,actual.stats.prompt)
        assertEquals(expected.stats.generated,actual.stats.generated)
        assertEquals(expected.stats.eos,actual.stats.eos)
        assertFalse(expected.stats.stopped);assertFalse(actual.stats.stopped)
        assertArrayEquals(expected.bytes,actual.bytes)
    }

    private fun assertCache(run:PrefixRun,expected:Int) {
        assertEquals("Native reused count",expected,run.stats.reused)
        assertEquals("Initial prefill progress",expected,run.initialProcessed)
        val usage=ApiAnswer("synthetic").message(stats=run.stats,stream=false).getJSONObject("usage")
        assertEquals(expected,usage.getJSONObject("prompt_tokens_details").getInt("cached_tokens"))
    }

    @Test fun exactPrefixContinuationRamAndStorageMatchColdAndInvalidateOnMismatchOrCancel() {
        val m=model();val before=files()
        val user=Turn(true,"Reply exactly OK.")
        val next=Turn(true,"Count from one to ten, separated by commas.")
        val p1=ChatTemplate.forModel(m,listOf(user),false)
        var ramWarm:PrefixRun?=null
        for(mode in listOf(KvMode.RAM,KvMode.STORAGE)) session(m,mode) {id,fd->
            val first=prefixRun(id,p1,limit=1)
            assertCache(first,0);assertEquals(1,first.stats.generated)
            // The final emitted token at limit=1 was never forwarded. The complete
            // live recurrent/PLE/KV state therefore represents exactly p1.prompt.
            val assistant=Turn(false,first.bytes.toString(Charsets.UTF_8))
            val history=listOf(user,assistant)
            val p2=ChatTemplate.forModel(m,history+next,false)
            val warm=prefixRun(id,p2)
            assertCache(warm,first.stats.prompt)
            assertTrue(warm.stats.prompt>first.stats.prompt)
            assertTrue("Exercise decoding as well as prompt prefill",warm.stats.generated>=2)
            if(mode==KvMode.RAM) {
                ramWarm=warm;assertEquals(0L,warm.stats.kvStorageBytes)
            } else {
                assertSameGeneration(requireNotNull(ramWarm),warm)
                assertTrue(warm.stats.kvStorageBytes>0)
                assertEquals(stat(fd).st_blocks*512L,warm.stats.kvStorageBytes)
            }
            // A repeated prompt is NOT a strict extension of the complete retained
            // prefix (it is shorter than the forwarded generated state).
            val cold=prefixRun(id,p2)
            assertCache(cold,0);assertSameGeneration(warm,cold)
            assertTrue(warm.prefillMs>0 && cold.prefillMs>0)
            assertTrue(warm.stats.ttft>0 && cold.stats.ttft>0)

            // Most of the template and the second user turn are the same, but the
            // first user message differs: partial LCP is unsafe for recurrent state.
            val changed=ChatTemplate.forModel(m,listOf(Turn(true,"Reply exactly YES."),assistant,next),false)
            val mismatch=prefixRun(id,changed,limit=1)
            assertCache(mismatch,0)
            Native.reset(id)
            if(fd>=0) assertEquals(0L,stat(fd).st_size)
            val cleanMismatch=prefixRun(id,changed,limit=1)
            assertSameGeneration(mismatch,cleanMismatch)

            // Reprime the short exact prefix. Cancel in the middle of its longer
            // continuation; cleanup must invalidate it without a caller reset.
            val primed=prefixRun(id,p1,limit=1)
            assertCache(primed,0);assertArrayEquals(first.bytes,primed.bytes)
            val cancelPrompt=ChatTemplate.forModel(m,history+Turn(true,"word ".repeat(32)+"Reply OK."),false)
            val canceled=prefixRun(id,cancelPrompt,cancelAt=primed.stats.prompt+16)
            assertCache(canceled,primed.stats.prompt)
            assertTrue("Must cancel inside continued prefill",canceled.stats.stopped)
            assertEquals(0,canceled.stats.generated);assertEquals(0L,canceled.stats.kvStorageBytes)
            if(fd>=0) assertEquals(0L,stat(fd).st_size)
            val recovered=prefixRun(id,p2)
            assertCache(recovered,0);assertSameGeneration(cold,recovered)
            Log.i("StellaLinkTest","Qwen4 prefix $mode cached=${warm.stats.reused}/${warm.stats.prompt} " +
                "cold_prefill_ms=${cold.prefillMs} warm_prefill_ms=${warm.prefillMs} " +
                "cold_ttft_ms=${cold.stats.ttft} warm_ttft_ms=${warm.stats.ttft} " +
                "generated=${warm.stats.generated} mismatch_cached=${mismatch.stats.reused} " +
                "cancel_cached=${canceled.stats.reused} fresh_cached=${recovered.stats.reused} storage=${warm.stats.kvStorageBytes}")
        }
        assertEquals(before,files())
    }

    @Test fun shortStoragePrefixSmoke() {
        val m=model()
        session(m,KvMode.STORAGE) {id,fd->
            val user=Turn(true,"Reply exactly OK.")
            val first=prefixRun(id,ChatTemplate.forModel(m,listOf(user),false),limit=1)
            assertCache(first,0)
            val history=listOf(user,Turn(false,first.bytes.toString(Charsets.UTF_8)))
            val next=ChatTemplate.forModel(m,history+Turn(true,"Count to three."),false)
            val warm=prefixRun(id,next,limit=2)
            assertCache(warm,first.stats.prompt);assertTrue(warm.stats.kvStorageBytes>0)
            val cold=prefixRun(id,next,limit=2)
            assertCache(cold,0);assertSameGeneration(warm,cold)
            Native.reset(id);assertEquals(0L,stat(fd).st_size)
            Log.i("StellaLinkTest","Qwen4 short storage-only prefix smoke cached=${warm.stats.reused}/${warm.stats.prompt} output_match=true reset=PASS")
        }
    }

    @Test fun actualQwen4ToolTemplatesOnlyExtendWithUnchangedLeadingPolicy() {
        // Deterministic, synthetic OpenAI history. No model/phone inference is
        // needed to establish which prompt layouts can be strict token prefixes.
        val user=ApiMessage("user","Look up the fixture observation.")
        val tool=JSONObject().put("type","function").put("function",JSONObject()
            .put("name","lookup").put("description","Read a synthetic observation")
            .put("parameters",JSONObject().put("type","object")))
        val definitions=JSONArray().put(tool)
        fun policy(choice:String)=ToolPolicy.parse(JSONObject().put("tools",definitions).put("tool_choice",choice))
        val first=Qwen4Prompt.encode(listOf(user),emptyList(),false,policy("required"))
        val history=listOf(user,ApiMessage("assistant","",listOf(ApiToolCall("call_fixture","lookup","{}"))),
            ApiMessage("tool","Synthetic observation: 29",toolCallId="call_fixture"))
        val same=Qwen4Prompt.encode(history,emptyList(),false,policy("required"))
        val changed=Qwen4Prompt.encode(history,emptyList(),false,policy("none"))
        fun extendsPrefix(later:Prompt)=later.bytes.size>=first.bytes.size && later.boundaries.size>=first.boundaries.size &&
            later.bytes.copyOf(first.bytes.size).contentEquals(first.bytes) &&
            later.boundaries.copyOf(first.boundaries.size).contentEquals(first.boundaries)
        // Equal plain-piece offsets and trusted control boundaries imply equal
        // original BPE token IDs. Any generated assistant text still needs an exact
        // re-encoding match; this does not promise that a real XML tool call hits.
        assertTrue(extendsPrefix(same))
        assertFalse(extendsPrefix(changed))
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
