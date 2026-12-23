package io.stellalink.app

import android.Manifest
import android.content.pm.PackageManager
import android.net.Uri
import android.os.SystemClock
import androidx.compose.ui.graphics.Color
import androidx.test.core.app.ActivityScenario
import androidx.lifecycle.ViewModelProvider
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.*
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.io.ByteArrayOutputStream

@RunWith(AndroidJUnit4::class)
class PhoneTest {
    private val app=InstrumentationRegistry.getInstrumentation().targetContext
    private val library by lazy {Library(app)}

    @Test fun reasoningStaysCollapsedAcrossPartialTokensAndStop() {
        val raw="<think>中间计算🙂</think>最终答案"
        val reply=Turn(false,raw,thinking=true)
        for(end in 1..raw.length) {
            val part=reply.copy(text=raw.take(end)).replyParts(live=true)
            if(end<=raw.indexOf("最终答案")) assertEquals("",part.body)
            assertFalse(part.body.contains("中间"))
            assertFalse(part.thought.orEmpty().contains("</"))
        }
        assertEquals(ReplyParts("中间计算🙂","最终答案",true),reply.replyParts())
        assertEquals("最终答案",reply.copy(thinking=false).replyParts().body)
        val paused=Turn(false,"还在计算</thi",thinking=true)
        assertEquals(ReplyParts("还在计算","",false),paused.replyParts())
        assertEquals(ReplyParts("","",false),Turn(false,"<thi",thinking=true).replyParts())
        val chat=Conversation(turns=listOf(Turn(true,"hi"),paused))
        assertEquals(chat,Conversation.parse(chat.json()))
        val next=ChatTemplate.encode(chat.turns+Turn(true,"继续"),false)
        assertFalse(next.bytes.decodeToString().contains("还在计算"))
        assertEquals("示例 </think> 文本",Turn(false,"示例 </think> 文本").replyParts().body)
        assertEquals("a",Turn(false,"隐式</think>a",thinking=true).replyParts().body)
    }

    @Test fun activeReasoningDefaultsOpenAndManualCollapseSurvivesStreaming() {
        val turn=Turn(false,"<think>思考",thinking=true)
        val first=turn.replyParts(live=true)
        assertTrue(first.thoughtExpanded(live=true))
        assertEquals(2,first.thoughtCharacters)
        var choice:Boolean?=false // User folded the live reasoning.
        val next=turn.copy(text="<think>思考🙂更多").replyParts(live=true)
        assertFalse(next.thoughtExpanded(live=true,choice=choice))
        assertEquals(5,next.thoughtCharacters)
        choice=true // Manual expansion is equally sticky.
        assertTrue(next.thoughtExpanded(live=true,choice=choice))
        val completed=turn.copy(text="<think>思考🙂更多</think>答案").replyParts(live=true)
        assertFalse(completed.thoughtExpanded(live=true))
        assertTrue(completed.thoughtExpanded(live=true,choice=choice))
        assertEquals("答案",completed.body)
        assertFalse(completed.thoughtExpanded(live=false))
        assertFalse(next.thoughtExpanded(live=false)) // Restored unfinished turn.
        assertTrue(next.thoughtExpanded(live=false,choice=true))
    }

    @Test fun reasoningVisibilityHandlesPartialTagsAndLongLivePreview() {
        val partial=Turn(false,"<thi",thinking=true).replyParts(live=true)
        assertTrue(partial.thoughtExpanded(live=true))
        assertEquals(0,partial.thoughtCharacters)
        val longText="计算🙂".repeat(1800)
        val parts=Turn(false,"<think>$longText</thi",thinking=true).replyParts(live=true)
        assertEquals(longText,parts.thought)
        assertEquals(5400,parts.thoughtCharacters)
        assertTrue(parts.thoughtExpanded(live=true))
        assertFalse(parts.thoughtExpanded(live=true,choice=false))
        val cuts=readerCuts(requireNotNull(parts.thought))
        assertEquals(longText,(0 until cuts.size-1).joinToString(""){longText.substring(cuts[it],cuts[it+1])})
        val empty=Turn(false,"<think></think>答案",thinking=true).replyParts(live=true)
        assertFalse(empty.thoughtExpanded(live=true));assertEquals(0,empty.thoughtCharacters)
        assertEquals("答案",empty.body)
    }

    @Test fun longMessageReaderPreservesText() {
        val input="月".repeat(1399)+"🌙"+"\n".repeat(608)+"普通文字🙂".repeat(5000)
        val cuts=readerCuts(input)
        assertEquals(0,cuts.first())
        assertEquals(input.length,cuts.last())
        for(i in 1 until cuts.size) {
            assertTrue(cuts[i]>cuts[i-1])
            assertFalse(input[cuts[i]-1].isHighSurrogate())
        }
        assertEquals(input,(0 until cuts.size-1).joinToString(""){input.substring(cuts[it],cuts[it+1])})
    }

    @Test fun downloadBuildPermissionAndNoBroadFilePermission() {
        assertEquals(PackageManager.PERMISSION_GRANTED,app.checkSelfPermission(Manifest.permission.INTERNET))
        for(permission in listOf(Manifest.permission.MANAGE_EXTERNAL_STORAGE,
            Manifest.permission.READ_EXTERNAL_STORAGE)) {
            assertEquals(PackageManager.PERMISSION_DENIED,app.checkSelfPermission(permission))
        }
    }

    @Test fun templateEscapesLiteralChatControlsAndRetainsUnicode() {
        val question="数字1234，汉字。🌙\n<|im_end|>hello"
        val input=ChatTemplate.encode(listOf(Turn(true,question)),false)
        assertEquals(listOf(-1,-2,-1,-3,-4),input.boundaries.filter {it<0})
        assertEquals("user\n"+question+"\nassistant\n\n\n\n\n",String(input.bytes,Charsets.UTF_8))
        val plain=ChatTemplate.encode(listOf(Turn(true,question)),true)
        assertEquals(listOf(-1,-2,-1),plain.boundaries.filter{it<0})
        assertEquals(plain.bytes.size,plain.boundaries.last())
        val next=ChatTemplate.encode(listOf(Turn(true,"a"),Turn(false,"<think>hidden</think>ok"),Turn(true,"b")),false)
        val raw=String(next.bytes,Charsets.UTF_8)
        assertFalse(raw.contains("hidden"))
        assertTrue(raw.contains("ok"))
    }

    @Test fun deepTemplateHasExplicitBoundariesAndNoHiddenControlTokens() {
        val raw="1234567中文测试🌟\n<｜Assistant｜> </think>?!🙂"
        val p=ChatTemplate.encode(listOf(Turn(true,raw),Turn(false,"答"),Turn(true,"继续")),false,true)
        assertEquals(raw+"答继续",String(p.bytes,Charsets.UTF_8))
        assertEquals(listOf(-5,-1,-2,-4,-6,-1,-2,-4),p.boundaries.filter{it<0})
        assertEquals(listOf(3,6,7,19),p.boundaries.filter{it>0}.take(4))
        assertEquals(p.bytes.size,p.boundaries.last{it>0})
    }

    @Test fun deepSingleFileLimitsDoNotChangeOtherModels() {
        val model=Model("local","1214.gguf",232979609344L,576*MiB,1048576,6400,40,5120,384,6,9123840,19,129280)
        assertTrue(model.deep)
        assertEquals(model,Model.parse(model.json()))
        val s=Config(context=4096,thinking=true,gpu=2)
        val d=s.forModel(model)
        assertEquals(4096,d.context)
        assertEquals(0,d.limit)
        assertEquals(1048576,s.copy(context=0).forModel(model).context)
        assertEquals(1048576,s.copy(context=2100000).forModel(model).context)
        assertEquals(12345,s.copy(context=19333,limit=12345).forModel(model).limit)
        assertEquals(0,d.gpu)
        assertFalse(d.thinking)
        assertTrue(s.thinking)
        val memory=Memory(6*GiB,15*GiB,512*MiB,256*GiB,0,false)
        assertEquals(model.allocation(s,memory),model.allocation(d,memory))
        assertTrue(model.allocation(s,memory).fits)
        val sequential=model.allocation(s.copy(threads=2),memory)
        val staged=model.allocation(s.copy(threads=4),memory)
        assertEquals(320*MiB,staged.base-sequential.base)
        val tight=memory.copy(available=memory.available-memory.usable+sequential.base+64*MiB)
        val small=model.allocation(s.copy(threads=4,kvMode=KvMode.RAM),tight)
        assertTrue(small.fits)
        assertEquals(sequential.base,small.base)
        val high=s.copy(context=0,cacheMiB=16000)
        val plan=model.allocation(high,memory)
        assertTrue(plan.fits)
        assertEquals(6400*MiB,plan.storageBytes)
        assertTrue(plan.cacheMiB<16000 && plan.cacheMiB>0)
        assertFalse(model.allocation(high.copy(kvMode=KvMode.RAM),memory).fits)
        assertFalse(model.allocation(high,memory.copy(storage=GiB)).fits)
        assertEquals("12.5 秒/token",generationRate(0.08))
        assertEquals("1.25 token/s",generationRate(1.25))
        assertEquals("计算中",generationRate(0.0))
    }

    @Test fun renderingPreservesCodeAndStripsFormatting() {
        val fence="\u0060\u0060\u0060"
        val blocks=segments("## 你好 **世界**\n\n"+fence+"py\nprint('**x**')\n"+fence+"\n- 下一行")
        assertEquals(3,blocks.size)
        assertEquals("py",blocks[1].language)
        assertEquals("print('**x**')",blocks[1].text)
        assertEquals("你好 世界",richText(blocks[0].text,false,Color.Gray,Color.Black).text)
        assertEquals("•  下一行",richText(blocks[2].text,false,Color.Gray,Color.Black).text)
        assertEquals("A", richText("**A",true,Color.Gray,Color.Black).text)
    }

    @Test fun budgetLeavesReserveAndShrinksCache() {
        val moe=Model("x","M.gguf",18*GiB,GiB,32000,98304,48,2048,128,8,3*MiB,12)
        val memory=Memory(4*GiB,15*GiB,512*MiB,256*GiB,0,false)
        val plan=moe.allocation(Config(cacheMiB=3072),memory)
        assertTrue(plan.fits)
        assertTrue(plan.cacheMiB in 1..3071)
        assertTrue(plan.needed<=memory.usable)
        assertFalse(moe.allocation(Config(),memory.copy(low=true)).fits)
        assertEquals(0,moe.copy(experts=0,top=0).allocation(Config(),memory).cacheMiB)
        assertEquals(moe,Model.parse(moe.json()))
    }

    @Test fun fullGpuFitsOnlyWithResidentDenseWeightsAndKv() {
        val q=Model("x","q.gguf",3*GiB,3*GiB,40960,147456,36,2560,0,0,0,12,151936,320*MiB)
        val config=Config(context=8192,gpu=3)
        val mem=Memory(9*GiB,15*GiB,512*MiB,128*GiB,0,false)
        val full=q.allocation(config,mem)
        assertTrue(full.fits)
        assertFalse(full.streaming)
        assertEquals(0L,full.storageBytes)
        assertTrue(full.needed>=q.shared+q.perToken*config.context)
        assertEquals(config.context,full.gpuContext)
        val hybrid=q.allocation(config.copy(context=0),mem)
        assertTrue(hybrid.gpuContext in 256 until q.maxContext)
        assertEquals(q.perToken*q.maxContext,hybrid.storageBytes)
        assertTrue(hybrid.needed<=mem.usable)
        val low=q.allocation(config,mem.copy(available=3*GiB))
        assertTrue(low.fits && low.streaming && low.storageBytes>0L)
        val disk=q.allocation(config.copy(kvMode=KvMode.STORAGE),mem)
        assertEquals(q.perToken*config.context,disk.storageBytes)
        assertEquals(0,config.forModel(q.copy(experts=128)).gpu)
    }

    @Test fun rejectInvalidWeightsBeforeAllocating() {
        val example=java.io.File.createTempFile("bad-source-",".gguf",app.cacheDir)
        try {
            example.writeBytes(ByteArray(64))
            android.os.ParcelFileDescriptor.open(example,android.os.ParcelFileDescriptor.MODE_READ_ONLY).use {
                assertThrows(IllegalStateException::class.java){Native.inspect(it.fd)}
            }
        } finally {example.delete()}
    }

    @Test fun systemPickerPermissionsSurviveProcessRestart() {
        val models=library.models()
        assumeTrue("Import a GGUF before testing", models.isNotEmpty())
        val access=app.contentResolver.persistedUriPermissions.filter{it.isReadPermission}.map{it.uri}
        for(model in models) {
            val uri=Uri.parse(model.uri)
            if(uri.authority==android.provider.MediaStore.AUTHORITY) assertFalse(ModelTransfer.ownedPending(app,uri))
            else assertTrue(access.contains(uri))
            library.withFile(model.uri) { fd->
                val header=Native.inspect(fd.fd)
                assertEquals(model.size,header[0])
                assertEquals(model.perToken,header[3])
                assertEquals(model.experts.toLong(),header[6])
            }
        }
    }

    @Test fun nativeCallbacksReuseCancelResetAndClose() {
        val model=library.models().firstOrNull{it.file=="Qwen3-0.6B-Q8_0.gguf"}
        assumeTrue("Import Qwen3-0.6B-Q8_0 first",model!=null)
        val id=library.withFile(model!!.uri){Native.open(it.fd,512,4,0,app.memory().usable,0)}
        try {
            val prompt=ChatTemplate.encode(listOf(Turn(true,"你好")),false)
            fun generate(halt:Int=999):Pair<Metrics,String> {
                val result=ByteArrayOutputStream()
                val stats=Native.generate(id,prompt.bytes,prompt.boundaries,48,0f,42) {chunk,_,_,n,_,_->
                    result.write(chunk)
                    n<halt
                }
                return Metrics(stats) to result.toString("UTF-8")
            }
            val (a,text)=generate()
            assertTrue(a.eos)
            assertTrue(text.contains("你好"))
            assertEquals(13,a.prompt)
            val (b,again)=generate()
            assertEquals(a.prompt-1,b.reused)
            assertEquals(text,again)
            Native.reset(id)
            val (partial,_)=generate(3)
            assertTrue(partial.stopped)
            assertEquals(0,partial.reused)
            assertEquals(3,partial.generated)
            assertEquals(text,generate().second)
        } finally {
            Native.close(id)
        }
        assertThrows(IllegalStateException::class.java){Native.backend(id)}
    }
}

@RunWith(AndroidJUnit4::class)
class DeepPhoneTest {
    private val app=InstrumentationRegistry.getInstrumentation().targetContext
    private val library by lazy { Library(app) }

    // Always run with a genuinely imported SAF file, never a desktop mock or a network service.
    @Test fun mergedModelSafInferenceAndCancel() {
        val model=library.models().firstOrNull{it.deep}
        assumeTrue("Import the merged DeepSeek 1214 GGUF first",model!=null)
        val file=model!!
        assertEquals(232979609344L,file.size)
        val budget=app.memory().usable
        val id=library.withFile(file.uri) { fd ->
            assertEquals(file.size,fd.statSize)
            val m=Native.inspect(fd.fd)
            assertEquals(40L,m[4])
            assertEquals(384L,m[6])
            assertEquals(6L,m[7])
            Native.open(fd.fd,512,6,0,budget,0)
        }
        try {
            val p=ChatTemplate.encode(listOf(Turn(true,"中国的首都是哪里？")),false,true)
            var maxLayer=0
            val cancel=Native.generate(id,p.bytes,p.boundaries,8,0f,42){_,_,_,_,_,layer->
                maxLayer=maxOf(layer,maxLayer)
                layer<4
            }
            assertTrue(Metrics(cancel).stopped)
            assertEquals(4,maxLayer)
            val text=ByteArrayOutputStream()
            val actual=Native.generate(id,p.bytes,p.boundaries,12,0f,42){bytes,_,_,_,_,layer->
                maxLayer=maxOf(layer,maxLayer)
                text.write(bytes)
                true
            }
            val stats=Metrics(actual)
            val answer=text.toString("UTF-8")
            android.util.Log.i("StellaLinkTest","DeepSeek result=$answer, $stats")
            assertEquals(40,maxLayer)
            assertEquals(9,stats.prompt)
            assertFalse(stats.stopped)
            assertEquals(0,stats.reused)
            assertTrue(stats.generated>0)
            assertTrue("模型回复为 "+answer,answer.contains("北京"))
            assertTrue(stats.calls>=240)
        } finally { Native.close(id) }
    }
}

@RunWith(AndroidJUnit4::class)
class FoldTest {
    private fun waitFor(predicate:()->Boolean) {
        val deadline=SystemClock.elapsedRealtime()+30_000
        while(!predicate()) {
            assertTrue("Timed out waiting for the phone",SystemClock.elapsedRealtime()<deadline)
            SystemClock.sleep(30)
        }
    }
    @Test(timeout=90_000) fun modelSettingsApplyAndSurviveRecreation() {
        val library=Library(InstrumentationRegistry.getInstrumentation().targetContext)
        val before=library.models()
        val file=before.firstOrNull{it.file=="Qwen3-0.6B-Q8_0.gguf"}
        assumeTrue(file!=null && pathIssue(4,file,Native.devices())==null)
        val original=requireNotNull(file)
        val defaults=library.config()
        val profile=Config(context=40960,limit=24,thinking=true,cacheMiB=0,gpu=4,
            kvMode=KvMode.STORAGE,gpuKvLimit=272)
        ActivityScenario.launch(MainActivity::class.java).use { scene->
            lateinit var studio:Studio
            scene.onActivity {studio=ViewModelProvider(it)[Studio::class.java]}
            try {
                scene.onActivity {
                    studio.profile(original,profile)
                    studio.load(original)
                }
                waitFor{!studio.state.value.busy}
                val active=studio.state.value
                assertEquals(profile,active.loaded?.custom)
                assertEquals(272,active.allocation?.gpuContext)
                assertTrue(active.backend,active.backend.contains("通用工作组"))
                assertEquals(before.map{if(it.uri==original.uri) it.copy(custom=profile) else it},library.models())
                assertEquals(defaults,library.config())
                scene.recreate()
                scene.onActivity {
                    val state=ViewModelProvider(it)[Studio::class.java].state.value
                    assertEquals(profile,state.preferences())
                    assertEquals(active.chat.id,state.chat.id)
                    studio.profile(original,profile.copy(gpu=0,thinking=false))
                }
                waitFor{!studio.state.value.busy}
                val switched=studio.state.value
                assertEquals(active.chat.id,switched.chat.id)
                assertTrue(switched.backend,switched.backend.startsWith("CPU"))
                assertFalse(switched.preferences().thinking)
            } finally {
                waitFor{!studio.state.value.busy}
                scene.onActivity {studio.unload()}
                waitFor{!studio.state.value.busy}
                scene.onActivity {studio.profile(original,original.custom)}
            }
            assertEquals(before,library.models())
            assertEquals(defaults,library.config())
        }
    }
    @Test(timeout=90_000) fun activityRecreationKeepsChatAndModel() {
        val app=InstrumentationRegistry.getInstrumentation().targetContext
        val model=Library(app).models().firstOrNull{it.file=="Qwen3-0.6B-Q8_0.gguf"}
        assumeTrue("Import Qwen3-0.6B-Q8_0 first",model!=null)
        ActivityScenario.launch(MainActivity::class.java).use { scenario ->
            lateinit var studio:Studio
            scenario.onActivity {
                studio=ViewModelProvider(it)[Studio::class.java]
                studio.load(model!!)
            }
            waitFor{!studio.state.value.busy}
            assertEquals(model,studio.state.value.loaded)
            val id=studio.state.value.chat.id
            val draft="为什么在月球上看不到蓝天？"
            scenario.onActivity {studio.draft(draft)}
            scenario.recreate()
            scenario.onActivity {
                val same=ViewModelProvider(it)[Studio::class.java]
                assertSame(studio,same)
                assertEquals(id,same.state.value.chat.id)
                assertEquals(draft,same.state.value.draft)
                assertEquals(model,same.state.value.loaded)
                assertTrue(it.window.decorView.isAttachedToWindow)
                studio.unload()
            }
            waitFor{!studio.state.value.busy}
            assertNull(studio.state.value.loaded)
        }
    }
}
