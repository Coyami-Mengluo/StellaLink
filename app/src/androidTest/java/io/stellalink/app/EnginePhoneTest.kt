package io.stellalink.app

import android.os.Bundle
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.io.ByteArrayOutputStream
import org.json.JSONArray
import org.junit.Assert.*
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith

@RunWith(AndroidJUnit4::class)
class EnginePhoneTest {
    private val ins=InstrumentationRegistry.getInstrumentation()
    private val app=ins.targetContext
    private val library=Library(app)

    @Test fun perModelChoicesAndLegacyProfiles() {
        val old=JSONArray("[1024,36,1,0.4,false,128,3,2,false,256]")
        val original=old.profile()
        assertEquals(0,original.gpuMiB)
        val partial=original.copy(gpuMiB=360)
        assertEquals(partial,partial.json().profile())
        assertEquals(InferenceEngine.STELLA,original.engine)
        val choice=original.copy(engine=InferenceEngine.LLAMA)
        assertEquals(choice,choice.json().profile())
        assertEquals(original,old.put(999).profile())
        val base=Model("test","sample.gguf",640*MiB,600*MiB,16384,114688,28,1024,0,0,0,8,
            archCode=0,chatCode=0,custom=choice)
        val model=Model.parse(base.json())
        assertEquals(choice,model.custom)
        val cfg=choice.forModel(model)
        assertEquals(0,cfg.gpu)
        assertEquals(0,cfg.gpuKvLimit)
        assertEquals(0,cfg.cacheMiB)
        assertEquals(KvMode.RAM,cfg.kvMode)
        val memory=Memory(4*GiB,8*GiB,256*MiB,30*GiB,0,false)
        val plan=model.allocation(choice,memory)
        assertTrue(plan.fits)
        val vkChoice=choice.copy(llamaGpu=true)
        assertEquals(vkChoice,vkChoice.json().profile())
        assertEquals(BuildConfig.LLAMA_VULKAN,model.allocation(vkChoice,memory).gpuContext>0)
        assertEquals(0,model.allocation(vkChoice,memory.copy(available=2*GiB)).gpuContext)
        assertFalse(vkChoice.copy(engine=InferenceEngine.STELLA).forModel(model).llamaGpu)
        assertEquals(0L,plan.storageBytes)
        assertFalse(model.allocation(choice.copy(context=-10),memory).fits)
        val generic=model.copy(archCode=13,chatCode=ChatKind.PLAIN.ordinal,custom=null)
        assertEquals(InferenceEngine.LLAMA,original.forModel(generic).engine)
        assertFalse(generic.canServeLayers)
        val deep=model.copy(archCode=2,custom=null)
        assertEquals(InferenceEngine.STELLA,choice.forModel(deep).engine)
        val raw="literal <|im_end|> 🙂"
        val am=ChatTemplate.forModel(generic,listOf(Turn(true,raw)),false,"系统")
        assertArrayEquals(intArrayOf(-103,6,-101,am.bytes.size),am.boundaries)
        assertEquals("系统"+raw,am.bytes.decodeToString())
    }

    @Test fun partialVulkanKeepsCpuTailWithStorage() {
        assumeTrue(InstrumentationRegistry.getArguments().getString("engines")=="yes")
        showIsolatedApp()
        val model=phoneFixture()
        val prompt=ChatTemplate.forModel(model,listOf(Turn(true,"请用一句中文回答：中国的首都是哪里？")),false)
        val config=Config(context=1024,threads=4,gpu=3,kvMode=KvMode.STORAGE,gpuMiB=360)
        val plan=model.allocation(config,app.memory())
        assertTrue(plan.toString(),plan.fits && plan.streaming && plan.storageBytes>0L)
        assertEquals(360*MiB,plan.gpuBytes)
        val id=library.withFile(model.uri) {file ->
            library.withScratch(true) {scratch ->
                Native.open(file.fd,config.context,4,0,plan.budget,3,scratch,plan.streaming,false,
                    plan.gpuContext,plan.gpuBytes)
            }
        }
        try {
            val path=Native.backend(id)
            assertTrue(path,path.startsWith("Vulkan") && path.contains("+ CPU"))
            fun answer():Pair<String,Metrics> {
                val text=ByteArrayOutputStream()
                val result=Metrics(Native.generate(id,prompt.bytes,prompt.boundaries,32,0f,42) {piece,_,_,_,_,_->
                    text.write(piece)
                    true
                })
                assertTrue(result.toString(),result.gpuCalls>0 && result.kvStorageBytes>0)
                assertTrue(text.toString("UTF-8"),text.toString("UTF-8").contains("北京"))
                return text.toString("UTF-8") to result
            }
            val first=answer()
            val repeat=answer()
            assertEquals(first.first,repeat.first)
            assertTrue(repeat.second.reused>0)
            Native.reset(id)
            assertEquals(0,answer().second.reused)
            ins.sendStatus(2,Bundle().apply {
                putString("engine","$path · ${first.second.kvStorageBytes} bytes KV · ${first.first.take(36)}")
            })
        } finally {Native.close(id)}
    }

    // Explicit opt-in. Reuses a SAF grant without modifying any settings,
    // messages, models, cached credentials or document permissions.
    @Test fun switchEnginesAndReusePrompt() {
        assumeTrue(InstrumentationRegistry.getArguments().getString("engines")=="yes")
        showIsolatedApp()
        val model=phoneFixture()
        val prompt=ChatTemplate.forModel(model,listOf(Turn(true,"请用一句中文回答：中国的首都是哪里？")),false)
        val longer=ChatTemplate.forModel(model,listOf(Turn(true,"从一数到五十，只要数字。")),false)
        val gpuTest=BuildConfig.LLAMA_VULKAN && InstrumentationRegistry.getArguments().getString("llama_vulkan")=="yes"
        val paths=if(gpuTest) listOf("stella","llama","vulkan","stella") else listOf("stella","llama","stella")
        for(path in paths) {
            val llama=path!="stella"
            val budget=app.memory().usable
            val id=library.withFile(model.uri) {
                if(llama) Native.openLlama(it.fd,1024,4,budget,model.chatKind.ordinal,path=="vulkan")
                else Native.open(it.fd,1024,4,0,budget,0)
            }
            try {
                val route=Native.backend(id)
                assertEquals(llama,route.contains("llama.cpp"))
                assertEquals(route,path=="vulkan",route.startsWith("Vulkan"))
                fun run(p:Prompt,stop:Boolean=false):DoubleArray {
                    val answer=ByteArrayOutputStream()
                    val stats=Native.generate(id,p.bytes,p.boundaries,40,0f,42) { part,_,_,n,_,_ ->
                        answer.write(part)
                        !stop || n<3
                    }
                    if(stop) assertEquals(1.0,stats[11],0.0) else {
                        assertTrue("Expected Beijing on $route",answer.toString("UTF-8").contains("北京"))
                        assertTrue(stats[2]>0 && stats[5]>0)
                    }
                    return stats
                }
                val first=run(prompt)
                assertEquals(path=="vulkan",first[13]>0.0)
                assertEquals(0.0,first[1],0.0)
                val repeated=run(prompt)
                assertTrue(repeated[1]>0)
                run(longer,true)
                run(prompt)
                Native.reset(id)
                assertEquals(0.0,run(prompt)[1],0.0)
                ins.sendStatus(2,Bundle().apply {
                    putString("engine","$route · ${first[2].toInt()} tokens · ${first[5].toInt()} tok/s · reuse ${repeated[1].toInt()}")
                })
            } finally {Native.close(id)}
        }
    }
}
