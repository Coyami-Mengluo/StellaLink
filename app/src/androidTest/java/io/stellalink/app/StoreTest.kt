package io.stellalink.app

import androidx.test.ext.junit.runners.AndroidJUnit4
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import java.security.MessageDigest

@RunWith(AndroidJUnit4::class)
class StoreTest {
    @Test fun convertedFilesUseTheFinalQuantizationSuffix() {
        val repo=Repo(Hub.MS,"samples/text-GGUF")
        for(q in listOf("IQ3_S","Q4_K_M","NVFP4","MXFP4","TQ2_0","PTQ1_0","F8_E4M3")) {
            val path="example-f16-"+q.lowercase()+".gguf"
            val f=Artifact(path,1024,"")
            assertEquals(q,ChoiceFile(repo,path,listOf(f)).quant)
        }
    }
    @Test fun combinedOptionsPreservePathsAndOrder() {
        val repo=Repo(Hub.MS,"test-model/another-GGUF")
        val files=listOf("x-00002-of-00002.gguf","x-00001-of-00002.gguf","q/foo.gguf","a-00001-of-00003.gguf")
            .map {Artifact(it,2048L,"")}
        val list=groupFiles(repo,files)
        assertEquals(3,list.size)
        val multi=list.single{it.expected==2}
        assertEquals("x.gguf",multi.name)
        assertTrue(multi.complete)
        assertFalse(list.first{it.expected==3}.complete)
        assertEquals(files[1],multi.files.first())
        assertEquals(multi,ChoiceFile.parse(multi.json()))
        assertEquals(Hub.MS,Repo.direct("https://modelscope.cn/models/a/b/files",Hub.HF)?.hub)
        assertEquals("a/b",Repo.direct("https://huggingface.co/a/b/tree/main",Hub.MS)?.id)
        assertThrows(IllegalArgumentException::class.java){Artifact("../test.gguf",80L,"")}
    }
}

@RunWith(AndroidJUnit4::class)
class StoreNetworkTest {
    @Test fun publicSearchAndRange() {
        val http=HubClient()
        val results=http.search(Hub.MS,"Qwen3-0.6B",true,false)
        assertTrue(results.items.isNotEmpty())
        assertTrue(results.items.any{it.id.contains("Qwen3-0.6B",true)})
        val choices=http.files(Repo(Hub.MS,"Qwen/Qwen3-0.6B-GGUF"))
        val single=choices.single{it.name=="Qwen3-0.6B-Q8_0.gguf"}
        assertTrue(single.verifiedSource)
        val metadata=ModelPreview.read(http,single)
        assertEquals("qwen3",metadata.architecture)
        assertEquals(40960L,metadata.context)
        assertEquals(639446688L,single.size)
        val checked=ModelPreview.inspect(http,single)
        assertEquals(0,checked.archCode)
        assertTrue(checked.denseSupported && checked.thoughtControl)
        assertEquals(8,checked.headFormat)
        val got=http.range(single.repo,single.files.single(),0,32){it.readBytes()}
        assertEquals(32,got.size)
        assertEquals("GGUF",got.decodeToString(0,4))
        val diff=http.search(Hub.MS,"Llama",true,true)
        assertTrue(diff.items.any{it.id.contains("llama",true)})
        val next=http.search(Hub.MS,"Llama",true,true,requireNotNull(diff.next))
        assertNotEquals(diff.items,next.items)
        val ds=http.files(Repo(Hub.MS,"unsloth/DeepSeek-V4.1-Flash-1214-GGUF"))
        val v=ds.single{it.name.endsWith("UD-IQ1_S.gguf")}
        assertTrue(v.verifiedSource)
        assertEquals(232979612925L,v.size)
        assertEquals(5,v.files.size)
    }
    @Test fun deepSeekLiveIndex() {
        val http=HubClient()
        val ds=http.files(Repo(Hub.MS,"unsloth/DeepSeek-V4.1-Flash-1214-GGUF"))
        val choice=ds.single{it.name.endsWith("UD-IQ1_S.gguf")}
        val preview=ModelPreview.read(http,choice)
        assertEquals("deepseek41",preview.architecture)
        assertEquals(1048576L,preview.context)
        val plan=http.plan(choice)
        assertEquals(5847520,plan.prefix.size)
        val inspected=Model.inspected("",choice.name,Native.preview(plan.prefix,plan.size))
        assertTrue(inspected.deep && inspected.thoughtControl && !inspected.denseSupported)
        assertEquals(14,inspected.headFormat)
        assertEquals(plan.size,inspected.size)
        assertEquals(232979609344L,plan.size)
        assertEquals(listOf(5782365,29504,25664,13376,192),plan.sections.map{it.sourceHeader.size})
        val hash=MessageDigest.getInstance("SHA-256").digest(plan.prefix)
            .joinToString(""){(it.toInt() and 255).toString(16).padStart(2,'0')}
        assertEquals("cd8d8c60f67a766237f9594d8100d8d6c259ba929de1b5c5d0c7247de5713052",hash)
        // Keep sizes and offsets intact. A broken control token must fail
        // validation before anyone commits to the full 233 GB download.
        val invalid=plan.prefix.copyOf()
        val marker="<｜User｜>".toByteArray()
        var changed=0
        for(i in 0..invalid.size-marker.size) {
            if(invalid[i]==marker[0] && marker.indices.all{invalid[i+it]==marker[it]}) {
                invalid[i+4]='!'.code.toByte()
                changed++
            }
        }
        assertTrue(changed>0)
        val failure=runCatching{Native.preview(invalid,plan.size)}.exceptionOrNull()
        assertTrue(failure?.message.orEmpty(),failure?.message?.contains("词表")==true)
    }

    @Test fun huggingFaceReachability() {
        val http=HubClient()
        val data=http.search(Hub.HF,"Qwen3-0.6B",true,false)
        assertTrue(data.items.isNotEmpty())
        val files=http.files(Repo(Hub.HF,"Qwen/Qwen3-0.6B-GGUF"))
        assertTrue(files.any{it.verifiedSource && it.size==639446688L})
    }
}
