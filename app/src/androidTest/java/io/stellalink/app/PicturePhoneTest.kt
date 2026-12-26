package io.stellalink.app

import android.app.Application
import android.graphics.BitmapFactory
import android.net.Uri
import android.content.ContentValues
import android.net.ConnectivityManager
import android.net.NetworkCapabilities
import android.provider.MediaStore
import android.os.Bundle
import android.os.SystemClock
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import java.security.MessageDigest
import kotlin.concurrent.thread
import org.junit.Assert.*
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith

@RunWith(AndroidJUnit4::class)
class PicturePhoneTest {
    private val ins=InstrumentationRegistry.getInstrumentation()
    private val app=ins.targetContext.applicationContext as Application
    private val dir get()=requireNotNull(app.getExternalFilesDir(null))
    private val fixture get()=File(dir,"fixture-image.gguf")
    private fun session():Pictures {
        assumeTrue("Only on a disposable test installation",app.packageName.endsWith(".tooltest"))
        assumeTrue("Copy an SD 1.5 model into the test package's files/fixture-image.gguf",fixture.isFile)
        return Pictures(app)
    }
    @Test fun parametersAndComponents() {
        val d=PictureDraft(prompt="fox")
        assertTrue(runCatching{d.validate()}.isFailure)
        val file=PictureFile("content://test/1","sd.gguf")
        val valid=d.copy(files=mapOf(ImageSlot.MAIN to file))
        valid.validate()
        for(sample in listOf(valid.copy(width="519"),valid.copy(height="-1"),valid.copy(steps="0"),
            valid.copy(seed="-42"),valid.copy(cfg="NaN"),valid.copy(mode=PictureMode.FLUX)))
            assertTrue(runCatching {sample.validate()}.isFailure)
        for(mode in PictureMode.entries) {
            val draft=valid.copy(mode=mode,files=(mode.required+ImageSlot.MAIN).associateWith {file})
            draft.validate()
            val wire=draft.payload(File("dummy.png"),"cpu",42,2048)
            assertEquals(12,wire.getStringArray("fields")!!.size)
            assertEquals(12,wire.getIntArray("settings")!!.size)
            assertEquals(if(mode.split)1 else 0,wire.getIntArray("settings")!![6])
        }
    }
    private fun draft(device:PictureDevice,size:Int,steps:Int) = PictureDraft(
        files=mapOf(ImageSlot.MAIN to PictureFile(Uri.fromFile(fixture).toString(),fixture.name)),
        prompt="a small red fox sitting on a grassy hill, stars at night, watercolor illustration",
        negative="blur",device=device,width="$size",height="$size",steps="$steps",seed="42",sampler="euler")
    private fun run(device:PictureDevice,turbo:Boolean=false,vae:Uri?=null) {
        val pictures=session()
        val args=InstrumentationRegistry.getArguments()
        val size=args.getString("imageSize")?.toInt()?:256
        val steps=args.getString("imageSteps")?.toInt()?:4
        val chosenDraft=draft(device,size,steps)
        pictures.edit {
            if(!turbo) chosenDraft else {
                val files=mapOf(ImageSlot.MAIN to "unet",ImageSlot.CLIP_L to "clip",ImageSlot.VAE to "vae").mapValues {
                    val component=File(dir,"turbo-"+it.value+".safetensors")
                    require(component.isFile)
                    PictureFile(Uri.fromFile(component).toString(),component.name)
                }
                chosenDraft.copy(mode=PictureMode.TURBO_UNET,files=files,cfg="1",negative="")
            }
        }
        if(vae!=null) {
            pictures.file(ImageSlot.VAE,vae,downloaded=true)
            assertEquals(vae.toString(),pictures.state.value.draft.files[ImageSlot.VAE]?.uri)
        }
        val chosen=requireNotNull(pictures.prepare())
        val worker=thread {pictures.run(chosen){false}}
        val start=SystemClock.elapsedRealtime()
        var status=""
        while(worker.isAlive) {
            worker.join(2500)
            val current=pictures.state.value.status
            if(status!=current) {
                ins.sendStatus(0,Bundle().apply {putString("stage",current)})
                status=current
            }
            if(SystemClock.elapsedRealtime()-start>900_000) {
                pictures.cancel()
                fail("15 minute image timeout: $current")
            }
        }
        val state=pictures.state.value
        assertNull(state.failure,state.failure)
        assertFalse(state.running)
        assertEquals(42,state.lastSeed)
        val png=File(state.result)
        assertTrue(png.length()>1024)
        val decoded=BitmapFactory.decodeFile(png.path)
        assertEquals(size,decoded.width)
        assertEquals(size,decoded.height)
        val colors=HashSet<Int>()
        for(y in 0 until size step 5) for(x in 0 until size step 5) colors+=decoded.getPixel(x,y)
        decoded.recycle()
        assertTrue("blank output",colors.size>100)
        val result=File(dir,"test-result-"+(if(turbo)"TURBO-" else "")+device.name+".png")
        png.copyTo(result,true)
        val hash=MessageDigest.getInstance("SHA-256").digest(png.readBytes()).joinToString("") {"%02x".format(it)}
        ins.sendStatus(0,Bundle().apply{putString("image","\u000a"+state.detail+" pixels="+colors.size+" SHA256="+hash)})
        val restored=Pictures(app).state.value
        assertEquals(state.result,restored.result)
        assertEquals(state.detail,restored.detail)
        assertEquals("",restored.draft.prompt)
    }
    @Test fun cpuImage()=run(PictureDevice.CPU)
    @Test fun vulkanImage()=run(PictureDevice.VULKAN)
    @Test fun autoImage()=run(PictureDevice.AUTO)
    @Test fun turboImage()=run(PictureDevice.AUTO,true)
    @Test fun imageFilesAndMetadata() {
        val opened=session()
        assertFalse(opened.state.value.running)
        for(name in listOf("unet","clip","vae")) {
            val file=File(dir,"turbo-$name.safetensors")
            file.inputStream().use { stream ->
                val type=ImageWeights.inspect(stream.fd,file.length())
                assertEquals(if(name=="unet")ImageWeights.Kind.DIFFUSERS_UNET else ImageWeights.Kind.SAFETENSORS,type)
            }
        }
        assertFalse(ImageWeights.supported("folder/model-00001-of-00004.safetensors"))
        assertFalse(ImageWeights.supported("unknown.ckpt"))
        assertTrue(ImageWeights.supported("folder/vae.fp16.safetensors"))
        val choice=ChoiceFile(Repo(Hub.HF,"private-test/example"),"model.gguf",
            listOf(Artifact("model.gguf",128,"")),image=true)
        assertTrue(ChoiceFile.parse(choice.json()).image)
        assertFalse(ChoiceFile.parse(choice.copy(image=false).json()).image)
        val broken=File(dir,"invalid-index.safetensors")
        try {
            val invalid="""{"x":{"shape":[1],"dtype":"F32","data_offsets":[0,400]}}""".encodeToByteArray()
            broken.writeBytes(byteArrayOf(invalid.size.toByte())+ByteArray(7)+invalid+ByteArray(4))
            broken.inputStream().use {
                assertTrue(runCatching {ImageWeights.inspect(it.fd,broken.length())}.isFailure)
            }
        } finally { broken.delete() }
    }

    @Test fun downloadAndRender() {
        session()
        val cm=app.getSystemService(ConnectivityManager::class.java)
        val network=cm.getNetworkCapabilities(cm.activeNetwork)
        check(network!=null && network.hasTransport(NetworkCapabilities.TRANSPORT_WIFI) &&
            network.hasCapability(NetworkCapabilities.NET_CAPABILITY_NOT_METERED)) {"需要非计费 Wi-Fi"}
        val repo=if(InstrumentationRegistry.getArguments().getString("source")=="hf")
            Repo(Hub.HF,"stabilityai/sd-turbo",revision="b261bac6fd2cf515557d5d0707481eafa0485ec2")
            else Repo(Hub.MS,"stabilityai/sd-turbo")
        val files=HubClient().files(repo,true)
        val selected=files.single {it.path=="vae/diffusion_pytorch_model.fp16.safetensors"}
        assertTrue(selected.safeTensors && selected.image && selected.verifiedSource)
        assertEquals("vae-diffusion_pytorch_model.fp16.safetensors",selected.name)
        assertEquals("3e4c08995484ee61270175e9e7a072b66a6e4eeb5f0c266667fe1f45b90daf9a",selected.files.single().digest)
        assertTrue(ChoiceFile.parse(selected.json()).image)
        withVae {uri->
            val result=ModelTransfer(app,Transfer(selected,uri=uri.toString()),{false}) {_,_->}.run()
            assertEquals(Phase.READY,result.phase)
            assertFalse(ModelTransfer.ownedPending(app,uri))
        }
    }

    @Test fun mediaStoreRender() {
        session()
        withVae {uri->
            requireNotNull(app.contentResolver.openOutputStream(uri,"w")).use {out->
                File(dir,"turbo-vae.safetensors").inputStream().use {it.copyTo(out)}
            }
            val ready=ContentValues().apply {put(MediaStore.Downloads.IS_PENDING,0)}
            assertEquals(1,app.contentResolver.update(uri,ready,null,null))
        }
    }

    private fun withVae(write:(Uri)->Unit) {
        val values=ContentValues().apply {
            put(MediaStore.Downloads.DISPLAY_NAME,"StellaLink-probe-"+java.util.UUID.randomUUID()+".safetensors")
            put(MediaStore.Downloads.MIME_TYPE,"application/octet-stream")
            put(MediaStore.Downloads.RELATIVE_PATH,ModelTransfer.FOLDER)
            put(MediaStore.Downloads.IS_PENDING,1)
        }
        val cr=app.contentResolver
        val uri=requireNotNull(cr.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI,values))
        try {
            write(uri)
            run(PictureDevice.AUTO,true,uri)
            val pictures=Pictures(app)
            val gallery=pictures.save()
            try {
                val png=File(pictures.state.value.result)
                cr.openInputStream(gallery)!!.use {assertArrayEquals(png.readBytes(),it.readBytes())}
            } finally {assertEquals(1,cr.delete(gallery,null,null))}
        } finally {assertEquals(1,cr.delete(uri,null,null))}
    }
    @Test fun cancellationAndInvalidInput() {
        val pictures=session()
        val last=pictures.state.value.result
        val original=last.takeIf {it.isNotBlank()}?.let{File(it).readBytes()}
        pictures.edit{draft(PictureDevice.CPU,512,100)}
        val request=requireNotNull(pictures.prepare())
        val worker=thread {pictures.run(request){false}}
        SystemClock.sleep(1000)
        pictures.cancel()
        worker.join(8000)
        assertFalse(worker.isAlive)
        assertEquals("已停止",pictures.state.value.status)
        val invalid=File(dir,"invalid-image.gguf")
        try {
            invalid.writeBytes(ByteArray(100))
            pictures.edit {it.copy(files=mapOf(ImageSlot.MAIN to PictureFile(Uri.fromFile(invalid).toString(),invalid.name)))}
            pictures.run(requireNotNull(pictures.prepare())){false}
            assertTrue(pictures.state.value.failure,pictures.state.value.failure.orEmpty().contains("文件"))
            if(original!=null) assertArrayEquals(original,File(last).readBytes())
        } finally {invalid.delete()}
    }
}
