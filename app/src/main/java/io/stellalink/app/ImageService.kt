package io.stellalink.app

import android.app.Application
import android.app.Service
import android.content.Intent
import android.graphics.Bitmap
import android.net.Uri
import android.os.*
import android.system.Os
import java.io.File
import java.io.FileOutputStream
import kotlin.concurrent.thread

// Only the private :image process loads this library. Its ggml version is independent
// of both text engines. Pass UTF-8 byte arrays so supplementary characters survive JNI.
internal class ImageNative(private val event:(String,Int,Int)->Unit) {
    init { System.loadLibrary("stella_image") }
    external fun render(values:Array<ByteArray>,numbers:IntArray):IntArray
    @Suppress("unused")
    fun progress(stage:String,done:Int,total:Int) { event(stage,done,total) }
}

class ImageService: Service() {
    internal companion object {
        const val START=1
        const val STOP=2
        const val EVENT=3
        const val READY=4
        const val FAILURE=5
    }
    @Volatile private var running=false
    private fun terminate() {
        // A GPU driver may be stuck inside dispatch. Never terminate the UI process.
        if(Application.getProcessName()==packageName+":image") Process.killProcess(Process.myPid())
    }
    private val service=Messenger(Handler(Looper.getMainLooper()) { msg ->
        when(msg.what) {
            START -> {
                val recipient=msg.replyTo ?: return@Handler true
                if(running) {
                    send(recipient,FAILURE,"上一次生成尚未结束")
                } else {
                    val data=msg.data
                    running=true
                    thread(name="StellaImage") {
                        val error=runCatching { generate(data,recipient) }.exceptionOrNull()
                        running=false
                        if(error==null) send(recipient,READY,"")
                        else send(recipient,FAILURE,when(error) {
                            is OutOfMemoryError -> "内存不足，试试更小的尺寸或量化模型"
                            is SecurityException, is java.io.FileNotFoundException -> "模型读取授权失效或文件已移动，请重新选择"
                            else -> error.message?.take(240) ?: "生图失败，请检查模型和组件"
                        })
                    }
                }
            }
            STOP -> if(running) terminate()
            else -> return@Handler false
        }
        true
    })
    override fun onBind(intent:Intent)=service.binder
    override fun onUnbind(intent:Intent):Boolean {
        if(running) terminate()
        return false
    }
    private fun send(to:Messenger,what:Int,text:String,done:Int=0,total:Int=0) {
        try {
            to.send(Message.obtain(null,what,done,total).apply {data=Bundle().apply {putString("status",text)}})
        } catch(_:RemoteException) { if(running) terminate() }
    }

    private fun generate(data:Bundle,recipient:Messenger) {
        val input=requireNotNull(data.getStringArray("fields"))
        val n=requireNotNull(data.getIntArray("settings"))
        require(input.size==12 && n.size==12 && n[0] in 128..1536 && n[1] in 128..1536)
        require(input[9]=="cpu" || input[9]=="vulkan0" && BuildConfig.IMAGE_VULKAN)
        val name=requireNotNull(data.getString("name"))
        require(name.matches(Regex("stella-[a-f0-9]{32}\\.png")))
        val output=File(cacheDir,name)
        val open=ArrayList<ParcelFileDescriptor>()
        val aliases=File(cacheDir,"saf-"+name+"-"+input[9])
        var diffusers=false
        var allSafe=true
        val pixels=try {
            for(i in 0..6) {
                if(input[i].isBlank()) continue
                val uri=Uri.parse(input[i])
                val file=requireNotNull(contentResolver.openFileDescriptor(uri,"r")) {"无法打开所选模型文件"}
                open+=file
                val kind=ImageWeights.inspect(file.fileDescriptor,file.statSize)
                if(i!=6 && kind==ImageWeights.Kind.GGUF) allSafe=false
                if(i==0 && kind==ImageWeights.Kind.DIFFUSERS_UNET) {
                    require(data.getBoolean("diffusers")) {"请切换到 SD 或 SDXL 分组件类型，并配齐编码器和 VAE 文件"}
                    diffusers=true
                }
                input[i]="/proc/self/fd/"+file.fd
            }
            // A Diffusers UNet alone has no text embedding tensor for family detection.
            // Expose the selected components in a private directory without copying.
            if(diffusers) {
                require(allSafe) {"Diffusers 目录模式需要全部使用 SafeTensors 组件文件"}
                check(aliases.mkdir()) {"无法创建临时组件目录"}
                for((slot,relative) in mapOf(0 to "unet/diffusion_pytorch_model.safetensors",
                    1 to "text_encoder/model.safetensors",2 to "text_encoder_2/model.safetensors",
                    5 to "vae/diffusion_pytorch_model.safetensors")) {
                    if(input[slot].isEmpty()) continue
                    val alias=File(aliases,relative)
                    check(alias.parentFile!!.mkdir()) {"无法创建临时组件路径 "+relative}
                    Os.symlink(input[slot],alias.path)
                    check(alias.isFile) {"无法通过文件描述符读取 "+relative}
                }
                input[0]=aliases.path
                n[6]=2
            }
            val engine=ImageNative { stage,done,total -> send(recipient,EVENT,stage,done,total) }
            engine.render(input.map {it.encodeToByteArray()}.toTypedArray(),n)
        } finally { open.forEach {runCatching {it.close()}} }
        check(pixels.size==n[0]*n[1]) {"生图结果尺寸不正确"}
        val bitmap=Bitmap.createBitmap(pixels,n[0],n[1],Bitmap.Config.ARGB_8888)
        try {
            send(recipient,EVENT,"encoding")
            FileOutputStream(output).use { check(bitmap.compress(Bitmap.CompressFormat.PNG,100,it)) }
        } finally {bitmap.recycle()}
    }
}
