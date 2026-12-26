package io.stellalink.app

import java.nio.BufferUnderflowException
import java.nio.ByteBuffer
import java.nio.ByteOrder

/** A bounded preview, never an assertion that every tensor is supported. */
internal data class ModelPreview(val architecture:String,val context:Long?) {
    fun info():String {
        val header=architecture.ifBlank {"未读取到架构"}+(context?.let{"  ·  标称 $it token"}.orEmpty())
        return header+"\n"+when(architecture) {
            "qwen3","qwen3moe","qwen2","qwen2moe","qwen35","qwen35moe","llama","phi3","gemma","gemma2","gemma3" ->
                "可识别此架构。需要检查完整索引才能确认量化和层布局。"
            "qwen4exp" -> "Qwen4 支持 CPU 路径。需完整索引验证量化和张量布局，仅 MTP 辅助文件不能单独推理。"
            "deepseek41" -> "目前仅适配 1214 的 UD-IQ1_S 文本布局。"
            "" -> "请检查完整索引。"
            else -> "下载后可用内置 llama.cpp 检查兼容性。"
        }
    }

    companion object {
        // The engine receives only a borrowed prefix plus the advertised length.
        // It validates the same tensor shapes, file ranges and layouts as import.
        fun inspect(client:HubClient,choice:ChoiceFile):Model {
            fun model(fields:LongArray):Model=Model.inspected("",choice.name,fields)
            if(choice.expected>1) {
                val layout=client.plan(choice,64*MiB)
                val fields=Native.preview(layout.prefix,layout.size)
                check(fields.isNotEmpty()) {"分片合并后的索引不完整"}
                return model(fields)
            }
            val file=choice.files.single()
            val max=minOf(64*MiB,file.size).toInt()
            var data=ByteArray(0)
            var next=minOf(max,1024*1024)
            while(next>data.size) {
                val start=data.size
                data=data.copyOf(next)
                client.range(choice.repo,file,start.toLong(),next.toLong()) { stream ->
                    var pos=start
                    while(pos<next) {
                        val n=stream.read(data,pos,next-pos)
                        if(n<=0) throw java.io.EOFException()
                        pos+=n
                    }
                }
                val fields=Native.preview(data,file.size)
                if(fields.isNotEmpty()) return model(fields)
                next=minOf(max,next*2)
            }
            error(if(file.size<=64*MiB) "模型索引被截断" else "索引超过 64 MiB，下载后再检查")
        }

        fun read(client:HubClient,choice:ChoiceFile):ModelPreview {
            val file=choice.files.first()
            val end=minOf(65536L,file.size)
            val data=client.range(choice.repo,file,0,end) { input ->
                val bytes=ByteArray(end.toInt())
                var pos=0
                while(pos<bytes.size) {
                    val n=input.read(bytes,pos,bytes.size-pos)
                    if(n<=0) throw java.io.EOFException()
                    pos+=n
                }
                bytes
            }
            val b=ByteBuffer.wrap(data).order(ByteOrder.LITTLE_ENDIAN)
            require(b.int==0x46554747 && b.int in 2..3) {"未识别到 GGUF v2 / v3 文件头"}
            b.long
            val count=b.long
            require(count in 1..65536) {"GGUF 元数据数量无效"}
            var arch=""
            var context:Long?=null
            fun string(wanted:Boolean):String {
                val len=b.long
                if(len<0 || len>b.remaining()) throw BufferUnderflowException()
                if(!wanted || len>256) {
                    b.position(b.position()+len.toInt())
                    return ""
                }
                val bytes=ByteArray(len.toInt())
                b.get(bytes)
                return bytes.decodeToString()
            }
            fun consume(type:Int,n:Long):Long? {
                if(n !in 0..65536) throw BufferUnderflowException()
                if(n==1L && (type==4 || type==5)) return b.int.toLong() and 0xffffffffL
                if(n==1L && (type==10 || type==11)) return b.long
                if(type==8) repeat(n.toInt()){string(false)}
                else {
                    val size=when(type) {
                        0,1,7 -> 1
                        2,3 -> 2
                        4,5,6 -> 4
                        10,11,12 -> 8
                        else -> throw BufferUnderflowException()
                    }
                    if(n*size>b.remaining()) throw BufferUnderflowException()
                    b.position(b.position()+n.toInt()*size)
                }
                return null
            }
            try {
                for(i in 0 until count) {
                    val key=string(true)
                    val type=b.int
                    if(type==8 && key=="general.architecture") {
                        arch=string(true).takeIf {it.matches(Regex("[a-zA-Z0-9_.-]{1,64}"))}.orEmpty()
                    } else {
                        val number=if(type==9) consume(b.int,b.long) else consume(type,1)
                        if(arch.isNotBlank() && key=="$arch.context_length" && number!=null && number>0) context=number
                    }
                    if(arch.isNotBlank() && context!=null) break
                }
            } catch(_:BufferUnderflowException) { /* Only the first 64 KiB is requested. */ }
            return ModelPreview(arch,context)
        }
    }
}
