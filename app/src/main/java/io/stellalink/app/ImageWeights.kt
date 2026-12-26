package io.stellalink.app

import android.system.Os
import android.util.JsonReader
import android.util.JsonToken
import java.io.FileDescriptor
import java.io.InputStream
import java.io.InputStreamReader
import java.nio.ByteBuffer
import java.nio.ByteOrder

internal object ImageWeights {
    private val shard=Regex("""-\d+-of-\d+\.safetensors$""",RegexOption.IGNORE_CASE)
    fun supported(path:String)=path.endsWith(".gguf",true) ||
        path.endsWith(".safetensors",true) && !shard.containsMatchIn(path)
    enum class Kind { GGUF, SAFETENSORS, DIFFUSERS_UNET }

    // Read only the index, without changing the offset shared with the document provider.
    fun inspect(fd:FileDescriptor,size:Long):Kind {
        require(size>=24) {"请选择已下载完成且可以随机读取的本地文件"}
        val bytes=ByteArray(24)
        var cursor=0
        while(cursor<bytes.size) {
            val count=Os.pread(fd,bytes,cursor,bytes.size-cursor,cursor.toLong())
            require(count>0) {"无法读取模型文件头"}
            cursor+=count
        }
        val header=ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        if(header.getInt(0)==0x46554747) {
            require(header.getInt(4) in 2..3 && header.getLong(8) in 1L..1_048_576L &&
                header.getLong(16) in 0L..65_536L) {"GGUF 文件头无效"}
            return Kind.GGUF
        }
        val length=header.long
        require(length in 2..minOf(size-9,100_000_000L) && bytes[8]=='{'.code.toByte()) {
            "文件头无效，请选择 GGUF 或 SafeTensors 权重"
        }
        try {
            val payload=size-length-8
            val source=object:InputStream() {
                var offset=8L
                val single=ByteArray(1)
                override fun read():Int=if(read(single,0,1)==1) single[0].toInt() and 255 else -1
                override fun read(b:ByteArray,off:Int,len:Int):Int {
                    if(len==0) return 0
                    if(offset>=length+8) return -1
                    val n=Os.pread(fd,b,off,minOf(len.toLong(),length+8-offset).toInt(),offset)
                    require(n>0)
                    offset+=n
                    return n
                }
            }
            val keys=HashSet<String>()
            val spans=ArrayList<Pair<Long,Long>>()
            JsonReader(InputStreamReader(source,Charsets.UTF_8)).use {r->
                r.beginObject()
                while(r.hasNext()) {
                    val name=r.nextName()
                    require(name.length<=16384 && keys.size<250_000 && keys.add(name))
                    if(name=="__metadata__") { r.skipValue();continue }
                    var dtype=false
                    var shape=false
                    var offsets=false
                    r.beginObject()
                    while(r.hasNext()) when(r.nextName()) {
                        "dtype" -> {require(!dtype && r.peek()==JsonToken.STRING && r.nextString().isNotEmpty());dtype=true}
                        "shape" -> {
                            require(!shape)
                            r.beginArray()
                            while(r.hasNext()) require(r.peek()==JsonToken.NUMBER && r.nextLong()>=0)
                            r.endArray()
                            shape=true
                        }
                        "data_offsets" -> {
                            require(!offsets)
                            r.beginArray()
                            require(r.peek()==JsonToken.NUMBER)
                            val from=r.nextLong()
                            require(r.peek()==JsonToken.NUMBER)
                            val end=r.nextLong()
                            require(from in 0..end && end<=payload)
                            r.endArray()
                            spans+=from to end
                            offsets=true
                        }
                        else -> r.skipValue()
                    }
                    r.endObject()
                    require(dtype && offsets && shape)
                }
                r.endObject()
                require(r.peek()==JsonToken.END_DOCUMENT)
            }
            var next=0L
            spans.sortWith(compareBy({it.first},{it.second}))
            for((at,end) in spans) {require(at==next);next=end}
            require(next==payload)
            return if("conv_in.weight" in keys && keys.any{it.startsWith("down_blocks.")}) Kind.DIFFUSERS_UNET
                else Kind.SAFETENSORS
        } catch(e:Exception) {
            throw IllegalArgumentException("SafeTensors 文件索引或数据范围异常，请检查下载是否完整",e)
        }
    }
}
