package io.stellalink.app

import java.io.ByteArrayOutputStream
import java.io.EOFException
import java.nio.ByteBuffer
import java.nio.ByteOrder

/** A section names the source suffix that goes into the one final GGUF.
 * Keeping only the small original prefixes lets us recompute the publisher's
 * SHA-256 hashes against that file without ever saving a second set of weights.
 */
internal data class Section(val file:Artifact,val sourceHeader:ByteArray,val destination:Long) {
    val length get()=file.size-sourceHeader.size
    val end get()=destination+length
}
internal data class GgufLayout(val prefix:ByteArray,val sections:List<Section>,val size:Long) {
    companion object {
        private const val MAX_HEADER=64*1024*1024
        private const val MAGIC=0x46554747
        private data class Header(val prefix:ByteArray,val tensors:Int,val keys:Int,val alignment:Int,
                                  val tensorCount:Int,val metadata:List<IntRange>,val descriptors:List<Pair<IntRange,Long>>)
        private fun align(n:Long,b:Int)=(n+b-1)/b*b
        private fun parse(raw:ByteArray,file:Artifact,part:Int,total:Int,names:MutableSet<String>):Header {
            val buf=ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN)
            fun skip(n:Long) {
                require(n in 0..MAX_HEADER.toLong()) {"GGUF 索引字段过大"}
                if(n>buf.remaining().toLong()) throw EOFException()
                buf.position(buf.position()+n.toInt())
            }
            fun key():String {
                val length=buf.long
                require(length in 1..2048) {"GGUF 字段长度有误"}
                val data=ByteArray(length.toInt())
                buf.get(data)
                return data.decodeToString(throwOnInvalidSequence=true)
            }
            fun skipItems(kind:Int,count:Long) {
                require(count in 0..16777216) {"GGUF 元数据数组过大"}
                when(kind) {
                    0,1,7 -> skip(count)
                    2,3 -> skip(count*2)
                    4,5,6 -> skip(count*4)
                    10,11,12 -> skip(count*8)
                    8 -> repeat(count.toInt()){skip(buf.long)}
                    else -> error("不支持这种 GGUF 元数据类型")
                }
            }
            require(buf.int==MAGIC && buf.int==3) {"自动合并仅支持 GGUF v3 分片"}
            val nt=buf.long
            val nk=buf.long
            require(nt in 0..131072 && nk in 1..65536) {"分片索引数量异常"}
            var alignment=32
            var ordinal=-1
            var parts=-1
            var full=-1
            val metadata=mutableListOf<IntRange>()
            val keys=hashSetOf<String>()
            repeat(nk.toInt()) {
                val start=buf.position()
                val name=key()
                require(keys.add(name)) {"重复的 GGUF 属性"}
                val kind=buf.int
                if(name=="split.no" || name=="split.count" || name=="split.tensors.count" || name=="general.alignment") {
                    val value=when(kind) {
                        0,1 -> buf.get().toInt() and 255
                        2,3 -> buf.short.toInt() and 65535
                        4,5 -> buf.int
                        else -> error("分片信息类型错误")
                    }
                    when(name) {
                        "split.no" -> ordinal=value
                        "split.count" -> parts=value
                        "split.tensors.count" -> full=value
                        else -> alignment=value
                    }
                } else if(kind==9) skipItems(buf.int,buf.long) else skipItems(kind,1)
                if(part==0 && !name.startsWith("split.")) metadata+=(start until buf.position())
            }
            require(ordinal==part && parts==total && full in 1..1048576) {"分片次序或数量不一致"}
            require(alignment in 8..65536 && (alignment and (alignment-1))==0) {"模型对齐参数有误"}
            val descriptors=mutableListOf<Pair<IntRange,Long>>()
            val these=hashSetOf<String>()
            repeat(nt.toInt()) {
                val start=buf.position()
                val name=key()
                require(these.add(name) && name !in names) {"分片之间存在同名张量"}
                val rank=buf.int
                require(rank in 1..4)
                repeat(rank) {require(buf.long>0)}
                require(buf.int>=0)
                val span=start until buf.position()
                val at=buf.long
                require(at>=0 && at%alignment==0L) {"张量偏移不合法"}
                descriptors+=span to at
            }
            val base=if(nt==0L) file.size else align(buf.position().toLong(),alignment)
            require(base<=file.size && base<=MAX_HEADER) {"GGUF 头长度无效"}
            if(base>raw.size) throw EOFException()
            val offsets=descriptors.map{it.second}
            require(offsets.isEmpty() || (offsets.min()==0L && offsets.max()<file.size-base &&
                offsets.size==offsets.distinct().size)) {"分片描述超出文件范围"}
            names.addAll(these)
            return Header(raw.copyOf(base.toInt()),nt.toInt(),metadata.size,alignment,full,metadata,descriptors)
        }
        fun prepare(choice:ChoiceFile,read:(Artifact,Long,Long)->ByteArray):GgufLayout {
            require(choice.complete) {"仓库中的分片不完整"}
            if(choice.expected==1) {
                val f=choice.files.single()
                return GgufLayout(ByteArray(0),listOf(Section(f,ByteArray(0),0)),f.size)
            }
            val names=hashSetOf<String>()
            var headerBytes=0L
            val headers=choice.files.mapIndexed { index,file ->
                var data=ByteArray(0)
                var request=if(index==0) 8*1024*1024 else 65536
                var parsed:Header?=null
                while(parsed==null) {
                    val end=minOf(request.toLong(),file.size)
                    require(end>data.size && headerBytes+end<=MAX_HEADER) {"GGUF 索引截断或总计超过 64 MiB"}
                    val fresh=read(file,data.size.toLong(),end)
                    require(data.size+fresh.size==end.toInt()) {"分片索引提前结束"}
                    data=if(data.isEmpty()) fresh else data+fresh
                    parsed=try {parse(data,file,index,choice.expected,names)}
                        catch(_:EOFException) {null}
                        catch(_:java.nio.BufferUnderflowException) {null}
                    request=(request*2).coerceAtMost(MAX_HEADER)
                }
                headerBytes+=parsed.prefix.size
                parsed
            }
            val main=headers.first()
            require(main.keys>0 && main.tensorCount==names.size &&
                headers.all{it.tensorCount==names.size && it.alignment==main.alignment}) {"模型分片不匹配"}
            val out=ByteArrayOutputStream()
            fun le(v:Long,n:Int=8) { repeat(n){out.write((v ushr (8*it)).toInt() and 255)} }
            fun append(data:ByteArray,span:IntRange) {out.write(data,span.first,span.last-span.first+1)}
            le(MAGIC.toLong(),4)
            le(3,4)
            le(names.size.toLong())
            le(main.keys.toLong())
            main.metadata.forEach{append(main.prefix,it)}
            var base=0L
            val sections=mutableListOf<Section>()
            for((i,h) in headers.withIndex()) {
                base=align(base,main.alignment)
                for((span,offset) in h.descriptors) {
                    append(h.prefix,span)
                    le(base+offset)
                }
                val part=Section(choice.files[i],h.prefix,base)
                sections+=part
                base=part.end
            }
            while(out.size()%main.alignment!=0) out.write(0)
            val prefix=out.toByteArray()
            return GgufLayout(prefix,sections.map{it.copy(destination=it.destination+prefix.size)},prefix.size+base)
        }
    }
}

internal fun HubClient.plan(c:ChoiceFile,readBudget:Long=Long.MAX_VALUE):GgufLayout {
    var remaining=readBudget
    return GgufLayout.prepare(c) {file,start,end ->
        check(end-start<=remaining) {"分片预览读取量超过 64 MiB，请下载后再检查"}
        remaining-=end-start
        range(c.repo,file,start,end) {stream ->
            val bytes=ByteArray((end-start).toInt())
            var done=0
            while(done<bytes.size) {
                val read=stream.read(bytes,done,bytes.size-done)
                if(read<0) throw EOFException()
                done+=read
            }
            bytes
        }
    }
}
