package io.stellalink.app

import androidx.test.ext.junit.runners.AndroidJUnit4
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.security.MessageDigest

/** Three real v3 file structures, including a metadata-only first shard. */
@RunWith(AndroidJUnit4::class)
class MergeLayoutPhoneTest {
    private fun shard(n:Int,duplicate:Boolean=false):ByteArray {
        val b=ByteBuffer.allocate(80*1024).order(ByteOrder.LITTLE_ENDIAN)
        fun text(s:String) {
            val bytes=s.encodeToByteArray()
            b.putLong(bytes.size.toLong()).put(bytes)
        }
        fun integer(k:String,x:Int) {text(k);b.putInt(4).putInt(x)}
        b.putInt(0x46554747).putInt(3).putLong(if(n==0) 0L else 1L).putLong(if(n==2) 3L else 4L)
        integer("split.no",n)
        integer("split.count",3)
        integer("split.tensors.count",2)
        if(n==0) {
            text("general.architecture");b.putInt(8);text("fixture")
        } else {
            // Force an incremental read of a non-initial header above 64 KiB.
            if(n==1) {text("aux");b.putInt(8);text("x".repeat(66000))}
            text(if(n==1 || duplicate) "first" else "second")
            val length=if(n==1) 6 else 8
            b.putInt(1).putLong(length.toLong()).putInt(0).putLong(0L)
            while(b.position()%32!=0) b.put(0)
            repeat(length) {b.putFloat((n*10+it).toFloat())}
        }
        return b.array().copyOf(b.position())
    }

    private fun plan(parts:List<ByteArray>):GgufLayout {
        val files=parts.mapIndexed{i,p->Artifact("part-"+i+".gguf",p.size.toLong(),"")}
        val c=ChoiceFile(Repo(Hub.MS,"test/fixture"),"joined.gguf",files,3)
        return GgufLayout.prepare(c){file,start,end->
            parts[files.indexOf(file)].copyOfRange(start.toInt(),end.toInt())
        }
    }

    @Test fun mergePreservesWeightsPaddingAndDigests() {
        val sources=List(3){shard(it)}
        val result=plan(sources)
        val merged=ByteArray(result.size.toInt())
        result.prefix.copyInto(merged)
        for((i,p) in result.sections.withIndex()) sources[i].copyInto(merged,p.destination.toInt(),p.sourceHeader.size)
        val b=ByteBuffer.wrap(merged).order(ByteOrder.LITTLE_ENDIAN)
        fun text():String {
            val data=ByteArray(b.long.toInt())
            b.get(data)
            return data.decodeToString()
        }
        assertEquals(0x46554747,b.int)
        assertEquals(3,b.int)
        assertEquals(2L,b.long)
        assertEquals(1L,b.long)
        assertEquals("general.architecture",text())
        assertEquals(8,b.int)
        assertEquals("fixture",text())
        for(i in 0..1) {
            assertEquals(if(i==0) "first" else "second",text())
            assertEquals(1,b.int)
            assertEquals(if(i==0) 6L else 8L,b.long)
            assertEquals(0,b.int)
            assertEquals(i*32L,b.long)
        }
        val start=(b.position()+31)/32*32
        assertEquals(start+64,merged.size)
        repeat(6){assertEquals((10+it).toFloat(),b.getFloat(start+it*4),0f)}
        assertEquals(0L,b.getLong(start+24))
        repeat(8){assertEquals((20+it).toFloat(),b.getFloat(start+32+it*4),0f)}
        val sha=MessageDigest.getInstance("SHA-256")
        for((i,p) in result.sections.withIndex()) {
            val original=sha.digest(sources[i])
            sha.update(p.sourceHeader)
            sha.update(merged,p.destination.toInt(),p.length.toInt())
            assertArrayEquals(original,sha.digest())
        }
    }

    @Test fun rejectWrongOrderRepeatedTensorAndMissingData() {
        val a=shard(0)
        val b=shard(1)
        val c=shard(2)
        for(bad in listOf(listOf(a,c,b),listOf(a,b,shard(2,true)),listOf(a,b,c.copyOf(c.size-32)))) {
            assertThrows(IllegalArgumentException::class.java){plan(bad)}
        }
    }
}
