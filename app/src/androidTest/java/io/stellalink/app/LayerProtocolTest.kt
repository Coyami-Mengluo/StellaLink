package io.stellalink.app

import android.os.ParcelFileDescriptor
import androidx.test.platform.app.InstrumentationRegistry
import androidx.test.ext.junit.runners.AndroidJUnit4
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.io.EOFException
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith

@RunWith(AndroidJUnit4::class)
class LayerProtocolTest {
    private val headers=mapOf(
        "connection" to "Upgrade","upgrade" to "stellalink-layers/1",
        "x-stella-file" to "a".repeat(64),"x-stella-layers" to "28",
        "x-stella-cut" to "14","x-stella-width" to "128","x-stella-context" to "64"
    )
    private val model=Model("fixture","fixture.gguf",1000,512,256,114688,28,128,0,0,0,8,archCode=0)
    private val plan=LayerPlan.parse(headers)
    @Test fun digestTracksReplacementsAndChecksCancellationEvenOnReuse() {
        val dir=InstrumentationRegistry.getInstrumentation().targetContext.cacheDir
        val file=File.createTempFile("layer-digest-",".tmp",dir)
        val second=File.createTempFile("layer-other-",".tmp",dir)
        try {
            val digest=LayerDigest()
            fun read(file:File,live:()->Unit={})=ParcelFileDescriptor.open(file,ParcelFileDescriptor.MODE_READ_ONLY).use {
                digest.read(it,3,live){}
            }
            file.writeText("abc")
            second.writeText("def")
            val initial=read(file)
            assertEquals(initial,read(file))
            assertThrows(IllegalArgumentException::class.java){read(file){throw IllegalArgumentException("stop")}}
            assertNotEquals(initial,read(second))
            assertEquals(initial,read(file))
            Thread.sleep(10)
            file.writeText("xyz")
            assertNotEquals(initial,read(file))
            file.appendText("z")
            assertThrows(IllegalStateException::class.java){read(file)}
        } finally {file.delete();second.delete()}
    }
    private fun frame(op:Int,pos:Int,n:Int)=ByteBuffer.allocate(16).order(ByteOrder.LITTLE_ENDIAN)
        .put("SL01".toByteArray()).putInt(op).putInt(pos).putInt(n).array()
    private fun fault(code:Int=400,action:()->Unit) {
        try {action();fail("Expected HTTP $code")} catch(e:ApiFault) {assertEquals(code,e.status)}
    }
    @Test fun onlyValidBoundedPlansReachModelLoading() {
        plan.verify(model,64)
        assertTrue(plan.accepted(500,64,true).contains("X-Stella-Backend: vulkan\r\n"))
        for((key,value) in listOf("x-stella-cut" to "0","x-stella-cut" to "28",
            "x-stella-width" to "-1","x-stella-context" to "2147483648","content-length" to "3",
            "expect" to "100-continue","upgrade" to "unknown","x-stella-file" to "a".repeat(63))) {
            fault {LayerPlan.parse(headers+(key to value))}
        }
        fault(409) {plan.verify(model.copy(archCode=12),64)}
        fault(409) {plan.verify(model.copy(layers=29),64)}
        fault(409) {plan.verify(model.copy(kvLayers=7),64)}
        fault(422) {plan.copy(context=128).verify(model,64)}
    }
    @Test fun prefillReturnsOnlyAcknowledgementAndDecodeReturnsOneRow() {
        val first=frame(0,0,16)
        val next=frame(1,16,3)
        val token=frame(1,19,1)
        val end=frame(2,20,0)
        val stream=first+ByteArray(16*512)+next+ByteArray(3*512)+token+ByteArray(512)+end
        val out=ByteArrayOutputStream()
        var at=0
        val ack=LayerFrames(plan).run(ByteArrayInputStream(stream),{},{out.write(it)}) {pos,n,input,output->
            assertEquals(at,pos)
            assertEquals(n*512,input.size)
            assertEquals(if(pos==0) 0 else 512,output.size)
            output.fill(pos.toByte())
            at+=n
        }
        assertEquals(20,at)
        assertArrayEquals(first+next+ByteArray(512){16}+token+ByteArray(512){19},out.toByteArray())
        assertArrayEquals(end,ack)
    }
    @Test fun malformedAndReplayedFramesAreRejectedBeforeNative() {
        fun run(value:ByteArray,onStep:()->Unit) {
            LayerFrames(plan).run(ByteArrayInputStream(value),{},{}) {_,_,_,_->onStep()}
        }
        listOf(frame(0,0,0),frame(1,0,17),frame(0,-1,1),frame(0,1,1),frame(2,0,0),
            frame(3,0,1),frame(1,0,1).also{it[0]=0}).forEach {packet->
            fault {run(packet){fail("Invalid frame reached native")}}
        }
        val first=frame(1,0,1)+ByteArray(512)
        for(replay in listOf(frame(1,0,1),frame(1,1,2),frame(0,1,1))) {
            var count=0
            fault {run(first+replay){count++}}
            assertEquals(1,count)
        }
        try {
            run(frame(1,0,1)+ByteArray(511)){fail("Truncated frame reached native")}
            fail("Expected EOF")
        } catch(_:EOFException) { }
    }
}
