package io.stellalink.app

import android.app.Application
import android.content.ContentValues
import android.net.ConnectivityManager
import android.net.NetworkCapabilities
import android.provider.MediaStore
import androidx.test.core.app.ApplicationProvider
import androidx.test.ext.junit.runners.AndroidJUnit4
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import org.json.JSONObject
import java.util.UUID

/** Explicit device-only network test. Never opens or deletes an existing model. */
@RunWith(AndroidJUnit4::class)
class DownloadPhoneTest {
    @Test fun pauseThenResumeVerifiedDownload() {
        val app=ApplicationProvider.getApplicationContext<Application>()
        val cm=app.getSystemService(ConnectivityManager::class.java)
        val net=cm.getNetworkCapabilities(cm.activeNetwork)
        check(net!=null && net.hasTransport(NetworkCapabilities.TRANSPORT_WIFI) &&
            net.hasCapability(NetworkCapabilities.NET_CAPABILITY_NOT_METERED)) {"需要非计费 Wi-Fi"}
        val choice=HubClient().files(Repo(Hub.MS,"Qwen/Qwen3-0.6B-GGUF"))
            .single {it.name=="Qwen3-0.6B-Q8_0.gguf"}
        assertEquals("9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031",
            choice.files.single().digest)
        val name="StellaLink-probe-"+UUID.randomUUID()+".gguf"
        val values=ContentValues().apply {
            put(MediaStore.Downloads.DISPLAY_NAME,name)
            put(MediaStore.Downloads.MIME_TYPE,"application/octet-stream")
            put(MediaStore.Downloads.RELATIVE_PATH,ModelTransfer.FOLDER)
            put(MediaStore.Downloads.IS_PENDING,1)
        }
        val cr=app.contentResolver
        val uri=requireNotNull(cr.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI,values))
        try {
            var latest=Transfer(choice,uri=uri.toString())
            var before=0L
            for(n in listOf(1,2,4)) {
                val start=android.os.SystemClock.elapsedRealtime()
                var halt=false
                val offset=before
                var observed:Long?=null
                var visible=offset
                try {
                    ModelTransfer(app,latest.copy(connections=n),{halt}) { value,_ ->
                        latest=value
                        if(value.phase==Phase.WRITING && observed==null) observed=value.done
                        visible=maxOf(visible,value.visibleBytes)
                        if(value.done>=offset+65*MiB) halt=true
                    }.run()
                    fail("stop not observed")
                } catch(_:Paused) {}
                assertEquals(offset,observed)
                assertTrue(ModelTransfer.ownedPending(app,uri))
                before=cr.openFileDescriptor(uri,"r")!!.use{it.statSize}
                assertTrue(before in (offset+65*MiB) until choice.size)
                latest=Transfer.restore(JSONObject(latest.json().toString()))
                assertEquals(before,latest.done)
                assertEquals(n,latest.connections)
                assertEquals(Phase.PAUSED,latest.phase)
                val elapsed=android.os.SystemClock.elapsedRealtime()-start
                android.util.Log.i("StellaLinkTest","streams="+n+" resumed="+offset+" saved="+before+
                    " received="+(visible-offset)+" ms="+elapsed+" usableMBps="+decimal((before-offset)/1000.0/elapsed,2))
                // Simulate bytes written out of order past the last committed extent.
                cr.openFileDescriptor(uri,"rw")!!.use{
                    android.system.Os.pwrite(it.fileDescriptor,ByteArray(10),0,10,before+4096)
                }
            }
            val restored=latest
            var firstOffset:Long?=null
            var last=0L
            val ready=ModelTransfer(app,restored,{false}) { value,_ ->
                if(value.phase==Phase.WRITING && firstOffset==null) firstOffset=value.done
                if(value.done-last>=64*MiB) {
                    last=value.done
                    android.util.Log.i("StellaLinkTest","downloaded "+last)
                }
            }.run()
            assertEquals(before,firstOffset)
            assertEquals(Phase.READY,ready.phase)
            assertFalse(ModelTransfer.ownedPending(app,uri))
            assertEquals(choice.size,ready.done)
            assertEquals(choice.size,ready.checked)
            val actualName=cr.query(uri,arrayOf(MediaStore.Downloads.DISPLAY_NAME),null,null,null)!!.use {
                assertTrue(it.moveToFirst())
                it.getString(0)
            }
            assertEquals(name,actualName)
            cr.openFileDescriptor(uri,"r")!!.use {
                assertEquals(choice.size,it.statSize)
                assertEquals(choice.size,Native.inspect(it.fd)[0])
            }
            android.util.Log.i("StellaLinkTest","resumed at "+firstOffset+", verified "+ready.checked)
        } finally {
            assertEquals(1,cr.delete(uri,null,null))
        }
    }
}
