package io.stellalink.app

import android.app.Application
import android.content.ContentValues
import android.net.ConnectivityManager
import android.net.NetworkCapabilities
import android.os.ParcelFileDescriptor
import android.os.SystemClock
import android.provider.MediaStore
import androidx.lifecycle.ViewModelProvider
import androidx.lifecycle.ViewModelStore
import androidx.lifecycle.ViewModelStoreOwner
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.*
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.io.FileInputStream
import java.util.UUID

/** Explicit Wi-Fi integration check. Only runs if there is no user transfer. */
@RunWith(AndroidJUnit4::class)
class SearchFlowPhoneTest {
    private val ins=InstrumentationRegistry.getInstrumentation()
    private val app=ins.targetContext.applicationContext as Application
    private fun waitFor(ms:Long=90000,check:()->Boolean) {
        val until=SystemClock.elapsedRealtime()+ms
        while(!check()) {
            assertTrue("Timed out waiting for app state",SystemClock.elapsedRealtime()<until)
            SystemClock.sleep(100)
        }
    }
    private val owner=object : ViewModelStoreOwner {
        override val viewModelStore=ViewModelStore()
    }

    @Test fun arbitrarySearchThenForegroundResumeAndImport() {
        val cm=app.getSystemService(ConnectivityManager::class.java)
        val net=cm.getNetworkCapabilities(cm.activeNetwork)
        assumeTrue("Use unmetered Wi-Fi",net!=null && net.hasTransport(NetworkCapabilities.TRANSPORT_WIFI)
            && net.hasCapability(NetworkCapabilities.NET_CAPABILITY_NOT_METERED))
        val ticket=PendingDownload(app)
        assumeTrue("Keep any existing transfer intact",ticket.read()==null && Transfers.status.value==null)
        val library=Library(app)
        val original=library.models()
        val source=original.firstOrNull{it.file=="Qwen3-0.6B-Q8_0.gguf"}
        assumeTrue("Import the Qwen Q8 file first",source!=null)
        lateinit var search:Discover
        ins.runOnMainSync {
            search=ViewModelProvider(owner)[Discover::class.java]
            search.edit("TinyLlama")
            search.search()
        }
        waitFor{!search.state.value.working}
        assertNull(search.state.value.error)
        assertTrue(search.state.value.items.any{it.id.contains("TinyLlama",true)})
        android.util.Log.i("StellaLinkTest","arbitrary search result count="+search.state.value.items.size)
        ins.runOnMainSync {
            search.edit("Qwen3-0.6B-GGUF")
            search.search()
        }
        waitFor{!search.state.value.working}
        assertNull(search.state.value.error)
        val repo=search.state.value.items.first{it.id=="Qwen/Qwen3-0.6B-GGUF"}
        ins.runOnMainSync{search.open(repo)}
        waitFor{!search.state.value.working}
        assertNull(search.state.value.error)
        ins.runOnMainSync{search.filter("Q8_0")}
        val selection=search.state.value.files.single{it.name.contains(search.state.value.filter)}
        assertTrue(selection.verifiedSource)
        assertEquals(source!!.size,selection.size)
        ins.runOnMainSync{search.back()}
        assertEquals("Qwen3-0.6B-GGUF",search.state.value.query)
        assertTrue(repo in search.state.value.items)
        // Seed a fresh test-only pending row from the already imported file.
        // Leave a small tail for four concurrent network requests and a full SHA check.
        val name="StellaLink-FGS-probe-"+UUID.randomUUID()+".gguf"
        val cr=app.contentResolver
        val uri=requireNotNull(cr.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI,ContentValues().apply{
            put(MediaStore.Downloads.DISPLAY_NAME,name)
            put(MediaStore.Downloads.MIME_TYPE,"application/octet-stream")
            put(MediaStore.Downloads.RELATIVE_PATH,ModelTransfer.FOLDER)
            put(MediaStore.Downloads.IS_PENDING,1)
        }))
        val keep=source.size-16*MiB
        val test=Transfer(selection,true,uri=uri.toString(),done=keep,phase=Phase.PAUSED)
        try {
            library.withFile(source.uri) { input ->
                FileInputStream(input.fileDescriptor).channel.use { src ->
                    val fd=cr.openFileDescriptor(uri,"rw")!!
                    ParcelFileDescriptor.AutoCloseOutputStream(fd).channel.use { out ->
                        var copied=0L
                        while(copied<keep) {
                            val n=src.transferTo(copied,keep-copied,out)
                            check(n>0)
                            copied+=n
                        }
                    }
                }
            }
            check(ticket.read()==null)
            ticket.save(test)
            lateinit var studio:Studio
            ins.runOnMainSync {
                studio=ViewModelProvider(owner,ViewModelProvider.AndroidViewModelFactory.getInstance(app))[Studio::class.java]
            }
            waitFor { Transfers.status.value?.id==test.id }
            assertEquals(Phase.PAUSED,Transfers.status.value?.phase)
            ins.runOnMainSync {studio.transfer{Transfers.resume(it,true,4)}}
            waitFor(180000) {
                val t=Transfers.status.value
                t?.phase==Phase.ERROR || t?.phase==Phase.READY && t.detail.isNotBlank()
            }
            val receipt=requireNotNull(Transfers.status.value)
            assertEquals(receipt.detail,Phase.READY,receipt.phase)
            assertEquals(selection.size,receipt.checked)
            val imported=studio.state.value.catalog.singleOrNull{it.uri==test.uri}
            assertNotNull(receipt.detail,imported)
            assertEquals(name,imported!!.file)
            android.util.Log.i("StellaLinkTest","live search, FGS, resume and auto import: "+receipt.detail)
            Transfers.discard(app)
            cr.openFileDescriptor(uri,"r")!!.use{assertEquals(selection.size,it.statSize)}
            ins.runOnMainSync {studio.remove(imported)}
            waitFor{!studio.state.value.busy}
            assertFalse(studio.state.value.catalog.any{it.uri==test.uri})
            assertEquals(original.map{it.uri},library.models().map{it.uri})
        } finally {
            if(Transfers.status.value?.id==test.id) {
                Transfers.pause()
                waitFor{Transfers.status.value?.active!=true}
                Transfers.discard(app)
            }
            if(ticket.read()?.id==test.id) ticket.save(null)
            ins.runOnMainSync {owner.viewModelStore.clear()}
            val models=library.models()
            if(models.any{it.uri==test.uri}) library.remember(models.filterNot{it.uri==test.uri})
            if(cr.query(uri,arrayOf(MediaStore.Downloads.IS_PENDING),null,null,null)?.use{it.moveToFirst()}==true)
                assertEquals(1,cr.delete(uri,null,null))
        }
    }
}
