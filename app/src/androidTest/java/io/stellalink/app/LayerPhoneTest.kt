package io.stellalink.app

import android.app.Application
import android.os.Bundle
import android.os.SystemClock
import androidx.lifecycle.ViewModelProvider
import androidx.lifecycle.ViewModelStore
import androidx.lifecycle.ViewModelStoreOwner
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import kotlin.random.Random
import org.junit.Assert.*
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith

/** Run only via windows/Checks --phone. The test starts a temporary TLS
 * worker, never reads the user's LAN key, and closes it on timeout. */
@RunWith(AndroidJUnit4::class)
class LayerPhoneTest {
    @Test fun windowsPeer() {
        val args=InstrumentationRegistry.getArguments()
        assumeTrue(args.getString("peer")=="windows")
        val ins=InstrumentationRegistry.getInstrumentation()
        val app=ins.targetContext.applicationContext as Application
        check(app.packageName=="io.stellalink.app.tooltest")
        val library=Library(app)
        fun stage(label:String) = ins.sendStatus(2,Bundle().apply {putString("phase",label)})
        stage("activating")
        showIsolatedApp()
        stage("inspecting model")
        val model=phoneFixture()
        assertTrue(model.canServeLayers)
        val gpu=args.getString("device")=="gpu"
        val count=requireNotNull(args.getString("exchanges")?.toIntOrNull())
        require(count in 1..12)
        val previous=library.models()
        // Also exercise the case where the local chat profile selects
        // llama.cpp, but the layer worker needs StellaLink.
        library.remember(listOf(model.copy(custom=Config(context=1024,threads=4,cacheMiB=0,
            engine=InferenceEngine.LLAMA))))
        val owner=object:ViewModelStoreOwner {override val viewModelStore=ViewModelStore()}
        lateinit var studio:Studio
        ins.runOnMainSync {
            studio=ViewModelProvider(owner,ViewModelProvider.AndroidViewModelFactory.getInstance(app))[Studio::class.java]
        }
        val lan=studio.lan
        fun waitUntil(ms:Long,ready:()->Boolean) {
            val end=SystemClock.elapsedRealtime()+ms
            while(!ready()) {
                lan.state.value.error?.let{fail(it)}
                if(SystemClock.elapsedRealtime()>=end) fail(studio.state.value.notice ?: "Windows peer timed out")
                SystemClock.sleep(50)
            }
        }
        try {
            stage("starting TLS worker")
            val key=studio.rotateLanKey()
            ins.runOnMainSync {studio.startLayers(model,Random.nextInt(23000,49000),gpu)}
            waitUntil(15000){lan.state.value.running}
            val live=lan.state.value
            assertTrue(live.layers)
            assertEquals(key,lan.key())
            // The key only belongs to the isolated fixture. The Windows
            // runner reads it through a private process pipe and never logs it.
            ins.sendStatus(2,Bundle().apply {putString("test_pair",live.url+" "+live.fingerprint+" "+key)})
            waitUntil(90000){lan.state.value.completed>=count && !studio.state.value.busy}
            assertTrue(lan.state.value.external)
            assertEquals(count,lan.state.value.completed)
            assertNull(studio.state.value.loaded)
            assertNull(studio.state.value.metrics)
            assertTrue(studio.state.value.chat.turns.isEmpty())
        } finally {
            studio.stopLan()
            studio.rotateLanKey()
            ins.runOnMainSync {owner.viewModelStore.clear()}
            library.remember(previous)
        }
        assertFalse(lan.state.value.running)
    }
}
