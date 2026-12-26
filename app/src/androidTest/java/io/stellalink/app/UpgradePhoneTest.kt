package io.stellalink.app

import android.content.pm.PackageManager
import android.os.ParcelFileDescriptor
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import okhttp3.OkHttpClient
import okhttp3.Request
import org.junit.Assert.*
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File
import java.io.IOException
import java.security.MessageDigest
import java.util.concurrent.TimeUnit

/** Optional in-place migration checks. Neither file paths nor conversation data leave the device. */
@RunWith(AndroidJUnit4::class)
class UpgradePhoneTest {
    private val ins=InstrumentationRegistry.getInstrumentation()
    private val app=ins.targetContext
    private val args=InstrumentationRegistry.getArguments()
    private val probe=app.getSharedPreferences("upgrade-probe",0)
    private val library=Library(app)
    @Suppress("DEPRECATION")
    private val pkg get()=app.packageManager.getPackageInfo(app.packageName,PackageManager.GET_SIGNING_CERTIFICATES)
    private fun digest(bytes:ByteArray)=MessageDigest.getInstance("SHA-256").digest(bytes).joinToString("") {
        (it.toInt() and 255).toString(16).padStart(2,'0')
    }
    private fun snapshot():String {
        val models=library.models()
        assertTrue(models.isNotEmpty())
        for(m in models) library.withFile(m.uri) { assertEquals(m.size,it.statSize) }
        val file=File(app.noBackupFilesDir,"chats-v1.json")
        val chats=if(file.isFile) digest(file.readBytes()) else "none"
        // Hash the persisted representation. A new defaulted Config property
        // changes toString() even when the on-disk preferences are identical.
        val saved=app.getSharedPreferences("launch",0).all.toSortedMap().entries.joinToString("\n") {
            it.key+"="+digest(it.value.toString().toByteArray())
        }
        return digest((app.applicationInfo.uid.toString()+"\n"+saved+"\n"+chats).toByteArray())
    }
    @Test fun beforeUpgrade() {
        assumeTrue(args.getString("upgrade")=="record")
        val mark=digest(pkg.signingInfo!!.apkContentsSigners.single().toByteArray())
        check(probe.edit().putString("data",snapshot()).putString("old",mark).putLong("code",pkg.longVersionCode).commit())
        Log.i("StellaUpgrade","before v"+pkg.versionName+" files="+library.models().size)
    }
    @Test fun afterUpgrade() {
        assumeTrue(args.getString("upgrade")=="verify")
        val old=requireNotNull(probe.getString("old",null))
        val signers=pkg.signingInfo!!
        val chain=signers.signingCertificateHistory.map{digest(it.toByteArray())}
        assertTrue(old in chain)
        assertEquals(digest(signers.apkContentsSigners.single().toByteArray()),chain.last())
        assertTrue(pkg.longVersionCode>probe.getLong("code",Long.MAX_VALUE))
        assertEquals(probe.getString("data",null),snapshot())
        Log.i("StellaUpgrade","after v"+pkg.versionName+" files="+library.models().size+" history="+chain.size+
            " rotated="+(old!=chain.last())+" settings, files, UID and chats preserved")
        if(args.getString("rotate")=="yes") assertNotEquals(old,chain.last())
        check(probe.edit().clear().commit())
    }
}

/** The optional local fixture is a signed release APK pushed by the developer to an Android test phone. */
@RunWith(AndroidJUnit4::class)
class UpdateIntegrationTest {
    private val ins=InstrumentationRegistry.getInstrumentation()
    private val app=ins.targetContext
    private val args=InstrumentationRegistry.getArguments()
    private val store=UpdateStore(app,File(app.cacheDir,"release-probe"))

    @Test fun candidate() {
        val expect=args.getString("expect")
        assumeTrue(expect in listOf("allow","reject"))
        val plan=ReleaseInfo(requireNotNull(args.getString("version")),
            requireNotNull(args.getString("code")).toLong(),requireNotNull(args.getString("size")).toLong(),
            requireNotNull(args.getString("sha256")),"")
        val fd=ins.uiAutomation.executeShellCommand("cat /data/local/tmp/stellalink-candidate.apk")
        try {
            var bytes=0L
            val result=runCatching { ParcelFileDescriptor.AutoCloseInputStream(fd).use {
                store.receive(plan,it){n->bytes=n}
            } }
            assertEquals(plan.size,bytes)
            if(expect=="allow") {
                assertEquals(plan,result.getOrThrow())
                store.verifyFile(plan)
                val candidate=store.inspect(store.file(plan),plan)
                assertTrue(store.installed.signer in candidate.history)
                Log.i("StellaUpgrade","validated v"+plan.version+" bytes="+bytes+" history="+candidate.history.size)
                java.io.RandomAccessFile(store.file(plan),"rw").use{it.writeInt(123)}
                assertThrows(IllegalStateException::class.java){store.verifyFile(plan)}
            } else {
                val failure=result.exceptionOrNull()
                assertTrue(failure.toString(),failure is IllegalArgumentException && failure.message.orEmpty().contains("签名"))
                assertFalse(store.file(plan).exists())
                Log.i("StellaUpgrade","rejected unrelated signing key after valid SHA-256")
            }
        } finally {store.prune(null);store.root.delete()}
    }

    @Test fun publicRelease() {
        assumeTrue(args.getString("upgrade")=="public")
        val net=ReleaseClient()
        val release=net.latest()
        val current=store.installed
        assertEquals(args.getString("version"),release.version)
        assertEquals(args.getString("sha256"),release.sha256)
        if(release.newerThan(current.version,current.code)) {
            try {
                val verified=net.fetch(release,store){}
                store.verifyFile(verified)
                Log.i("StellaUpgrade","published download verified v"+verified.version+" code="+verified.code)
            } finally {store.prune(null);store.root.delete()}
        } else {
            assertEquals(current.version,release.version)
            val digest=MessageDigest.getInstance("SHA-256")
            File(app.applicationInfo.sourceDir).inputStream().use {source->
                val data=ByteArray(65536)
                while(true) {
                    val n=source.read(data)
                    if(n<0) break
                    digest.update(data,0,n)
                }
            }
            assertEquals(release.sha256,digest.digest().shaHex())
            Log.i("StellaUpgrade","installed APK matches GitHub v"+release.version)
        }
    }

    /** Explicit network test for the fallback manifest and the entire published asset.
     * Streams to the digest, leaving the installed version and update cache untouched. */
    @Test fun publicAssets() {
        assumeTrue(args.getString("upgrade")=="assets")
        val client=OkHttpClient.Builder().followRedirects(false).followSslRedirects(false)
            .connectTimeout(10,TimeUnit.SECONDS).readTimeout(25,TimeUnit.SECONDS)
            .callTimeout(10,TimeUnit.MINUTES).addInterceptor { chain ->
                if(chain.request().url.toString()==ReleaseInfo.ENDPOINT) throw IOException("Force manifest route")
                chain.proceed(chain.request())
            }.build()
        val manifest=ReleaseClient(client).latest()
        assertEquals(args.getString("version"),manifest.version)
        assertEquals(args.getString("sha256"),manifest.sha256)
        if(manifest.version==store.installed.version) assertEquals(store.installed.code,manifest.code)
        var request=Request.Builder().url(manifest.url).header("Accept-Encoding","identity")
            .header("User-Agent","StellaLink-Android").build()
        repeat(6) {
            ReleaseClient.checked(request.url)
            client.newCall(request).execute().use { response ->
                if(response.isRedirect) {
                    val location=requireNotNull(response.header("Location"))
                    request=request.newBuilder().url(requireNotNull(request.url.resolve(location))).build()
                } else {
                    assertEquals(200,response.code)
                    val digest=MessageDigest.getInstance("SHA-256")
                    val source=requireNotNull(response.body).byteStream()
                    val buffer=ByteArray(65536)
                    var size=0L
                    while(true) {
                        val n=source.read(buffer)
                        if(n<0) break
                        size+=n
                        assertTrue(size<=manifest.size)
                        digest.update(buffer,0,n)
                    }
                    assertEquals(manifest.size,size)
                    assertEquals(manifest.sha256,digest.digest().shaHex())
                    Log.i("StellaUpgrade","manifest and full published APK match v"+manifest.version+" bytes="+size)
                    return
                }
            }
        }
        fail("Too many redirects")
    }
}
