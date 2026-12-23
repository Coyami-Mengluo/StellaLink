package io.stellalink.app

import android.content.Intent
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import okhttp3.OkHttpClient
import okhttp3.Protocol
import okhttp3.Response
import okhttp3.ResponseBody.Companion.toResponseBody
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import java.io.ByteArrayInputStream
import java.io.File
import java.io.IOException
import java.security.MessageDigest
import java.util.concurrent.CancellationException

@RunWith(AndroidJUnit4::class)
class UpdatePhoneTest {
    private val app=InstrumentationRegistry.getInstrumentation().targetContext
    private val future=ReleaseInfo("20.1.0",200001,4096,"a".repeat(64),"更新说明")
    private val asset get()=JSONObject().put("name",future.name).put("size",future.size)
        .put("browser_download_url",future.url).put("state","uploaded").put("digest","sha256:"+future.sha256)
    private fun release(a:JSONObject=asset)=JSONObject().put("draft",false).put("prerelease",false)
        .put("tag_name","v"+future.version).put("body",future.notes).put("assets",JSONArray().put(a))
    private fun isolated(action:(UpdateStore)->Unit) {
        val root=File(app.cacheDir,"update-test")
        val store=UpdateStore(app,root)
        store.prune(null)
        try {action(store)} finally {store.prune(null);root.delete()}
    }

    @Test fun stableVersionsAndExactAsset() {
        val patch=ReleaseInfo("0.7.1",8,4096,"a".repeat(64),"Agent schema compatibility")
        assertTrue(patch.newerThan("0.7.0",7))
        assertTrue(patch.copy(code=0).newerThan("0.7.0",7)) // GitHub release metadata has no versionCode.
        assertFalse(patch.newerThan("0.7.1",8))
        assertFalse(patch.copy(code=6).newerThan("0.7.0",7))
        assertEquals(future,ReleaseInfo.fromManifest(future.manifest()))
        val api=ReleaseInfo.fromGitHub(release().toString())
        assertEquals(future.copy(code=0),api)
        assertEquals(api,ReleaseInfo.fromManifest(api.manifest(),true))
        assertTrue(api.newerThan("9.10.999",10))
        assertFalse(api.newerThan("20.1.0",10))
        assertFalse(api.newerThan("20.12.0",10))
        assertFalse(future.newerThan("1.0.0",future.code))
        for (j in listOf(release().put("prerelease",true),release().put("draft",true),
            release().put("tag_name","v20.1.0-rc1"),release().put("tag_name","v20.01.0"),
            release(asset.put("digest","sha256:123")),release(asset.put("browser_download_url","https://github.com/other")),
            release(asset.put("size",1024L*1024*256)),release(asset.put("state","new")),
            release().put("assets",JSONArray().put(asset).put(asset)))) {
            assertTrue(runCatching{ReleaseInfo.fromGitHub(j.toString())}.isFailure)
        }
        for (field in listOf("package","name","sha256","schema","version","versionCode")) {
            assertTrue(runCatching { ReleaseInfo.fromManifest(JSONObject(future.manifest())
                .put(field,"invalid").toString()) }.isFailure)
        }
    }

    @Test fun redirectPolicyAndNoExternalRedirects() {
        // Send every redirect through the same client that will fetch an APK.
        for(url in listOf("http://github.com/path","https://github.com.example.org/",
            "https://github.com:8080","https://x@github.com","https://localhost/file.apk",
            "https://release-assets.githubusercontent.com/sample")) {
            var calls=0
            val client=ReleaseClient(OkHttpClient.Builder().addInterceptor { chain->
                calls++
                val builder=Response.Builder().request(chain.request()).protocol(Protocol.HTTP_1_1)
                if(calls==1) builder.code(302).header("Location",url)
                    .message("Found").body("".toResponseBody()).build()
                else builder.code(200).message("OK").body(release().toString().toResponseBody()).build()
            }.build())
            if(url.startsWith("https://release-assets.githubusercontent.com/")) {
                assertEquals(future.copy(code=0),client.latest())
                assertEquals(2,calls)
            } else {
                assertThrows(IllegalArgumentException::class.java){client.latest()}
                assertEquals(1,calls)
            }
        }
    }

    @Test fun offlineFallbackAndCancellation() {
        val calls=mutableListOf<String>()
        val fallback=ReleaseClient(OkHttpClient.Builder().addInterceptor {chain->
            val url=chain.request().url.toString()
            calls+=url
            if(url==ReleaseInfo.ENDPOINT) throw IOException("metadata temporarily unavailable")
            Response.Builder().request(chain.request()).protocol(Protocol.HTTP_1_1).code(200)
                .message("OK").body(future.manifest().toResponseBody()).build()
        }.build())
        assertEquals(future,fallback.latest())
        assertEquals(listOf(ReleaseInfo.ENDPOINT,ReleaseInfo.MANIFEST),calls)
        val offline=ReleaseClient(OkHttpClient.Builder().addInterceptor {throw IOException("offline")}.build())
        assertThrows(IOException::class.java){offline.latest()}
        offline.cancel()
        assertThrows(CancellationException::class.java){offline.latest()}
    }

    @Test fun signersAndVersionCannotMoveBackwards() {
        val old=ApkIdentity(ReleaseInfo.PACKAGE,"0.5.0",5,"a",listOf("a"),29)
        val next=old.copy(version=future.version,code=future.code,signer="b",history=listOf("a","b"))
        old.verifyUpgrade(next,future)
        old.verifyUpgrade(next.copy(signer="a",history=listOf("a")),future)
        for(other in listOf(next.copy(packageName="other"),next.copy(version="1.0.0"),
            next.copy(code=5),next.copy(code=4),next.copy(signer="c",history=listOf("c")),
            next.copy(signer="b",history=listOf("b","a")),next.copy(minSdk=999))) {
            assertThrows(IllegalArgumentException::class.java){old.verifyUpgrade(other,future)}
        }
        val current=old.copy(signer="b",history=listOf("a","b"))
        assertThrows(IllegalArgumentException::class.java) {
            current.verifyUpgrade(next.copy(signer="a",history=listOf("a")),future)
        }
        assertThrows(IllegalArgumentException::class.java) {
            current.verifyUpgrade(next.copy(signer="c",history=listOf("a","c")),future)
        }
    }

    @Test fun shortLongDamagedAndCancelledLeaveNoPackage()=isolated {store->
        val samples=listOf(100,4096,4097)
        for(count in samples) {
            val data=ByteArrayInputStream(ByteArray(count))
            assertThrows(IllegalStateException::class.java){store.receive(future,data){}}
            assertTrue(store.root.listFiles().orEmpty().isEmpty())
        }
        val bytes=ByteArray(4096)
        val validHash=MessageDigest.getInstance("SHA-256").digest(bytes).shaHex()
        assertThrows(IllegalStateException::class.java){
            store.receive(future.copy(sha256=validHash),bytes.inputStream()){}
        }
        assertThrows(CancellationException::class.java){
            store.receive(future,bytes.inputStream()){throw CancellationException()}
        }
        assertTrue(store.root.listFiles().orEmpty().isEmpty())
    }

    @Test fun actualPackageAndNarrowInstallerGrant()=isolated {test->
        val current=File(app.applicationInfo.sourceDir)
        assertTrue(current.isFile)
        assertEquals(app.packageName,test.installed.packageName)
        assertThrows(IllegalArgumentException::class.java) {test.inspect(current,future)}
        val store=UpdateStore(app)
        val intent=store.installIntent(future)
        assertEquals(Intent.ACTION_VIEW,intent.action)
        assertEquals("application/vnd.android.package-archive",intent.type)
        val uri=requireNotNull(intent.data)
        assertEquals("content",uri.scheme)
        assertEquals(app.packageName+".updates",uri.authority)
        assertEquals(uri,intent.clipData?.getItemAt(0)?.uri)
        assertEquals(Intent.FLAG_GRANT_READ_URI_PERMISSION,intent.flags)
        val provider=app.packageManager.resolveContentProvider(requireNotNull(uri.authority),0)!!
        assertFalse(provider.exported)
        assertTrue(provider.grantUriPermissions)
        assertThrows(IllegalArgumentException::class.java) {
            androidx.core.content.FileProvider.getUriForFile(app,uri.authority!!,File(app.filesDir,"private.txt"))
        }
    }
}
