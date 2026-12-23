package io.stellalink.app

import android.content.ClipData
import android.content.Context
import android.content.Intent
import android.content.pm.PackageInfo
import android.content.pm.PackageManager
import android.os.Build
import androidx.core.content.FileProvider
import org.json.JSONObject
import java.io.File
import java.io.InputStream
import java.security.MessageDigest

class UpdateFiles : FileProvider()

/** Only canonical stable releases are eligible. No server-controlled URL is executed. */
internal data class ReleaseInfo(
    val version:String, val code:Long, val size:Long, val sha256:String, val notes:String
) {
    val name get()="StellaLink-$version-arm64.apk"
    val page get()="$PROJECT/releases/tag/v$version"
    val url get()="$PROJECT/releases/download/v$version/$name"

    init {
        require(versionPattern.matches(version) && code in 0..Int.MAX_VALUE.toLong()) {"版本号格式不正确"}
        require(size in 1..128L*1024*1024 && digestPattern.matches(sha256)) {"安装包缺少有效大小或 SHA-256"}
    }
    fun newerThan(local:String,currentCode:Long):Boolean {
        if(code!=0L && code<=currentCode) return false
        if(!versionPattern.matches(local)) return false
        val candidate=version.split('.')
        val installed=local.split('.')
        for(i in 0..2) {
            val delta=candidate[i].toInt()-installed[i].toInt()
            if(delta!=0) return delta>0
        }
        return false
    }

    fun manifest()=JSONObject().put("schema",1).put("package",PACKAGE).put("version",version)
        .put("versionCode",code).put("name",name).put("size",size).put("sha256",sha256)
        .put("notes",notes).toString()

    companion object {
        const val PACKAGE="io.stellalink.app"
        const val REPOSITORY="Coyami-Mengluo/StellaLink"
        const val PROJECT="https://github.com/$REPOSITORY"
        const val ENDPOINT="https://api.github.com/repos/$REPOSITORY/releases/latest"
        const val MANIFEST="$PROJECT/releases/latest/download/update.json"
        private val versionPattern=Regex("""(?:0|[1-9][0-9]{0,6})(?:\.(?:0|[1-9][0-9]{0,6})){2}""")
        private val digestPattern=Regex("[a-f0-9]{64}")
        private fun summary(text:String)=text.replace("\r","").trim().take(1600)

        fun fromManifest(text:String,localCache:Boolean=false):ReleaseInfo {
            val obj=JSONObject(text)
            require(obj.getInt("schema")==1 && obj.getString("package")==PACKAGE) {"更新清单不适用于本应用"}
            val info=ReleaseInfo(obj.getString("version"),obj.getLong("versionCode"),obj.getLong("size"),
                obj.getString("sha256"),summary(obj.optString("notes")))
            require((localCache || info.code>0) && obj.getString("name")==info.name) {"安装包名称或版本不正确"}
            return info
        }

        fun fromGitHub(text:String):ReleaseInfo {
            val release=JSONObject(text)
            require(!release.getBoolean("prerelease") && !release.getBoolean("draft")) {"只支持正式发布版本"}
            val tag=release.getString("tag_name")
            require(tag.startsWith('v') && versionPattern.matches(tag.drop(1))) {"无法识别正式版标签"}
            val version=tag.drop(1)
            val assets=release.getJSONArray("assets")
            val file=(0 until assets.length()).map{assets.getJSONObject(it)}.singleOrNull {
                it.optString("name")=="StellaLink-$version-arm64.apk" && it.optString("state")=="uploaded"
            } ?: error("未找到对应的 arm64 安装包")
            val digest=file.getString("digest")
            require(digest.startsWith("sha256:")) {"安装包未提供 SHA-256"}
            // GitHub does not expose Android versionCode. Always verify it from the APK.
            val result=ReleaseInfo(version,0,file.getLong("size"),digest.substringAfter(':'),
                summary(release.optString("body")))
            require(file.getString("browser_download_url")==result.url) {"更新地址与发布仓库不一致"}
            return result
        }
    }
}

internal fun ByteArray.shaHex()=joinToString(""){(it.toInt() and 255).toString(16).padStart(2,'0')}

internal data class ApkIdentity(val packageName:String,val version:String,val code:Long,
                                val signer:String,val history:List<String>,val minSdk:Int) {
    companion object {
        fun read(info:PackageInfo):ApkIdentity {
            val signed=requireNotNull(info.signingInfo) {"安装包没有有效签名"}
            require(!signed.hasMultipleSigners()) {"无法核对多重签名"}
            fun fingerprint(bytes:ByteArray)=MessageDigest.getInstance("SHA-256").digest(bytes).shaHex()
            val current=fingerprint(signed.apkContentsSigners.single().toByteArray())
            val chain=signed.signingCertificateHistory?.map {fingerprint(it.toByteArray())}
                ?.takeIf{it.isNotEmpty()} ?: listOf(current)
            check(chain.last()==current) {"签名历史不一致"}
            return ApkIdentity(info.packageName,info.versionName.orEmpty(),info.longVersionCode,
                current,chain,requireNotNull(info.applicationInfo).minSdkVersion)
        }
    }

    fun verifyUpgrade(next:ApkIdentity,expected:ReleaseInfo) {
        require(packageName==ReleaseInfo.PACKAGE && next.packageName==packageName) {"安装包不属于 StellaLink"}
        require(next.version==expected.version && next.code>code &&
            (expected.code==0L || expected.code==next.code) && expected.newerThan(version,code)) {"已拦截版本不符或降级安装包"}
        require(next.minSdk<=Build.VERSION.SDK_INT) {"此版本需要更高的 Android 系统"}
        // Trust the installed current signer or a forward rotation. Sharing only
        // an ancestor is insufficient. Android verifies proof-of-rotation on install.
        require(next.history.lastOrNull()==next.signer &&
            (next.signer==signer || (signer in next.history && next.signer !in history))) {"更新签名与当前应用不匹配"}
    }
}

internal class UpdateStore(private val app:Context,val root:File=File(app.cacheDir,"updates")) {
    private val pm=app.packageManager
    @Suppress("DEPRECATION")
    val installed:ApkIdentity by lazy {
        ApkIdentity.read(pm.getPackageInfo(app.packageName,PackageManager.GET_SIGNING_CERTIFICATES))
    }
    fun file(info:ReleaseInfo)=File(root,info.name)

    @Suppress("DEPRECATION")
    fun inspect(apk:File,info:ReleaseInfo):ApkIdentity {
        val pkg=pm.getPackageArchiveInfo(apk.path,PackageManager.GET_SIGNING_CERTIFICATES)
            ?: error("安装包不完整或没有有效签名")
        return ApkIdentity.read(pkg).also{installed.verifyUpgrade(it,info)}
    }

    fun prune(keep:ReleaseInfo?) {
        root.listFiles().orEmpty().filter {
            it.isFile && it.name!=keep?.name && (it.name.startsWith("download-") && it.name.endsWith(".part") ||
                it.name.matches(Regex("""StellaLink-[0-9.]+-arm64\.apk""")))
        }.forEach{it.delete()}
    }

    /** Keep partial bytes outside the published name, and recheck on every install tap. */
    fun receive(info:ReleaseInfo,input:InputStream,progress:(Long)->Unit):ReleaseInfo {
        check(info.newerThan(installed.version,installed.code)) {"当前已是较新版本"}
        check(root.isDirectory || root.mkdirs()) {"无法创建应用更新目录"}
        check(android.os.StatFs(root.path).availableBytes>=info.size*2+16*MiB) {"手机可用空间不足"}
        val tmp=File.createTempFile("download-",".part",root)
        try {
            val md=MessageDigest.getInstance("SHA-256")
            tmp.outputStream().buffered().use { out->
                val buffer=ByteArray(64*1024)
                var bytes=0L
                while(true) {
                    val n=input.read(buffer)
                    if(n<0) break
                    bytes+=n
                    check(bytes<=info.size) {"安装包超过发布大小"}
                    md.update(buffer,0,n)
                    out.write(buffer,0,n)
                    progress(bytes)
                }
                check(bytes==info.size) {"下载未完成，请重试"}
            }
            check(md.digest().shaHex()==info.sha256) {"安装包 SHA-256 不匹配，已停止更新"}
            progress(info.size)
            // PackageManager expects an APK extension on some Android releases.
            val target=file(info)
            check(tmp.renameTo(target)) {"无法保存安装包"}
            return try {
                val id=inspect(target,info)
                info.copy(code=id.code)
            } catch(t:Throwable) { target.delete(); throw t }
        } finally {tmp.delete()}
    }

    fun verifyFile(info:ReleaseInfo,checkpoint:()->Unit={}) {
        val apk=file(info)
        check(apk.isFile && apk.length()==info.size) {"安装包已失效，请重新下载"}
        val hash=MessageDigest.getInstance("SHA-256")
        apk.inputStream().use {source->
            val b=ByteArray(65536)
            while(true) {
                checkpoint()
                val n=source.read(b)
                if(n<0) break
                hash.update(b,0,n)
            }
        }
        check(hash.digest().shaHex()==info.sha256) {"安装包已改变，请重新下载"}
        inspect(apk,info)
    }
    fun installIntent(info:ReleaseInfo):Intent {
        val uri=FileProvider.getUriForFile(app,app.packageName+".updates",file(info))
        return Intent(Intent.ACTION_VIEW).apply {
            setDataAndType(uri,"application/vnd.android.package-archive")
            clipData=ClipData.newRawUri("StellaLink",uri)
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
    }
}
