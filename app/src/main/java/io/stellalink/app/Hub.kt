package io.stellalink.app

import android.net.Uri
import androidx.core.net.toUri
import org.json.JSONArray
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.io.IOException
import java.io.InputStream
import java.io.InterruptedIOException
import java.net.URL
import java.util.Locale
import javax.net.ssl.HttpsURLConnection

internal enum class Hub(val label:String,val origin:String) {
    MS("魔搭","https://www.modelscope.cn"),
    HF("Hugging Face","https://huggingface.co")
}
private fun pathPart(raw:String):String {
    require(raw.isNotEmpty() && raw!="." && raw!=".." && raw.length<=512 &&
        raw.none { it.isISOControl() || it=='\\' || it=='/' }) {"仓库中的文件路径无效"}
    return Uri.encode(raw)
}
private fun webPath(raw:String)=raw.split('/').joinToString("/",transform=::pathPart)
internal data class Repo(val hub:Hub,val id:String,val downloads:Long=0,val likes:Long=0,val license:String="",
                         val revision:String="") {
    init {
        require(id.length<=300 && id.count{it=='/'}==1 && webPath(id).isNotBlank()) {"请输入作者名和模型仓库名"}
        require(revision.isEmpty() || revision.matches(Regex("[a-fA-F0-9]{7,64}")))
    }
    val web get()=hub.origin+(if(hub==Hub.MS) "/models/" else "/")+webPath(id)
    fun download(path:String):String {
        val branch=revision.ifEmpty { if(hub==Hub.MS) "master" else "main" }
        return web+"/resolve/"+branch+"/"+webPath(path)
    }
    companion object {
        fun direct(value:String,default:Hub):Repo? {
            val raw=value.trim()
            if(raw.startsWith("https://",true)) {
                val uri=raw.toUri()
                val parts=uri.pathSegments
                val hub=when(uri.host?.lowercase(Locale.ROOT)) {
                    "modelscope.cn","www.modelscope.cn" -> Hub.MS
                    "huggingface.co","www.huggingface.co" -> Hub.HF
                    else -> error("请粘贴魔搭或 Hugging Face 的公开仓库链接")
                }
                val start=if(hub==Hub.MS && parts.firstOrNull()=="models") 1 else 0
                require(parts.size>=start+2) {"仓库链接不完整"}
                return Repo(hub,parts[start]+"/"+parts[start+1])
            }
            if(raw.count{it=='/'}==1 && raw.none{it.isWhitespace()}) return Repo(default,raw)
            return null
        }
    }
}
internal data class Artifact(val path:String,val size:Long,val digest:String) {
    init {
        require(path.length<=1024 && ImageWeights.supported(path) && webPath(path).isNotBlank() &&
            size in 24..(1L shl 40) && (digest.isEmpty() || digest.matches(Regex("[a-f0-9]{64}")))) {
            "模型文件的名称、长度或校验值无效"
        }
    }
}
internal data class ChoiceFile(val repo:Repo,val path:String,val files:List<Artifact>,val expected:Int=1,
                              val image:Boolean=path.endsWith(".safetensors",true)) {
    val safeTensors=path.endsWith(".safetensors",true)
    val name=if(safeTensors && '/' in path)
        path.substringBeforeLast('/').substringAfterLast('/')+"-"+path.substringAfterLast('/') else path.substringAfterLast('/')
    val size=files.sumOf { it.size }
    val complete=expected==files.size && expected in 1..512 && (!safeTensors || image && expected==1)
    val verifiedSource=files.all { it.digest.isNotEmpty() }
    val identity=repo.hub.name+":"+repo.id+"/"+path+"#"+expected
    // Converted artifacts sometimes retain the source precision (e.g.
    // model-f16-Q4_K_M). The last quantization suffix names the output.
    val quant=Regex("""(?i)(?:^|[-_. ])([IT]?Q[0-9][A-Z0-9_]*|BF16|F16|F32|F8_E4M3|MXFP4|NVFP4|PTQ1_0)(?=[.\- ]|$)""")
        .findAll(name).lastOrNull()?.groupValues?.get(1)?.uppercase(Locale.ROOT)
    fun json():JSONObject = JSONObject().put("hub",repo.hub.name).put("id",repo.id)
        .put("revision",repo.revision).put("path",path).put("image",image).put("files",JSONArray().apply {
            for(f in files) put(JSONArray(listOf(f.path,f.size,f.digest)))
        })
    companion object {
        fun parse(obj:JSONObject):ChoiceFile {
            val repo=Repo(Hub.valueOf(obj.getString("hub")),obj.getString("id"),revision=obj.optString("revision"))
            val list=obj.getJSONArray("files")
            require(list.length() in 1..512)
            val files=List(list.length()) {
                val row=list.getJSONArray(it)
                Artifact(row.getString(0),row.getLong(1),row.getString(2))
            }
            return groupFiles(repo,files).single().let {it.copy(image=it.safeTensors || obj.optBoolean("image"))}.also {
                require(it.complete && it.path==obj.getString("path"))
            }
        }
    }
}
private val splitPattern=Regex("""^(.+)-(\d{5})-of-(\d{5})\.gguf$""",RegexOption.IGNORE_CASE)
internal fun groupFiles(repo:Repo,all:List<Artifact>):List<ChoiceFile> {
    val single=mutableListOf<ChoiceFile>()
    val groups=linkedMapOf<Pair<String,Int>,MutableMap<Int,Artifact>>()
    for(file in all.distinctBy{it.path}) {
        val m=splitPattern.matchEntire(file.path)
        if(m==null) single+=ChoiceFile(repo,file.path,listOf(file))
        else {
            val key=Pair(m.groupValues[1]+".gguf",m.groupValues[3].toInt())
            val i=m.groupValues[2].toInt()
            if(i in 1..key.second) groups.getOrPut(key){sortedMapOf()}[i]=file
        }
    }
    for((key,value) in groups) single+=ChoiceFile(repo,key.first,value.values.toList(),key.second)
    return single.sortedWith(compareBy({!it.complete},{it.name.contains("mmproj",true)},{it.size},{it.path}))
}
internal data class PageResult(val items:List<Repo>,val next:String?,val total:Int?=null)
internal class NetStatus(val status:Int,message:String):IOException(message)
internal class HubClient(private val shouldStop:()->Boolean={false}) {
    @Volatile private var current:HttpsURLConnection?=null
    @Volatile private var cancelled=false
    fun cancel() { cancelled=true; current?.disconnect() }
    private fun checkpoint() {
        if(cancelled || shouldStop() || Thread.currentThread().isInterrupted) throw InterruptedIOException("已暂停")
    }
    // No bearer tokens or cookies. Every redirect must stay on HTTPS.
    private fun <T> request(url:String,bytes:LongRange?=null,block:(HttpsURLConnection)->T):T {
        var endpoint=URL(url)
        repeat(8) {
            checkpoint()
            require(endpoint.protocol=="https" && endpoint.userInfo==null &&
                (endpoint.port==-1 || endpoint.port==443)) {"下载地址不安全"}
            val connection=endpoint.openConnection() as HttpsURLConnection
            current=connection
            try {
                connection.instanceFollowRedirects=false
                connection.useCaches=false
                connection.connectTimeout=if(bytes==null) 8000 else 15000
                connection.readTimeout=if(bytes==null) 12000 else 30000
                connection.setRequestProperty("User-Agent","StellaLink/${BuildConfig.VERSION_NAME} Android")
                connection.setRequestProperty("Accept-Encoding","identity")
                if(bytes!=null) connection.setRequestProperty("Range","bytes=${bytes.first}-${bytes.last}")
                else connection.setRequestProperty("Accept","application/json")
                checkpoint()
                val code=connection.responseCode
                when(code) {
                    301,302,303,307,308 -> {
                        val location=connection.getHeaderField("Location") ?: error("重定向地址缺失")
                        endpoint=URL(endpoint,location)
                    }
                    200,206 -> return block(connection)
                    else -> throw NetStatus(code,when(code) {
                        401,403 -> "仓库需要登录或授权，请选择公开模型"
                        404 -> "仓库或文件不存在，可能已更新"
                        429 -> "平台限制请求频率，请稍后重试"
                        else -> "模型平台暂时不可用（HTTP $code）"
                    })
                }
            } finally {
                current=null
                connection.disconnect()
            }
        }
        error("重定向次数过多")
    }
    private data class Json(val text:String,val next:String?)
    private fun json(url:String):Json {
        return try { fetchJson(url) } catch(e:IOException) {
            checkpoint()
            if((e is NetStatus && e.status<500) || e is javax.net.ssl.SSLException) throw e
            if(url.startsWith(Hub.MS.origin+"/")) fetchJson(url.replaceFirst(Hub.MS.origin,"https://modelscope.cn"))
            else throw e
        }
    }
    private fun fetchJson(url:String):Json=request(url) { c ->
        val bytes=ByteArrayOutputStream()
        val buf=ByteArray(32768)
        c.inputStream.use { input ->
            while(true) {
                checkpoint()
                val n=input.read(buf)
                if(n<0) break
                check(bytes.size()+n<=16*1024*1024) {"仓库目录过大，请缩小搜索范围"}
                bytes.write(buf,0,n)
            }
        }
        val link=c.getHeaderField("Link").orEmpty().split(',').firstOrNull {it.contains("rel=\"next\"")}
        val cursor=link?.substringAfter('<')?.substringBefore('>')?.let{it.toUri().getQueryParameter("cursor")}
        Json(bytes.toString("UTF-8"),cursor)
    }
    fun search(hub:Hub,query:String,onlyGguf:Boolean,latest:Boolean,cursor:String?=null):PageResult {
        val term=Uri.encode(query.trim())
        require(term.isNotBlank() && term.length<=1800) {"请输入模型关键词"}
        val items=mutableListOf<Repo>()
        if(hub==Hub.MS) {
            val page=cursor?.toIntOrNull() ?: 1
            val sort=if(latest) "last_modified" else "downloads"
            val filter=if(onlyGguf) "&filter.library=gguf" else ""
            val data=JSONObject(json(hub.origin+"/openapi/v1/models?search=$term&sort=$sort&page_size=24&page_number=$page$filter").text)
                .optJSONObject("data") ?: error("魔搭未返回仓库信息")
            val models=data.getJSONArray("models")
            for(i in 0 until models.length()) {
                val o=models.getJSONObject(i)
                val id=o.optString("id")
                if(!o.optBoolean("private") && !o.optBoolean("gated") && id.count{it=='/'}==1)
                    items+=Repo(hub,id,o.optLong("downloads"),o.optLong("likes"),o.optString("license"))
            }
            val total=data.optInt("total_count")
            return PageResult(items,if(page*24<total && models.length()>0) (page+1).toString() else null,total)
        }
        val sort=if(latest) "lastModified" else "downloads"
        val filter=if(onlyGguf) "&filter=gguf" else ""
        val next=cursor?.let{"&cursor="+Uri.encode(it)}.orEmpty()
        val result=json(hub.origin+"/api/models?search=$term&sort=$sort&direction=-1&limit=24$filter$next")
        val models=JSONArray(result.text)
        for(i in 0 until models.length()) {
            val o=models.getJSONObject(i)
            val id=o.optString("id",o.optString("modelId"))
            if(o.optBoolean("private") || o.optString("gated","false")!="false" || id.count{it=='/'}!=1) continue
            val tags=o.optJSONArray("tags") ?: JSONArray()
            val license=(0 until tags.length()).map{tags.optString(it)}.firstOrNull{it.startsWith("license:")}
                ?.substringAfter(':').orEmpty()
            val rev=o.optString("sha").takeIf{it.matches(Regex("[a-fA-F0-9]{40}"))}.orEmpty()
            items+=Repo(hub,id,o.optLong("downloads"),o.optLong("likes"),license,rev)
        }
        return PageResult(items,result.next)
    }
    fun files(repo:Repo,images:Boolean=false):List<ChoiceFile> {
        val all=mutableListOf<Artifact>()
        fun add(path:String,size:Long,rawHash:String) {
            if(!ImageWeights.supported(path) || !images && !path.endsWith(".gguf",true) || size<24) return
            val digest=rawHash.removePrefix("sha256:").lowercase(Locale.ROOT)
                .takeIf{it.matches(Regex("[0-9a-f]{64}"))}.orEmpty()
            all+=Artifact(path,size,digest)
        }
        val base=repo.hub.origin+"/api"
        val id=webPath(repo.id)
        if(repo.hub==Hub.MS) {
            val response=json("$base/v1/models/$id/repo/files?Revision=master&Recursive=true")
            val list=JSONObject(response.text).optJSONObject("Data")?.optJSONArray("Files")
                ?: error("没有可读取的仓库目录")
            for(i in 0 until list.length()) {
                val f=list.getJSONObject(i)
                add(f.optString("Path",f.optString("Name")),f.optLong("Size"),f.optString("Sha256"))
            }
        } else {
            var suffix=""
            val branch=repo.revision.ifEmpty{"main"}
            var count=0
            do {
                val result=json("$base/models/$id/tree/$branch?recursive=true&expand=false&limit=500$suffix")
                val list=JSONArray(result.text)
                for(i in 0 until list.length()) {
                    val f=list.getJSONObject(i)
                    if(f.optString("type")=="file")
                        add(f.getString("path"),f.optLong("size"),f.optJSONObject("lfs")?.optString("oid").orEmpty())
                }
                suffix=result.next?.let{"&cursor="+Uri.encode(it)}.orEmpty()
                check(++count<100) {"仓库文件过多"}
            } while(suffix.isNotEmpty())
        }
        return groupFiles(repo,all).map {it.copy(image=images)}
    }
    fun <T> range(repo:Repo,file:Artifact,from:Long,until:Long,consume:(InputStream)->T):T {
        require(from in 0 until until && until<=file.size)
        return request(repo.download(file.path),from until until) { c ->
            if(c.responseCode==206) {
                val range=c.getHeaderField("Content-Range").orEmpty()
                check(range.equals("bytes $from-${until-1}/${file.size}",true)) {"数据范围发生变化，请刷新仓库"}
            } else check(from==0L && until==file.size) {"来源未支持断点续传，已保留进度"}
            check(c.contentLengthLong<0 || c.contentLengthLong==until-from) {"文件大小与仓库不一致"}
            check(c.contentEncoding?.equals("identity",true)!=false) {"数据编码无法校验"}
            c.inputStream.use(consume)
        }
    }
}
