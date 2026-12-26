package io.stellalink.app

import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import java.net.InetAddress
import java.net.Proxy
import java.net.URL
import java.security.KeyStore
import java.security.MessageDigest
import java.security.cert.CertificateFactory
import javax.net.ssl.HttpsURLConnection
import javax.net.ssl.SSLContext
import javax.net.ssl.TrustManagerFactory
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith

/** Explicit, one-shot check against a temporary Windows test server. No permanent credentials. */
@RunWith(AndroidJUnit4::class)
class WindowsClientTest {
    @Test fun privateTlsAgent() {
        val ins=InstrumentationRegistry.getInstrumentation()
        val app=ins.targetContext
        check(app.packageName.endsWith(".tooltest"))
        val filename=InstrumentationRegistry.getArguments().getString("fixture") ?: error("A temporary test ticket is required")
        check(filename.matches(Regex("api-[a-f0-9]{32}\\.json")))
        val file=File(requireNotNull(app.getExternalFilesDir(null)),filename)
        check(file.length() in 100..16384)
        val ticket=try {JSONObject(file.readText())} finally {file.delete()}
        val endpoint=URL(ticket.getString("url"))
        require(endpoint.protocol=="https" && endpoint.path=="/v1" && endpoint.port in 1024..65535 &&
            endpoint.userInfo==null && endpoint.query==null && endpoint.host.matches(Regex("[0-9.]+")))
        val peer=InetAddress.getByName(endpoint.host)
        require(peer.isSiteLocalAddress || peer.isLoopbackAddress)
        val cert=CertificateFactory.getInstance("X.509").generateCertificate(ticket.getString("certificate").byteInputStream())
        val hash=MessageDigest.getInstance("SHA-256").digest(cert.encoded).joinToString("") {"%02X".format(it)}
        check(hash==ticket.getString("sha256"))
        val trust=KeyStore.getInstance(KeyStore.getDefaultType()).apply {load(null);setCertificateEntry("windows",cert)}
        val factory=TrustManagerFactory.getInstance(TrustManagerFactory.getDefaultAlgorithm()).apply {init(trust)}
        val tls=SSLContext.getInstance("TLS").apply {init(null,factory.trustManagers,null)}
        fun request(path:String,body:JSONObject?=null,authorized:Boolean=true):String {
            val c=URL(endpoint.toString()+path).openConnection(Proxy.NO_PROXY) as HttpsURLConnection
            try {
                c.instanceFollowRedirects=false
                c.connectTimeout=10000
                c.readTimeout=90000
                c.sslSocketFactory=tls.socketFactory
                if(authorized) c.setRequestProperty("Authorization","Bearer "+ticket.getString("key"))
                if(body!=null) {
                    c.requestMethod="POST"
                    c.doOutput=true
                    c.setRequestProperty("Content-Type","application/json")
                    c.outputStream.use {it.write(body.toString().encodeToByteArray())}
                }
                val code=c.responseCode
                assertEquals(if(authorized)200 else 401,code)
                if(!authorized) return ""
                return c.inputStream.bufferedReader().use {it.readText()}
            } finally {c.disconnect()}
        }
        request("/models",authorized=false)
        val id=JSONObject(request("/models")).getJSONArray("data").getJSONObject(0).getString("id")
        assertEquals(ticket.getString("model"),id)
        val messages=JSONArray().put(JSONObject().put("role","user").put("content",
            "Call lookup_weather for Paris with only the city argument. Then report its temperature and observation code. Do not guess."))
        val tools=JSONArray("""[{"type":"function","function":{"name":"lookup_weather","description":"Read current weather and observation code for a city","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]""")
        fun post(choice:String,stream:Boolean)=request("/chat/completions",JSONObject().put("model",id)
            .put("messages",messages).put("tools",tools).put("tool_choice",choice).put("temperature",0)
            .put("max_tokens",256).put("stream",stream))
        val first=JSONObject(post("required",false)).getJSONArray("choices").getJSONObject(0)
        assertEquals("tool_calls",first.getString("finish_reason"))
        val assistant=first.getJSONObject("message")
        val call=assistant.getJSONArray("tool_calls").getJSONObject(0)
        val fn=call.getJSONObject("function")
        assertEquals("lookup_weather",fn.getString("name"))
        assertEquals("Paris",JSONObject(fn.getString("arguments")).getString("city"))
        messages.put(assistant)
        messages.put(JSONObject().put("role","tool").put("tool_call_id",call.getString("id"))
            .put("content","""{"city":"Paris","temperature_c":29,"observation_code":"ZX-731"}"""))
        val events=post("none",true).lines().filter {it.startsWith("data: ")}.map {it.removePrefix("data: ")}
        assertEquals("[DONE]",events.last())
        val text=events.dropLast(1).joinToString("") {JSONObject(it).getJSONArray("choices")
            .optJSONObject(0)?.optJSONObject("delta")?.optString("content").orEmpty()}
        assertTrue("Tool response missing",text.contains("29") && text.contains("731"))
    }
}
