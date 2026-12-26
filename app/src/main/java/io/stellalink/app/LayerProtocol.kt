package io.stellalink.app

import java.io.DataInputStream
import java.io.InputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder

internal val Model.canServeLayers get()=archCode in 0..9 && !deep && layers in 2..256 &&
    dim in 128..16384 && kvLayers==layers && perToken>0 && recurrentBytes==0L

internal data class LayerPlan(val fileHash:String,val layers:Int,val cut:Int,val width:Int,val context:Int) {
    companion object {
        const val PATH="/v1/stella/layers"
        const val UPGRADE="stellalink-layers/1"
        fun parse(headers:Map<String,String>):LayerPlan {
            if(!headers["connection"].equals("Upgrade",true) || headers["upgrade"]!=UPGRADE ||
                "expect" in headers || headers["content-length"]?.let {it!="0"}==true)
                invalid("请使用分层协同客户端连接。")
            fun number(key:String,range:IntRange):Int {
                val text=headers["x-stella-"+key].orEmpty()
                if(text.length !in 1..8 || text.any {it !in '0'..'9'}) invalid("分层参数无效。")
                return text.toIntOrNull()?.takeIf{it in range} ?: invalid("分层参数越界。")
            }
            val hash=headers["x-stella-file"].orEmpty()
            if(hash.length!=64 || hash.any{it !in '0'..'9' && it !in 'a'..'f'}) invalid("缺少模型校验值。")
            val layers=number("layers",2..256)
            return LayerPlan(hash,layers,number("cut",1 until layers),number("width",128..16384),
                number("context",64..16777216))
        }
    }
    fun verify(model:Model,maximum:Int) {
        if(!model.canServeLayers || model.layers!=layers || model.dim!=width)
            throw ApiFault(409,"model_mismatch","两端模型结构不一致。")
        if(context>minOf(model.maxContext,maximum))
            throw ApiFault(422,"context_limit","请求超出手机的上下文上限。")
    }
    fun accepted(weights:Long,kv:Long,gpu:Boolean)=
        "HTTP/1.1 101 Switching Protocols\r\nConnection: Upgrade\r\nUpgrade: $UPGRADE\r\n"+
        "X-Stella-Cut: $cut\r\nX-Stella-Weights: $weights\r\nX-Stella-Kv: $kv\r\n"+
        "X-Stella-Backend: ${if(gpu) "vulkan" else "cpu"}\r\n\r\n"
}

/** A private TLS stream carries one prompt followed by consecutive decode rows.
 * No lengths from the network are used for allocation before all bounds pass.
 * Return the final acknowledgement to its owner, to send after releasing KV.
 */
internal class LayerFrames(private val plan:LayerPlan) {
    private val header=ByteArray(16)
    private val view=ByteBuffer.wrap(header).order(ByteOrder.LITTLE_ENDIAN)
    private val oneRow=ByteArray(plan.width*4)
    private val none=ByteArray(0)
    private var incoming=none
    private var decoding=false
    private var processed=0
    fun run(input:InputStream,checkLive:()->Unit,write:(ByteArray)->Unit,
            step:(Int,Int,ByteArray,ByteArray)->Unit):ByteArray {
        val stream=DataInputStream(input)
        while(true) {
            checkLive()
            stream.readFully(header)
            checkLive()
            val op=view.getInt(4)
            val pos=view.getInt(8)
            val n=view.getInt(12)
            if(view.getInt(0)!=0x31304c53 || pos!=processed || op !in 0..2)
                invalid("分层批次标识或位置错误。")
            if(op==2) {
                if(n!=0 || !decoding) invalid("分层结束位置无效。")
                return header
            }
            if(n !in 1..16 || pos>plan.context-n || (decoding && (op!=1 || n!=1)))
                invalid("分层批次越界。")
            val bytes=plan.width*n*4
            if(incoming.size!=bytes) incoming=ByteArray(bytes)
            stream.readFully(incoming)
            checkLive()
            val reply=if(op==1) oneRow else none
            step(pos,n,incoming,reply)
            checkLive()
            processed+=n
            decoding=op==1
            write(header)
            if(decoding) write(reply)
        }
    }
}
