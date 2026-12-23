package io.stellalink.app

import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import androidx.compose.foundation.background
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Text
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.*
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp

// A small offline renderer. No WebView, HTML processing, link previews or remote images.
internal data class Segment(val text:String,val language:String?=null)

internal fun segments(raw:String):List<Segment> = buildList {
    var code:String?=null
    val lines=StringBuilder()
    fun flush() {
        val s=lines.toString().trimEnd('\n')
        if(s.isNotEmpty()) add(Segment(s,code))
        lines.clear()
    }
    for(line in raw.lineSequence()) {
        val start=line.trimStart()
        if(start.startsWith("```")) {
            flush()
            code=if(code==null) start.drop(3).trim().take(36) else null
        } else {
            if(lines.isNotEmpty() || line.isNotBlank()) lines.append(line).append('\n')
        }
    }
    flush()
}

private val heading=Regex("^#{1,6} +")
private val bullet=Regex("^(\\s*)[-*] +")
private const val tick='\u0060'

internal fun richText(raw:String,live:Boolean,accent:Color,tint:Color):AnnotatedString=buildAnnotatedString {
    val bold=SpanStyle(fontWeight=FontWeight.Bold)
    val mono=SpanStyle(fontFamily=FontFamily.Monospace,background=tint,color=accent,fontSize=15.sp)
    for((index,s) in raw.lineSequence().withIndex()) {
        if(index>0) append('\n')
        var line=s
        val prefix=heading.find(line)?.value
        if(prefix!=null) {
            line=line.drop(prefix.length)
            pushStyle(SpanStyle(fontSize=if(prefix.length<4) 20.sp else 18.sp,fontWeight=FontWeight.Bold))
        } else {
            val dot=bullet.find(line)
            if(dot!=null) line=dot.groupValues[1]+"•  "+line.drop(dot.value.length)
        }
        var i=0
        while(i<line.length) {
            val mark=when {
                line[i]==tick -> tick.toString()
                line.startsWith("**",i) -> "**"
                else -> null
            }
            if(mark==null) { append(line[i++]); continue }
            val stop=line.indexOf(mark,i+mark.length)
            if(stop<0 && !live) { append(mark); i+=mark.length; continue }
            val end=if(stop>=0) stop else line.length
            withStyle(if(mark.length==2) bold else mono) { append(line,i+mark.length,end) }
            i=end+mark.length
        }
        if(prefix!=null) pop()
    }
}

internal fun Context.copyPlain(text:String) {
    runCatching {
        getSystemService(ClipboardManager::class.java).setPrimaryClip(ClipData.newPlainText("StellaLink",text))
    }.onFailure {
        android.widget.Toast.makeText(this,"无法复制完整文本，请打开全文后分段选择",android.widget.Toast.LENGTH_SHORT).show()
    }
}

@Composable internal fun MessageBody(text:String,live:Boolean) {
    val parts=remember(text){segments(text)}
    val c=palette
    val context=LocalContext.current
    Column(Modifier.fillMaxWidth(),verticalArrangement=Arrangement.spacedBy(12.dp)) {
        for(part in parts) {
            if(part.language==null) {
                val content=remember(part,live,c){richText(part.text,live,c.primary,c.primaryContainer)}
                Text(content,color=c.onSurface,fontSize=16.sp,lineHeight=27.sp)
            } else {
                Column(Modifier.fillMaxWidth().clip(RoundedCornerShape(15.dp)).background(c.surfaceVariant)) {
                    Row(Modifier.padding(horizontal=12.dp),verticalAlignment=Alignment.CenterVertically) {
                        Hint(part.language.ifBlank{"代码"},Modifier.weight(1f))
                        Tool(Mark.Copy,"复制代码",tint=c.onSurfaceVariant) {context.copyPlain(part.text)}
                    }
                    Text(part.text,Modifier.horizontalScroll(rememberScrollState()).padding(14.dp,0.dp,14.dp,14.dp),
                        fontFamily=FontFamily.Monospace,fontSize=14.sp,lineHeight=22.sp,color=c.onSurface)
                }
            }
        }
    }
}
