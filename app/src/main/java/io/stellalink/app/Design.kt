package io.stellalink.app

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.*
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.scale
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp

private val night = darkColorScheme(
    background = Color(0xff101119), surface = Color(0xff191b26),
    surfaceVariant = Color(0xff232533), outlineVariant = Color(0xff303240),
    onBackground = Color(0xfff2f2fa), onSurface = Color(0xfff2f2fa),
    onSurfaceVariant = Color(0xffaaadc1), primary = Color(0xffbcb6ff),
    primaryContainer = Color(0xff302e51), secondary = Color(0xff7ce0ba),
    onPrimary = Color(0xff1a1839), error = Color(0xffff989e)
)
private val day = lightColorScheme(
    background = Color(0xfff8f9fd), surface = Color.White,
    surfaceVariant = Color(0xffeff0f7), outlineVariant = Color(0xffe3e5ee),
    onBackground = Color(0xff16192c), onSurface = Color(0xff16192c),
    onSurfaceVariant = Color(0xff64697e), primary = Color(0xff5348c8),
    primaryContainer = Color(0xffebe9ff), secondary = Color(0xff13785a),
    onPrimary = Color.White, error = Color(0xffb92e45)
)
internal val palette: ColorScheme @Composable get() = MaterialTheme.colorScheme

@Composable internal fun StellaTheme(content: @Composable () -> Unit) {
    MaterialTheme(colorScheme=if(isSystemInDarkTheme()) night else day, content=content)
}

internal enum class Mark {
    Chat, Library, Device, History, New, Right, Down, Tune, Delete, Plus, Upload, Send, Stop,
    Copy, Refresh, X, Write, Code, Explain, Lock, Check, Bolt, Back, Search, Download, Picture
}

@Composable internal fun Symbol(mark:Mark, color:Color=palette.onSurface, width:Dp=22.dp) {
    Canvas(Modifier.size(width)) {
        val style=Stroke(1.75f, cap=StrokeCap.Round, join=StrokeJoin.Round)
        fun l(x:Float,y:Float,x2:Float,y2:Float) =
            drawLine(color,Offset(x,y),Offset(x2,y2),1.75f, StrokeCap.Round)
        fun line(vararg c:Int) {
            val p=Path().apply {
                moveTo(c[0].toFloat(),c[1].toFloat())
                for(i in 2 until c.size step 2) lineTo(c[i].toFloat(),c[i+1].toFloat())
            }
            drawPath(p,color,style=style)
        }
        fun rect(x:Float,y:Float,w:Float,h:Float,r:Float=2f) =
            drawRoundRect(color,Offset(x,y),Size(w,h),CornerRadius(r,r), style=style)
        fun ring(x:Float,y:Float,r:Float) = drawCircle(color,r,Offset(x,y),style=style)
        scale(size.width/24f,pivot=Offset.Zero) {
            when(mark) {
                Mark.Picture -> {
                    rect(2f,3f,20f,18f,4f)
                    ring(8f,9f,1.8f)
                    line(3,17,8,13,12,17,17,11,22,16)
                }
                Mark.Chat -> {
                    val bubble=Path().apply {
                        moveTo(7f,19f); lineTo(4f,21f); lineTo(4f,16f)
                        quadraticTo(2f,14f,2f,11f)
                        cubicTo(2f,0f,22f,0f,22f,11f)
                        quadraticTo(22f,21f,7f,19f)
                        close()
                    }
                    drawPath(bubble,color,style=style)
                    l(8f,10f,16f,10f); l(8f,14f,13f,14f)
                }
                Mark.Library -> {
                    rect(3f,3.5f,18f,6.5f);rect(3f,14f,18f,6.5f)
                    drawCircle(color,1f,Offset(7f,6.75f));drawCircle(color,1f,Offset(7f,17.25f))
                }
                Mark.Device -> {
                    rect(5f,5f,14f,14f,3f);rect(9f,9f,6f,6f,1.2f)
                    for (i in listOf(9f,15f)) {
                        l(i,2f,i,5f);l(i,19f,i,22f);l(2f,i,5f,i);l(19f,i,22f,i)
                    }
                }
                Mark.History -> {
                    drawArc(color,212f,305f,false,Offset(3f,3f),Size(18f,18f),style=style)
                    line(3,3,3,8,8,8); line(12,7,12,12,15,14)
                }
                Mark.New -> {
                    line(11,4,5,4,3,6,3,19,5,21,18,21,20,19,20,13)
                    line(9,12,18,3,21,6,12,15,8,16,9,12)
                }
                Mark.Right -> line(9,5,16,12,9,19)
                Mark.Back -> line(15,5,8,12,15,19)
                Mark.Search -> {ring(10f,10f,6.8f);line(15,15,21,21)}
                Mark.Download -> {
                    line(6,10,12,16,18,10);line(12,3,12,16);line(4,16,4,20,20,20,20,16)
                }
                Mark.Down -> line(6,9,12,15,18,9)
                Mark.Tune -> {
                    line(3,7,6,7);ring(9f,7f,2.5f);line(12,7,21,7)
                    line(3,17,12,17);ring(15f,17f,2.5f);line(18,17,21,17)
                }
                Mark.Delete -> {
                    line(3,6,21,6);line(9,5,10,3,14,3,15,5)
                    line(5,6,6,19,8,21,16,21,18,19,19,6)
                    line(10,10,10,17);line(14,10,14,17)
                }
                Mark.Plus -> {line(5,12,19,12);line(12,5,12,19)}
                Mark.Upload -> {
                    line(6,10,12,4,18,10);line(12,4,12,15);line(4,15,4,19,5,20,19,20,20,19,20,15)
                }
                Mark.Send -> {line(5,11,12,4,19,11);line(12,4,12,20)}
                Mark.Stop -> drawRoundRect(color,Offset(5f,5f),Size(14f,14f),CornerRadius(3f,3f))
                Mark.Copy -> {rect(8f,8f,13f,13f);line(15,5,15,4,14,3,4,3,3,4,3,14,4,15,5,15)}
                Mark.Refresh -> {
                    drawArc(color,-38f,298f,false,Offset(3f,3f),Size(18f,18f),style=style)
                    line(14,7,20,7,20,1)
                }
                Mark.X -> {line(6,6,18,18);line(18,6,6,18)}
                Mark.Write -> {line(4,15,16,3,21,8,9,20,3,21,4,15);line(13,6,18,11)}
                Mark.Code -> {line(7,7,2,12,7,17);line(17,7,22,12,17,17);line(14,4,10,20)}
                Mark.Explain -> {ring(12f,10f,7f);line(9,17,9,18,15,18,15,17);line(10,21,14,21);line(12,17,12,12)}
                Mark.Lock -> {
                    rect(5f,10f,14f,11f,2.5f)
                    drawArc(color,180f,180f,false,Offset(8f,3f),Size(8f,14f),style=style)
                    line(12,14,12,16)
                }
                Mark.Check -> line(4,12,10,18,20,6)
                Mark.Bolt -> line(13,2,4,14,11,14,10,22,20,9,13,9,13,2)
            }
        }
    }
}

@Composable internal fun Tool(mark:Mark,label:String,enabled:Boolean=true,
                              tint:Color=palette.onSurface,onClick:()->Unit) {
    IconButton(onClick=onClick,enabled=enabled,
        modifier=Modifier.semantics { contentDescription=label }) {
        Symbol(mark, if(enabled) tint else tint.copy(alpha=0.35f))
    }
}

// The only decorative artwork in the interface is confined to action buttons.
@Composable internal fun StarButton(label:String, modifier:Modifier=Modifier, enabled:Boolean=true,
                                    icon:Mark?=null, compact:Boolean=false, onClick:()->Unit) {
    val shape=if(compact) CircleShape else RoundedCornerShape(16.dp)
    val base=if(enabled) listOf(Color(0xff5444cd),Color(0xff6652df),Color(0xff4264d5))
        else listOf(palette.surfaceVariant,palette.surfaceVariant)
    val ink=if(enabled) Color.White else palette.onSurfaceVariant
    Box(modifier.then(if(compact) Modifier.size(46.dp) else Modifier.heightIn(min=50.dp))
        .clip(shape).background(Brush.linearGradient(base)).clickable(enabled, role=Role.Button,onClick=onClick)
        .then(if(compact) Modifier.semantics {contentDescription=label} else Modifier),
        contentAlignment=Alignment.Center) {
        if(enabled) Canvas(Modifier.matchParentSize()) {
            val w=size.width;val h=size.height
            fun star(x:Float,y:Float,r:Float,c:Color) {
                val a=x*w;val b=y*h;val t=r.dp.toPx()
                val p=Path().apply {
                    moveTo(a,b-t);quadraticTo(a+0.14f*t,b-0.08f*t,a+t,b)
                    quadraticTo(a+0.12f*t,b+0.1f*t,a,b+t)
                    quadraticTo(a-0.12f*t,b+0.1f*t,a-t,b)
                    quadraticTo(a-0.12f*t,b-0.1f*t,a,b-t);close()
                }
                drawPath(p,c)
            }
            if(!compact) {
                drawArc(Color.White.copy(alpha=0.25f),198f,128f,false,Offset(-w*.08f,h*.4f),
                    Size(w*.42f,h*1.6f),style=Stroke(0.8.dp.toPx()))
                drawArc(Color.White.copy(alpha=0.25f),25f,150f,false,Offset(w*.7f,-h*.95f),
                    Size(w*.38f,h*1.6f),style=Stroke(0.8.dp.toPx()))
                star(.115f,.40f,4.7f,Color(0xffffe29b));star(.87f,.64f,5.3f,Color.White)
                for(i in 0..13) {
                    val x=(i*11%177+15)/1000f
                    val y=(i*37%89+6)/100f
                    drawCircle(Color.White.copy(alpha=.65f),(if(i%3==0) .95f else .55f).dp.toPx(),
                        Offset((if(i%2==0)x else 1-x)*w,y*h))
                }
            } else {
                star(.77f,.28f,3.4f,Color(0xffffe4a5));star(.24f,.66f,2.1f,Color.White)
            }
        }
        Row(verticalAlignment=Alignment.CenterVertically, horizontalArrangement=Arrangement.spacedBy(8.dp),
            modifier=if(compact) Modifier else Modifier.padding(horizontal=24.dp,vertical=11.dp)) {
            icon?.let {Symbol(it,ink,if(compact) 23.dp else 19.dp)}
            if(!compact) Text(label,fontSize=15.sp,fontWeight=FontWeight.SemiBold,color=ink,
                maxLines=1,overflow=TextOverflow.Ellipsis)
        }
    }
}

@Composable internal fun Panel(modifier:Modifier=Modifier,content:@Composable ColumnScope.()->Unit) {
    val shape=RoundedCornerShape(20.dp)
    Column(modifier.fillMaxWidth().clip(shape).background(palette.surface)
        .border(1.dp,palette.outlineVariant,shape).padding(18.dp),
        verticalArrangement=Arrangement.spacedBy(12.dp),content=content)
}

@Composable internal fun Hint(text:String,modifier:Modifier=Modifier,color:Color=palette.onSurfaceVariant) {
    Text(text,modifier,color=color,fontSize=13.sp,lineHeight=20.sp)
}

@Composable internal fun Heading(text:String,modifier:Modifier=Modifier) {
    Text(text,modifier,color=palette.onSurface,fontSize=17.sp,lineHeight=23.sp,fontWeight=FontWeight.SemiBold)
}

@Composable internal fun Dot(color:Color) {
    Box(Modifier.size(7.dp).background(color,CircleShape))
}
