package io.stellalink.app

import android.os.SystemClock
import kotlinx.coroutines.delay

import androidx.compose.foundation.*
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalFocusManager
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp

@Composable internal fun ChatScreen(state:Screen,studio:Studio,pick:()->Unit,models:()->Unit,browse:()->Unit,settings:()->Unit) {
    val loaded=state.loaded
    val hasChat=state.chat.turns.isNotEmpty()
    Column(Modifier.fillMaxSize()) {
        if(loaded!=null || hasChat) {
            Row(Modifier.padding(horizontal=16.dp).fillMaxWidth().clip(RoundedCornerShape(14.dp))
                .background(palette.surfaceVariant).clickable(onClick=models)
                .padding(horizontal=14.dp,vertical=11.dp),verticalAlignment=Alignment.CenterVertically,
                horizontalArrangement=Arrangement.spacedBy(9.dp)) {
                Dot(if(loaded!=null) palette.secondary else palette.onSurfaceVariant)
                Text(loaded?.title?:"选择模型",Modifier.weight(1f),color=palette.onSurface,fontSize=14.sp,
                    fontWeight=FontWeight.Medium,maxLines=1,overflow=TextOverflow.Ellipsis)
                if(loaded!=null) Text(if(loaded.deep) "实验 · 离线" else if(loaded.moe) "MoE · 按需读取" else "本地运行",color=palette.onSurfaceVariant,fontSize=12.sp)
                Symbol(Mark.Down,palette.onSurfaceVariant,16.dp)
            }
        }
        Box(Modifier.weight(1f).fillMaxWidth()) {
            when {
                hasChat -> Transcript(state)
                state.busy && !state.streaming -> Waiting(state)
                loaded==null -> Start(state,pick,models,browse){studio.load(it)}
                else -> Prompts(studio,loaded)
            }
        }
        if(state.stage==Stage.LAN) {
            Row(Modifier.fillMaxWidth().padding(horizontal=20.dp,vertical=4.dp),
                verticalAlignment=Alignment.CenterVertically,horizontalArrangement=Arrangement.spacedBy(9.dp)) {
                Dot(palette.secondary)
                Hint(when {
                    state.stopping -> "正在停止局域网请求…"
                    state.layerStatus.isNotEmpty() -> state.layerStatus
                    state.generated>0 -> "局域网推理  ·  已生成 "+state.generated+" token"
                    state.prompt>0 -> "局域网推理  ·  处理输入 "+state.processed+" / "+state.prompt
                    else -> "局域网设备正在使用模型"
                },Modifier.weight(1f))
            }
        }
        else if(state.streaming && loaded?.deep==true) DeepProgress(state)
        else if(state.streaming) {
            Row(Modifier.padding(horizontal=24.dp,vertical=5.dp).fillMaxWidth(),
                verticalAlignment=Alignment.CenterVertically,horizontalArrangement=Arrangement.spacedBy(8.dp)) {
                CircularProgressIndicator(Modifier.size(14.dp),strokeWidth=2.dp)
                Hint(when {
                    state.stopping -> "正在停止"
                    state.stage==Stage.INPUT -> if(state.prompt>0) "处理输入  ${state.processed} / ${state.prompt} token" else "正在分词"
                    state.speed>0 -> "已生成 ${state.generated} token  ·  ${generationRate(state.speed)}"
                    else -> "正在生成"
                })
            }
        }
        if(loaded!=null) Composer(state,studio,settings)
        else if(hasChat && !state.busy) StarButton("选择模型继续",Modifier.padding(16.dp).fillMaxWidth(),onClick=models)
    }
}

@Composable private fun Waiting(state:Screen) {
    Column(Modifier.fillMaxSize(),verticalArrangement=Arrangement.spacedBy(16.dp,Alignment.CenterVertically),
        horizontalAlignment=Alignment.CenterHorizontally) {
        CircularProgressIndicator(Modifier.size(32.dp),strokeWidth=3.dp)
        Hint(when(state.stage){
            Stage.LAN->"手机正在为其他设备生成回答"
            Stage.IMAGE->"正在生成图片"
            Stage.CHECKING->"正在读取模型信息"
            Stage.OPENING->"正在加载 ${state.loading?.title.orEmpty()}"
            else->"正在释放模型"
        })
    }
}

@Composable private fun DeepProgress(state:Screen) {
    val start=state.generationStart
    var seconds by remember(start) { mutableLongStateOf(0) }
    LaunchedEffect(start) {
        if(start>0) while(true) {
            seconds=(SystemClock.elapsedRealtime()-start)/1000
            delay(1000)
        }
    }
    val stage=when {
        state.stopping -> "正在停止"
        state.prompt==0 -> "正在分词"
        state.generated==0 -> "已读 ${state.processed} / ${state.prompt} token"
        else -> "已生成 ${state.generated} token"
    }
    Column(Modifier.padding(horizontal=22.dp,vertical=8.dp),verticalArrangement=Arrangement.spacedBy(6.dp)) {
        Row(Modifier.fillMaxWidth(),verticalAlignment=Alignment.CenterVertically,
            horizontalArrangement=Arrangement.spacedBy(8.dp)) {
            Hint(stage,Modifier.weight(1f))
            Hint(if(state.speed>0) generationRate(state.speed) else "已用 $seconds 秒")
        }
        Row(Modifier.fillMaxWidth(),verticalAlignment=Alignment.CenterVertically,
            horizontalArrangement=Arrangement.spacedBy(12.dp)) {
            if(state.layer>0) {
                LinearProgressIndicator(progress={state.layer/40f},modifier=Modifier.weight(1f))
                Hint("第 ${state.layer} / 40 层")
            } else LinearProgressIndicator(modifier=Modifier.fillMaxWidth())
        }
    }
}

@Composable private fun Start(state:Screen,pick:()->Unit,models:()->Unit,browse:()->Unit,load:(Model)->Unit) {
    val recent=state.catalog.find{it.uri==state.history.firstOrNull()?.model} ?:
        state.catalog.firstOrNull{it.file.contains("3-4B",true)} ?: state.catalog.firstOrNull()
    Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(horizontal=30.dp,vertical=24.dp),
        horizontalAlignment=Alignment.CenterHorizontally,verticalArrangement=Arrangement.Center) {
        Text(if(recent==null)"在手机上开始对话" else "今天想聊点什么？",
            fontSize=26.sp,letterSpacing=(-0.6).sp,color=palette.onSurface,
            textAlign=TextAlign.Center,fontWeight=FontWeight.SemiBold)
        Spacer(Modifier.height(12.dp))
        Text(if(recent==null)"选择本地 GGUF 模型，离线生成回复。\n支持 Qwen、Llama、Gemma、Phi 等文本模型。"
             else "模型和对话都保存在这台设备上。",
            fontSize=14.sp,color=palette.onSurfaceVariant,lineHeight=23.sp,textAlign=TextAlign.Center)
        Spacer(Modifier.height(26.dp))
        if(recent==null) {
            StarButton("搜索下载模型",Modifier.widthIn(max=300.dp).fillMaxWidth(),icon=Mark.Search,onClick=browse)
            Spacer(Modifier.height(10.dp))
            TextButton(onClick=pick) {Text("导入本地模型")}
        } else {
            StarButton("加载 ${recent.title}",Modifier.widthIn(max=300.dp).fillMaxWidth(),onClick={load(recent)})
            Spacer(Modifier.height(10.dp))
            Row(horizontalArrangement=Arrangement.spacedBy(10.dp)) {
                TextButton(onClick=models) {Text("选择其他模型");Symbol(Mark.Right,palette.primary,16.dp)}
                TextButton(onClick=browse) {Text("搜索下载");Symbol(Mark.Search,palette.primary,16.dp)}
            }
        }
    }
}

@Composable private fun Prompts(studio:Studio,model:Model) {
    Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(horizontal=20.dp,vertical=20.dp),
        verticalArrangement=Arrangement.spacedBy(10.dp,Alignment.CenterVertically)) {
        Text("今天想聊点什么？",fontWeight=FontWeight.SemiBold,fontSize=24.sp,
            color=palette.onSurface,letterSpacing=(-.5).sp)
        Row(verticalAlignment=Alignment.CenterVertically,horizontalArrangement=Arrangement.spacedBy(5.dp)) {
            Symbol(Mark.Lock,palette.onSurfaceVariant,15.dp)
            Hint(if(model.deep) "离线文本实验，长上下文生成较慢"
                else if(model.moe) "离线生成，大模型首字需要多等几秒" else "仅在这台设备上生成")
        }
        Spacer(Modifier.height(4.dp))
        val prompts=if(model.deep) listOf(
            Mark.Explain to "中国的首都是哪里？",
            Mark.Write to "用一句话介绍月球。",
            Mark.Code to "用英文说早上好。"
        ) else listOf(
            Mark.Explain to "为什么在月球上看不到蓝天？",
            Mark.Write to "写一段关于星际旅行的故事",
            Mark.Code to "用 Python 实现二分查找"
        )
        for((mark,text) in prompts) {
            Row(Modifier.fillMaxWidth().clip(RoundedCornerShape(15.dp)).background(palette.surface)
                .border(1.dp,palette.outlineVariant,RoundedCornerShape(15.dp))
                .clickable { studio.draft(text) }.padding(horizontal=15.dp,vertical=14.dp),
                verticalAlignment=Alignment.CenterVertically,horizontalArrangement=Arrangement.spacedBy(12.dp)) {
                Symbol(mark,palette.primary,19.dp)
                Text(text,Modifier.weight(1f),fontSize=14.sp,color=palette.onSurface)
                Symbol(Mark.Right,palette.onSurfaceVariant,15.dp)
            }
        }
    }
}

@Composable private fun Composer(state:Screen,studio:Studio,settings:()->Unit) {
    val focus=LocalFocusManager.current
    val shape=RoundedCornerShape(24.dp)
    val generating=state.streaming || state.stage==Stage.LAN
    val enabled=generating && !state.stopping || (!state.busy && state.draft.isNotBlank())
    Row(Modifier.padding(horizontal=14.dp,vertical=10.dp).fillMaxWidth().clip(shape).background(palette.surface)
        .border(1.dp,palette.outlineVariant,shape).padding(start=1.dp,top=6.dp,bottom=6.dp,end=6.dp),
        verticalAlignment=Alignment.CenterVertically) {
        Tool(Mark.Tune,"调整生成参数",!state.busy,if(state.loaded?.let{state.effective(it).thinking}==true) palette.primary else palette.onSurfaceVariant,settings)
        BasicTextField(value=state.draft,onValueChange=studio::draft,modifier=Modifier.weight(1f).padding(vertical=8.dp),
            maxLines=5,enabled=!state.busy,cursorBrush=SolidColor(palette.primary),
            textStyle=TextStyle(fontSize=16.sp,lineHeight=24.sp,color=palette.onSurface),
            decorationBox={ inner ->
                Box {
                    if(state.draft.isEmpty()) Text(when {
                        state.stage==Stage.LAN->"局域网请求中…"
                        state.streaming->"正在生成…"
                        state.loaded?.let{state.effective(it).thinking}==true->"输入消息 · 思考模式"
                        else->"输入消息"
                    },fontSize=16.sp,lineHeight=24.sp,color=palette.onSurfaceVariant)
                    inner()
                }
            })
        Spacer(Modifier.width(6.dp))
        StarButton(if(state.stage==Stage.LAN) "停止局域网生成" else if(state.streaming) "停止生成" else "发送",enabled=enabled,compact=true,
            icon=if(generating) Mark.Stop else Mark.Send) {
            if(generating) studio.stop() else {focus.clearFocus();studio.send()}
        }
    }
}

@Composable private fun Transcript(state:Screen) {
    val chat=state.chat
    key(chat.id) {
        val scroll=rememberLazyListState()
        var follow by remember {mutableStateOf(true)}
        LaunchedEffect(scroll) {
            snapshotFlow {scroll.isScrollInProgress to scroll.canScrollForward}.collect { (moving,more)->
                if(moving || !more) follow=!more
            }
        }
        LaunchedEffect(chat.turns.size) {follow=true;scroll.scrollToItem(chat.turns.lastIndex,Int.MAX_VALUE/4)}
        LaunchedEffect(chat.turns.last(),follow) {
            if(follow && !scroll.isScrollInProgress) scroll.scrollToItem(chat.turns.lastIndex,Int.MAX_VALUE/4)
        }
        LazyColumn(state=scroll,modifier=Modifier.fillMaxSize(),contentPadding=PaddingValues(18.dp),
            verticalArrangement=Arrangement.spacedBy(16.dp)) {
            itemsIndexed(chat.turns){index,turn ->
                if(turn.user) {
                    Row(Modifier.fillMaxWidth().padding(start=32.dp),horizontalArrangement=Arrangement.End) {
                        val bubble=Modifier.background(palette.primaryContainer,RoundedCornerShape(18.dp,18.dp,4.dp,18.dp))
                            .padding(horizontal=16.dp,vertical=11.dp)
                        if(needsReader(turn.text)) LongMessage(turn.text,false,bubble)
                        else SelectionContainer {
                            Text(turn.text,bubble,fontSize=16.sp,lineHeight=25.sp,color=palette.onSurface)
                        }
                    }
                } else {
                    val active=index==chat.turns.lastIndex && state.streaming
                    Answer(turn,active,if(active) state.generationStart else 0L)
                }
            }
        }
        if(!follow) Box(Modifier.fillMaxSize().padding(bottom=6.dp),contentAlignment=Alignment.BottomCenter) {
            FilledTonalIconButton(onClick={follow=true}){
                Symbol(Mark.Down,palette.primary,21.dp)
            }
        }
    }
}

private fun needsReader(text:String)=text.length>4096 || text.count{it=='\n'}>160

// Page long messages without changing the prompt or splitting a surrogate pair.
internal fun readerCuts(text:String):IntArray {
    val cuts=mutableListOf(0)
    var first=0
    while(first<text.length) {
        var end=first
        var lines=0
        while(end<text.length && end-first<1400 && lines<96) {
            if(text[end++]=='\n') lines++
        }
        if(end<text.length && end>first+1 && text[end-1].isHighSurrogate() && text[end].isLowSurrogate()) --end
        cuts.add(end)
        first=end
    }
    return cuts.toIntArray()
}
@Composable private fun LongMessage(text:String,live:Boolean,modifier:Modifier=Modifier) {
    var reading by remember {mutableStateOf<String?>(null)}
    val preview=remember(text,live) {
        val head=text.take(260).trimEnd {it.isHighSurrogate()}
        val tail=text.takeLast(260).trimStart {it.isLowSurrogate()}
        if(live) "…"+tail else if(text.length>520) head+"\n…\n"+tail else text
    }
    Column(modifier) {
        SelectionContainer {Text(preview,fontSize=16.sp,lineHeight=25.sp,color=palette.onSurface,maxLines=16,
            overflow=TextOverflow.Ellipsis)}
        TextButton(onClick={reading=text}) {Text(if(live) "查看当前文本" else "查看全文")}
    }
    reading?.let { snapshot ->
        val cuts=remember(snapshot){readerCuts(snapshot)}
        Sheet("完整文本",{reading=null}) {
            LazyColumn(Modifier.fillMaxWidth().weight(1f,fill=false)) {
                items(cuts.size-1) { index ->
                    SelectionContainer {
                        Text(snapshot.substring(cuts[index],cuts[index+1]),color=palette.onSurface,
                            fontSize=16.sp,lineHeight=25.sp)
                    }
                }
            }
        }
    }
}

@Composable private fun Answer(turn:Turn,live:Boolean,generation:Long) {
    val context=LocalContext.current
    // A null choice follows the live default; an explicit choice survives every
    // streamed token. A new generation or the finished/history view starts fresh.
    var thoughtChoice by rememberSaveable(generation) {mutableStateOf<Boolean?>(null)}
    Column(Modifier.fillMaxWidth()) {
        val parts=remember(turn,live){turn.replyParts(live)}
        val inner=parts.thought
        if(inner!=null && turn.text.isNotBlank()) {
            val expanded=parts.thoughtExpanded(live,thoughtChoice)
            val label=when {
                !parts.complete && live -> "正在思考"
                !parts.complete -> "未完成的思考"
                else -> "思考过程"
            }
            TextButton(onClick={thoughtChoice=!expanded}) {
                Text("$label · ${parts.thoughtCharacters} 字符 · ${if(expanded) "收起" else "展开"}")
                Symbol(if(expanded) Mark.Down else Mark.Right,palette.primary,16.dp)
            }
            if(expanded && inner.isNotEmpty()) {
                if(needsReader(inner)) LongMessage(inner,live && !parts.complete)
                else SelectionContainer {Hint(inner,Modifier.padding(bottom=10.dp))}
            }
        }
        val body=parts.body
        if(needsReader(body)) LongMessage(body,live)
        else if(body.isNotEmpty()) SelectionContainer {
            MessageBody(body,live)
        }
        if(!live) Row(Modifier.fillMaxWidth(),verticalAlignment=Alignment.CenterVertically) {
            Hint(turn.note,Modifier.weight(1f))
            if(body.isNotBlank()) Tool(Mark.Copy,"复制回答",tint=palette.onSurfaceVariant) {context.copyPlain(body)}
        }
    }
}
