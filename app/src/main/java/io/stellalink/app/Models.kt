package io.stellalink.app

import android.Manifest
import android.content.pm.PackageManager
import android.os.Build
import android.net.ConnectivityManager
import android.net.NetworkCapabilities
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts

import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.platform.LocalFocusManager
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalUriHandler
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.selected
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import kotlinx.coroutines.launch
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.text.NumberFormat
import java.util.Locale

@Composable internal fun Models(state:Screen,studio:Studio,discover:Discover,pick:()->Unit) {
    val task by Transfers.status.collectAsStateWithLifecycle()
    val focus=LocalFocusManager.current
    val modelList=rememberLazyListState()
    val filesList=rememberLazyListState()
    val results by discover.state.collectAsStateWithLifecycle()
    val inRepo=results.repo!=null
    val currentList=if(inRepo) filesList else modelList
    val scope=rememberCoroutineScope()
    LaunchedEffect(results.submitted,results.hub,results.latest,results.gguf,results.images) {modelList.scrollToItem(0)}
    LaunchedEffect(results.repo,results.filter) {filesList.scrollToItem(0)}
    LaunchedEffect(task?.id) { if(task!=null) currentList.scrollToItem(0) }
    var pending by remember {mutableStateOf<ChoiceFile?>(null)}
    Column(Modifier.fillMaxSize()) {
        Row(Modifier.fillMaxWidth().padding(horizontal=16.dp,vertical=6.dp)
            .clip(RoundedCornerShape(15.dp)).background(palette.surfaceVariant).padding(4.dp)) {
            for(online in listOf(false,true)) {
                val chosen=online==state.browsing
                val color=if(chosen) palette.primary else palette.onSurfaceVariant
                Row(Modifier.weight(1f).heightIn(min=42.dp).clip(RoundedCornerShape(12.dp))
                    .then(if(chosen) Modifier.background(palette.surface) else Modifier)
                    .semantics {selected=chosen}.clickable(role=Role.Tab) {
                        focus.clearFocus()
                        if(online && chosen) scope.launch {currentList.animateScrollToItem(0)}
                        studio.catalog(online)
                    },horizontalArrangement=Arrangement.spacedBy(7.dp,Alignment.CenterHorizontally),
                    verticalAlignment=Alignment.CenterVertically) {
                    Symbol(if(online) Mark.Search else Mark.Library,color,17.dp)
                    Text(if(online) "搜索下载" else "本地模型",fontSize=14.sp,color=color,
                        fontWeight=if(chosen) FontWeight.SemiBold else FontWeight.Normal)
                    if(online && task!=null) Dot(if(task?.phase==Phase.ERROR) palette.error else palette.secondary)
                }
            }
        }
        if(!state.browsing) {
            Catalog(state,studio,pick)
            return@Column
        }
        val s=results
        val repo=s.repo
        val transfer=task
        val choices=remember(s.files,s.filter) {
            if(s.filter.isBlank()) s.files else s.files.filter{it.path.contains(s.filter.trim(),true)}
        }
        val busy=transfer!=null && (transfer.phase!=Phase.READY || transfer.detail.isBlank())
        LazyColumn(modifier=Modifier.fillMaxSize(),state=currentList,
            contentPadding=PaddingValues(start=16.dp,end=16.dp,top=6.dp,bottom=24.dp),
            verticalArrangement=Arrangement.spacedBy(10.dp)) {
            if(transfer!=null) item(key="transfer") {TaskPanel(transfer,studio)}
            if(repo==null) {
                item(key="find") {SearchBox(s,discover)}
                if(s.submitted.isBlank() && s.error==null && !s.working) item {
                    Panel {
                        Heading("搜索公开仓库")
                        Hint(if(s.images) "输入模型名或粘贴公开仓库链接。支持 GGUF 和完整的 SafeTensors。分组件模型需分别下载主模型、编码器和 VAE。"
                            else "输入模型名、作者/仓库名，或粘贴公开仓库链接。选择仓库后，可以按文件名或量化版本筛选 GGUF。")
                        HorizontalDivider(color=palette.outlineVariant)
                        Hint("搜索词将发送给所选平台。对话内容始终留在手机上。")
                    }
                }
                if(s.items.isNotEmpty()) {
                    item {Hint(s.hub.label+"  ·  已显示 "+s.items.size+" 个仓库"+
                        (s.total?.let{"  /  平台匹配 $it 个"}.orEmpty()),Modifier.padding(horizontal=4.dp))}
                    items(s.items,key={"repo/"+it.id}) { result ->
                        RepoRow(result) {focus.clearFocus();discover.open(result)}
                    }
                } else if(!s.working && s.submitted.isNotBlank() && s.error==null) item {
                    Panel {
                        Heading("没有找到公开仓库")
                        Hint(if(s.gguf) "试试关闭 GGUF 筛选，或换一个关键词。" else "试试缩短关键词或切换搜索来源。")
                    }
                }
            } else {
                item(key="repoInfo") {
                    RepoHeader(s,repo,discover,studio)
                }
                if(!s.working && s.error==null && choices.isEmpty()) item {
                    Panel {
                        Heading(if(s.files.isEmpty()) "仓库没有可用文件" else "没有匹配的文件")
                        Hint(if(s.files.isNotEmpty()) "请更换文件名或量化类型的关键词。"
                            else if(s.images) "生图支持 GGUF 和完整的 SafeTensors 文件。"
                            else "对话支持 GGUF 格式。请返回选择其他仓库。")
                    }
                }
                items(choices,key={it.identity}) { file ->
                    val existing=state.catalog.any{it.file==file.name && (file.expected>1 || it.size==file.size)}
                    val same=transfer?.choice?.identity==file.identity
                    FileRow(file,existing,same,busy) {
                        focus.clearFocus()
                        pending=file
                    }
                }
            }
            if(s.working) item {
                Row(Modifier.fillMaxWidth().padding(horizontal=8.dp),verticalAlignment=Alignment.CenterVertically,
                    horizontalArrangement=Arrangement.spacedBy(12.dp)) {
                    CircularProgressIndicator(Modifier.size(20.dp),strokeWidth=2.dp)
                    Hint(if(repo==null) "正在搜索 ${s.hub.label}" else "正在读取仓库文件",Modifier.weight(1f))
                    TextButton(onClick=discover::cancel) {Text("取消")}
                }
            } else if(s.error!=null) item {
                Row(Modifier.fillMaxWidth().padding(horizontal=4.dp),verticalAlignment=Alignment.CenterVertically) {
                    Hint(s.error,Modifier.weight(1f),palette.error)
                    TextButton(onClick=discover::retry) {Text("重试")}
                }
            } else if(repo==null && s.next!=null) item {
                OutlinedButton({discover.search(more=true)},Modifier.fillMaxWidth()) {Text("加载更多仓库")}
            }
        }
    }
    pending?.let { file ->
        val duplicate=state.catalog.any{it.file==file.name && (file.expected>1 || it.size==file.size)}
        DownloadConfirmation(file,state.memory.storage,duplicate,{pending=null}) { wifi,connections ->
            pending=null
            studio.transfer { Transfers.enqueue(it,file,wifi,connections) }
        }
    }
}

@Composable private fun SearchBox(s:Results,d:Discover) {
    val focus=LocalFocusManager.current
    val send:()->Unit={focus.clearFocus();d.search()}
    Column(verticalArrangement=Arrangement.spacedBy(5.dp)) {
        Row(Modifier.fillMaxWidth(),verticalAlignment=Alignment.CenterVertically,
            horizontalArrangement=Arrangement.spacedBy(10.dp)) {
            OutlinedTextField(s.query,d::edit,Modifier.weight(1f),singleLine=true,
                placeholder={Text("模型名或仓库链接",maxLines=1,fontSize=15.sp)},
                trailingIcon=if(s.query.isNotEmpty()) {{ Tool(Mark.X,"清空搜索"){d.edit("")} }} else null,
                shape=RoundedCornerShape(16.dp),
                keyboardOptions=KeyboardOptions(imeAction=ImeAction.Search,autoCorrectEnabled=false),
                keyboardActions=KeyboardActions(onSearch={send()}))
            StarButton("搜索",enabled=s.query.isNotBlank() && !s.working,icon=Mark.Search,compact=true,onClick=send)
        }
        Row(Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()),
            horizontalArrangement=Arrangement.spacedBy(7.dp),verticalAlignment=Alignment.CenterVertically) {
            for(images in listOf(false,true)) FilterChip(selected=s.images==images,onClick={
                if(s.images!=images) {
                    d.imageMode(images)
                    if(s.submitted.isNotBlank()) d.search()
                }
            },label={Text(if(images)"生图" else "对话",fontSize=13.sp)})
            for(hub in Hub.entries) FilterChip(selected=s.hub==hub,onClick={
                if(hub!=s.hub) d.configure(hub=hub)
            },label={Text(hub.label,fontSize=13.sp)})
            FilterChip(selected=s.gguf,onClick={
                d.configure(gguf=!s.gguf)
                if(s.submitted.isNotBlank()) d.search()
            },label={Text("GGUF",fontSize=13.sp)},
                leadingIcon=if(s.gguf) {{Symbol(Mark.Check,palette.primary,15.dp)}} else null)
            TextButton({
                d.configure(latest=!s.latest)
                if(s.submitted.isNotBlank()) d.search()
            },contentPadding=PaddingValues(horizontal=5.dp)) {
                Text(if(s.latest) "最新更新" else "下载最多",fontSize=13.sp)
            }
        }
    }
}

private fun number(n:Long)=NumberFormat.getIntegerInstance(Locale.US).format(n)
@Composable private fun RepoRow(repo:Repo,open:()->Unit) {
    Row(Modifier.fillMaxWidth().clip(RoundedCornerShape(17.dp)).background(palette.surface)
        .clickable(role=Role.Button,onClick=open).padding(horizontal=16.dp,vertical=13.dp),
        verticalAlignment=Alignment.CenterVertically,horizontalArrangement=Arrangement.spacedBy(8.dp)) {
        Column(Modifier.weight(1f),verticalArrangement=Arrangement.spacedBy(5.dp)) {
            Text(repo.id.substringAfter('/'),color=palette.onSurface,fontSize=16.sp,lineHeight=22.sp,
                fontWeight=FontWeight.SemiBold,overflow=TextOverflow.Ellipsis,maxLines=2)
            Text(repo.id.substringBefore('/')+"  ·  "+number(repo.downloads)+" 次下载"+
                (if(repo.license.isBlank() || repo.license=="null") "" else "  ·  "+repo.license),
                color=palette.onSurfaceVariant,fontSize=13.sp,maxLines=2,overflow=TextOverflow.Ellipsis)
        }
        Symbol(Mark.Right,palette.onSurfaceVariant,20.dp)
    }
}

@Composable private fun RepoHeader(s:Results,repo:Repo,d:Discover,studio:Studio) {
    val browser=LocalUriHandler.current
    val focus=LocalFocusManager.current
    Column(verticalArrangement=Arrangement.spacedBy(8.dp)) {
        Row(verticalAlignment=Alignment.CenterVertically) {
            Tool(Mark.Back,"返回搜索结果") {focus.clearFocus();d.back()}
            Text(repo.id,Modifier.weight(1f),fontSize=16.sp,lineHeight=21.sp,color=palette.onSurface,
                fontWeight=FontWeight.SemiBold)
            Tool(Mark.Refresh,"刷新文件",!s.working) {d.open(repo)}
        }
        Row(verticalAlignment=Alignment.CenterVertically) {
            Hint(repo.hub.label+"  ·  "+s.files.size+(if(s.images)" 个生图文件" else " 个 GGUF 选项"),Modifier.weight(1f))
            TextButton(onClick={runCatching {browser.openUri(repo.web)}.onFailure{studio.message("无法打开仓库链接")}}) {
                Text("仓库主页")
                Symbol(Mark.Right,palette.primary,16.dp)
            }
        }
        if(s.files.isNotEmpty()) {
            OutlinedTextField(s.filter,d::filter,Modifier.fillMaxWidth(),singleLine=true,
                shape=RoundedCornerShape(16.dp),placeholder={Text("筛选量化版本或文件名",fontSize=15.sp)},
                leadingIcon={Symbol(Mark.Search,palette.onSurfaceVariant,20.dp)},
                trailingIcon=if(s.filter.isNotEmpty()) {{Tool(Mark.X,"清空筛选"){d.filter("")}}} else null,
                keyboardOptions=KeyboardOptions(imeAction=ImeAction.Done,autoCorrectEnabled=false),
                keyboardActions=KeyboardActions(onDone={focus.clearFocus()}))
            Hint("下载后会检查能否在本机运行。分片会自动合成一个文件。")
        }
    }
}

@Composable private fun FileRow(file:ChoiceFile,existing:Boolean,same:Boolean,busy:Boolean,select:()->Unit) {
    val available=file.complete && !busy
    Column(Modifier.fillMaxWidth().clip(RoundedCornerShape(17.dp)).background(palette.surface)
        .clickable(enabled=available,role=Role.Button,onClick=select).padding(start=16.dp,end=10.dp,top=13.dp,bottom=11.dp),
        verticalArrangement=Arrangement.spacedBy(6.dp)) {
        Text(file.path,Modifier.padding(end=6.dp),fontSize=14.sp,color=palette.onSurface,lineHeight=20.sp,
            fontWeight=FontWeight.Medium)
        Row(Modifier.fillMaxWidth(),verticalAlignment=Alignment.CenterVertically) {
            Column(Modifier.weight(1f),verticalArrangement=Arrangement.spacedBy(3.dp)) {
                Text(listOfNotNull(capacity(file.size),file.quant,
                    if(file.expected>1) "${file.files.size}/${file.expected} 片" else null).joinToString("  ·  "),
                    color=palette.primary,fontSize=14.sp,fontWeight=FontWeight.SemiBold)
                Hint(when {
                    !file.complete -> "分片不完整，无法下载"
                    existing -> "本地模型已有同名文件"
                    same && busy -> "当前下载任务"
                    file.verifiedSource -> "提供 SHA-256 校验"
                    else -> "来源未提供完整校验值"
                })
            }
            Tool(Mark.Download,"下载 ${file.name}",available,palette.primary,onClick=select)
        }
    }
}

@Composable private fun WifiRow(checked:Boolean,change:(Boolean)->Unit) {
    Row(Modifier.fillMaxWidth(),verticalAlignment=Alignment.CenterVertically) {
        Text("仅通过 Wi-Fi 下载",Modifier.weight(1f),fontSize=15.sp,color=palette.onSurface)
        Switch(checked,change)
    }
    if(!checked) Hint("允许使用移动网络，可能产生大量流量费用。",color=palette.error)
}

@Composable private fun Connections(current:Int,change:(Int)->Unit) {
    Row(Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()),
        verticalAlignment=Alignment.CenterVertically,horizontalArrangement=Arrangement.spacedBy(7.dp)) {
        Text("并发连接",fontSize=14.sp,color=palette.onSurface)
        for(n in listOf(1,2,4)) FilterChip(selected=current==n,onClick={change(n)},label={Text("$n 路")})
    }
}

@Composable private fun DownloadConfirmation(file:ChoiceFile,storage:Long,duplicate:Boolean,
                                              close:()->Unit,start:(Boolean,Int)->Unit) {
    var wifi by rememberSaveable(file.identity) { mutableStateOf(true) }
    var count by rememberSaveable(file.identity) { mutableIntStateOf(4) }
    var preview by remember(file.identity) {mutableStateOf<String?>(null)}
    var loading by remember(file.identity) {mutableStateOf(false)}
    var passed by remember(file.identity) {mutableStateOf(false)}
    val scope=rememberCoroutineScope()
    val network=LocalContext.current.getSystemService(ConnectivityManager::class.java)
    fun unmeteredWifi():Boolean {
        val caps=network.getNetworkCapabilities(network.activeNetwork) ?: return false
        return caps.hasTransport(NetworkCapabilities.TRANSPORT_WIFI) &&
            caps.hasCapability(NetworkCapabilities.NET_CAPABILITY_NOT_METERED)
    }
    val manual=remember(file.identity){HubClient()}
    val automatic=remember(file.identity){HubClient { !unmeteredWifi() }}
    fun verify(auto:Boolean=false) {
        if(loading) return
        loading=true
        preview=null
        passed=false
        val client=if(auto) automatic else manual
        scope.launch {
            val result=withContext(Dispatchers.IO) {
                runCatching {
                    val m=ModelPreview.inspect(client,file)
                    val paths=buildList {
                        add("CPU")
                        if(m.denseSupported) add("全层 Vulkan")
                        if(m.pathIssue(1)==null) add("Vulkan 输出层")
                        if(m.pathIssue(2)==null) add("ARM 计算图输出层")
                    }
                    listOf("索引检查通过  ·  "+m.family,m.templateLabel+"  ·  "+m.maxContext+" token",
                        "张量  ·  "+m.tensorSummary,"模型可用路径  ·  "+paths.joinToString(" / "),
                        "实际运行还取决于设备驱动、内存和权重校验。").joinToString("\n")
                }
            }
            passed=result.isSuccess
            preview=result.getOrElse {
                val message=when {
                    auto && !unmeteredWifi() -> "自动检查已暂停，当前没有非计费 Wi-Fi。"
                    it is java.io.IOException -> "暂未确认兼容性  ·  "+networkError(it)
                    it is OutOfMemoryError -> "检查索引时可用内存不足，请稍后重试。"
                    else -> "索引检查未通过  ·  "+networkError(it)
                }
                message+"\n仍可仅保存文件。"
            }
            loading=false
        }
    }
    LaunchedEffect(file.identity) {
        if(!file.image && file.complete && unmeteredWifi()) verify(true)
    }
    DisposableEffect(manual,automatic) {
        onDispose {
            if(loading) Thread({
                runCatching{automatic.cancel()}
                runCatching{manual.cancel()}
            },"cancel-file-preview").start()
        }
    }
    val fits=storage>=file.size+storageReserve(file.size)
    AlertDialog(onDismissRequest=close,containerColor=palette.surface,title={Heading("下载到手机")},
        text={
            Column(Modifier.verticalScroll(rememberScrollState()),verticalArrangement=Arrangement.spacedBy(10.dp)) {
                Text(file.name,fontSize=16.sp,fontWeight=FontWeight.SemiBold,color=palette.onSurface)
                Hint(file.repo.hub.label+"  ·  "+file.repo.id)
                Hint("需下载 ${capacity(file.size)}  ·  可用 ${capacity(storage)}",color=if(fits) palette.primary else palette.error)
                Hint("保存到 Download/StellaLink/"+if(file.expected>1) "，${file.expected} 个分片将合成一个 GGUF。" else "。")
                if(!fits) Hint("可用空间不足，请为系统保留部分空间。",color=palette.error)
                if(duplicate) Hint("本地模型中有同名文件。继续会另存一份，保留原文件。",color=palette.error)
                if(!file.verifiedSource) Hint("仓库未提供完整 SHA-256，只能检查文件格式和大小。",color=palette.error)
                if(file.image) {
                    Hint("下载后检查文件格式。请选择与生图类型匹配的组件，文件格式相同也可能属于不同架构。")
                } else if(loading) {
                    LinearProgressIndicator(Modifier.fillMaxWidth())
                    Hint("正在读取索引，核对架构、词表和量化格式…")
                } else {
                    if(preview!=null) Hint(preview!!,color=if(passed) palette.primary else palette.error)
                    else Hint("下载前可检查架构、词表和量化格式。最多读取 64 MiB 的索引数据。")
                    if(!passed && !unmeteredWifi()) Hint("手动检查可能使用移动流量，最多读取 64 MiB。")
                    if(!passed) TextButton(onClick={verify()}) {
                        Text(if(preview==null) "检查兼容性" else "重新检查")
                    }
                }
                Connections(count){count=it}
                WifiRow(wifi){wifi=it}
            }
        },confirmButton={TextButton(onClick={start(wifi,count)},enabled=fits && !loading){Text("开始下载")}},
        dismissButton={TextButton(onClick=close){Text("取消")}})
}

@Composable private fun TaskPanel(task:Transfer,studio:Studio) {
    var removing by remember(task.id){ mutableStateOf(false) }
    var wifi by rememberSaveable(task.id,task.wifiOnly){mutableStateOf(task.wifiOnly)}
    var count by rememberSaveable(task.id,task.connections){mutableIntStateOf(task.connections)}
    val ready=task.phase==Phase.READY
    var chooseSlot by remember(task.id) {mutableStateOf(false)}
    if(chooseSlot) {
        val picture by studio.pictures.state.collectAsStateWithLifecycle()
        val mode=picture.draft.mode
        AlertDialog(onDismissRequest={chooseSlot=false},containerColor=palette.surface,title={Heading("选择生图用途")},
            text={Column(Modifier.verticalScroll(rememberScrollState())) {
                Hint(task.choice.name)
                Hint(mode.label, color=palette.primary)
                for(slot in listOf(ImageSlot.MAIN)+mode.extras) {
                    TextButton(onClick={
                        studio.pictures.file(slot,android.net.Uri.parse(task.uri),downloaded=true)
                        chooseSlot=false
                        studio.navigate(Page.IMAGE)
                    },enabled=!picture.running,modifier=Modifier.fillMaxWidth()) {
                        Text("用作"+mode.slotLabel(slot))
                    }
                }
            }},confirmButton={TextButton(onClick={chooseSlot=false}) {Text("取消")}})
    }
    Panel {
        Row(verticalAlignment=Alignment.CenterVertically) {
            Text(task.label,Modifier.weight(1f),fontWeight=FontWeight.SemiBold,fontSize=16.sp,
                color=if(task.phase==Phase.ERROR) palette.error else palette.onSurface)
            if(ready) Tool(Mark.X,"关闭下载记录",task.detail.isNotEmpty()) {studio.transfer(Transfers::discard)}
            else Text(decimal(task.progress*100.0)+"%",fontSize=14.sp,color=palette.primary)
        }
        Text(task.choice.name,fontSize=14.sp,lineHeight=20.sp,color=palette.onSurface,maxLines=2,overflow=TextOverflow.Ellipsis)
        if(!ready) {
            if(task.phase==Phase.INDEX) LinearProgressIndicator(Modifier.fillMaxWidth())
            else LinearProgressIndicator(progress={task.progress},modifier=Modifier.fillMaxWidth())
            val shown=if(task.phase==Phase.VERIFYING) task.checked else task.visibleBytes
            Hint(capacity(shown)+" / "+capacity(task.total)+if(task.speed>0) "  ·  "+capacity(task.speed)+"/s  ·  ${task.connections} 路" else "")
            if(task.eta.isNotEmpty()) Hint("下载剩余${task.eta}，完成后自动校验")
        }
        if(task.detail.isNotBlank()) Hint(task.detail,color=if(task.phase==Phase.ERROR) palette.error else palette.onSurfaceVariant)
        if(!task.active && !ready) {
            Connections(count){count=it}
            WifiRow(wifi){wifi=it}
        }
        Row(Modifier.fillMaxWidth(),horizontalArrangement=Arrangement.End) {
            when {
                ready -> {
                    if(task.detail.isEmpty()) Hint("正在检查模型文件…")
                    else if(task.choice.image) TextButton(onClick={
                        val selection=task.choice
                        if(selection.repo.id.equals("stabilityai/sd-turbo",true)) {
                            val mode=if('/' in selection.path) PictureMode.TURBO_UNET else PictureMode.TURBO
                            if(mode!=studio.pictures.state.value.draft.mode) studio.pictures.select(mode)
                        }
                        chooseSlot=true
                    }) {Text("用于生图")}
                    else TextButton(onClick={studio.catalog()}) {Text("查看本地模型")}
                }
                task.active -> {
                    if(Build.VERSION.SDK_INT>=33) {
                        val ctx=LocalContext.current
                        var asked by rememberSaveable(task.id) { mutableStateOf(false) }
                        val ask=rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) {
                            asked=true
                            if(!it) studio.message("仍可在应用中查看进度")
                        }
                        if(!asked && ctx.checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS)!=PackageManager.PERMISSION_GRANTED)
                            TextButton(onClick={ask.launch(Manifest.permission.POST_NOTIFICATIONS)}) {Text("开启通知")}
                    }
                    TextButton(onClick=Transfers::pause,enabled=task.phase!=Phase.PAUSING) {Text("暂停下载")}
                }
                else -> {
                    TextButton(onClick={removing=true}) {Text("取消下载",color=palette.error)}
                    TextButton(onClick={studio.transfer{Transfers.resume(it,wifi,count)}}) {Text("继续下载")}
                }
            }
        }
    }
    if(removing) Confirm("取消下载？","将移除本次未完成的临时文件。已保存的模型会保留。","取消下载",{removing=false}) {
        removing=false
        studio.transfer(Transfers::discard)
    }
}
