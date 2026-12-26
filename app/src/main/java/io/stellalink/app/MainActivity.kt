package io.stellalink.app

import android.content.ComponentCallbacks2
import android.content.Context
import android.content.Intent
import android.os.Bundle
import android.provider.DocumentsContract
import androidx.activity.ComponentActivity
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.viewModels
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.platform.LocalFocusManager
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.selected
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import kotlinx.coroutines.delay

class MainActivity : ComponentActivity() {
    private val studio by viewModels<Studio>()
    private val discover by viewModels<Discover>()
    private val updates by viewModels<AppUpdates>()
    override fun onNewIntent(intent:Intent) {
        super.onNewIntent(intent)
        if(intent.getBooleanExtra("downloads",false)) studio.catalog(true)
        if(intent.getBooleanExtra("api",false)) studio.navigate(Page.DEVICE)
    }
    override fun onCreate(savedInstanceState:Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        if(savedInstanceState==null && intent.getBooleanExtra("downloads",false))
            studio.catalog(true)
        if(savedInstanceState==null && intent.getBooleanExtra("api",false))
            studio.navigate(Page.DEVICE)
        setContent { StellaTheme { StudioScreen(studio,discover,updates) } }
    }
    override fun onStart() {
        super.onStart()
        updates.foreground()
        studio.refresh()
    }
    override fun onStop() {
        super.onStop()
        if(!isChangingConfigurations && (studio.state.value.streaming || studio.state.value.stage==Stage.IMAGE))
            studio.pause("已切到后台，生成已停止")
    }
    @Suppress("DEPRECATION")
    override fun onTrimMemory(level:Int) {
        super.onTrimMemory(level)
        if(level==ComponentCallbacks2.TRIM_MEMORY_RUNNING_CRITICAL ||
            level>=ComponentCallbacks2.TRIM_MEMORY_BACKGROUND) studio.releaseForPressure()
    }
}

private class ChooseModels: ActivityResultContracts.OpenMultipleDocuments() {
    override fun createIntent(context:Context,input:Array<String>):Intent =
        super.createIntent(context,input).putExtra(Intent.EXTRA_LOCAL_ONLY,true)
            .putExtra(DocumentsContract.EXTRA_INITIAL_URI, DocumentsContract.buildDocumentUri(
                "com.android.externalstorage.documents","primary:Download/StellaLink"))
}

@OptIn(ExperimentalLayoutApi::class)
@Composable private fun StudioScreen(studio:Studio,discover:Discover,updates:AppUpdates) {
    val update by updates.state.collectAsStateWithLifecycle()
    var showUpdate by rememberSaveable {mutableStateOf(false)}
    val state by studio.state.collectAsStateWithLifecycle()
    val lan by studio.lan.state.collectAsStateWithLifecycle()
    var settings by rememberSaveable { mutableStateOf(false) }
    var history by rememberSaveable { mutableStateOf(false) }
    val choose=rememberLauncherForActivityResult(remember { ChooseModels() }, studio::importFiles)
    val pick:()->Unit={
        try {choose.launch(arrayOf("*/*"))}
        catch(_:android.content.ActivityNotFoundException) { studio.message("系统文件选择器不可用") }
    }
    val snack=remember {SnackbarHostState()}
    val focus=LocalFocusManager.current
    val view=LocalView.current
    val navigate:(Page)->Unit={ focus.clearFocus();studio.navigate(it) }
    BackHandler(state.page!=Page.CHAT) {
        focus.clearFocus()
        if(state.page==Page.MODELS && state.browsing) {
            if(discover.state.value.repo!=null) discover.back() else studio.catalog()
        } else navigate(Page.CHAT)
    }
    LaunchedEffect(state.notice) {
        val msg=state.notice ?: return@LaunchedEffect
        snack.showSnackbar(msg,withDismissAction=true,duration=SnackbarDuration.Short)
        if(studio.state.value.notice==msg) studio.message(null)
    }
    val active=state.streaming || state.stage==Stage.IMAGE
    DisposableEffect(active,view) {
        val old=view.keepScreenOn
        if(active) view.keepScreenOn=true
        onDispose {view.keepScreenOn=old}
    }
    LaunchedEffect(state.page,state.streaming) {
        while(state.page==Page.DEVICE || state.streaming) {
            delay(2500)
            studio.refresh()
        }
    }
    Surface(color=palette.background, modifier=Modifier.fillMaxSize()) {
        BoxWithConstraints(Modifier.safeDrawingPadding().imePadding()) {
            val wide=maxWidth>=720.dp && maxHeight>=430.dp
            val keyboard=WindowInsets.isImeVisible
            Column(Modifier.fillMaxSize()) {
                Row(Modifier.fillMaxWidth().heightIn(min=58.dp).padding(start=20.dp,end=8.dp),
                    verticalAlignment=Alignment.CenterVertically) {
                    Text(when(state.page) {
                        Page.CHAT->"StellaLink"
                        Page.IMAGE->"图像生成"
                        Page.MODELS->"模型库"
                        Page.DEVICE->"设备"
                    }, Modifier.weight(1f),fontSize=23.sp,letterSpacing=(-.65).sp,fontWeight=FontWeight.Bold,
                        color=palette.onSurface,maxLines=1)
                    if(state.page==Page.CHAT) {
                        Tool(Mark.History,"历史对话",!state.busy){history=true}
                        Tool(Mark.New,"新建对话",!state.busy){focus.clearFocus();studio.fresh()}
                    }
                    if(update.hasUpdate || state.page==Page.DEVICE) Tool(Mark.Download,
                        if(update.hasUpdate) "发现应用更新" else "应用更新") {focus.clearFocus();showUpdate=true}
                    if(state.page==Page.DEVICE) Tool(Mark.Refresh,"重新检测",!state.busy&&!state.probing) {
                        studio.refresh()
                        studio.probe()
                    }
                    if(state.page!=Page.IMAGE) Tool(Mark.Tune,if(state.loaded==null || state.page==Page.MODELS) "默认推理设置" else "推理设置",!state.busy){focus.clearFocus();settings=true}
                }
                Row(Modifier.weight(1f).fillMaxWidth()) {
                    Box(Modifier.weight(1f).fillMaxHeight(), contentAlignment=Alignment.TopCenter) {
                        Box(Modifier.widthIn(max=if(state.page==Page.IMAGE) 1160.dp else 680.dp).fillMaxSize()) {
                            when(state.page) {
                                Page.CHAT->ChatScreen(state,studio,pick,{studio.catalog()},{studio.catalog(true)},{settings=true})
                                Page.IMAGE->PictureScreen(studio,state,wide) {
                                    focus.clearFocus()
                                    discover.imageMode(true)
                                    studio.catalog(true)
                                }
                                Page.MODELS->Models(state,studio,discover,pick)
                                Page.DEVICE->DeviceScreen(state,studio) {
                                    UpdateEntry(update) {
                                        showUpdate=true
                                        if(!update.hasUpdate && !update.busy) updates.checkNow()
                                    }
                                }
                            }
                        }
                    }
                    if(wide && state.page!=Page.DEVICE && state.page!=Page.IMAGE) {
                        VerticalDivider(color=palette.outlineVariant)
                        Box(Modifier.width(305.dp).fillMaxHeight()) {DeviceScreen(state,studio,true)}
                    }
                }
                if(!keyboard) Navigation(state.page,navigate,lan.enabled)
            }
            SnackbarHost(snack,Modifier.align(Alignment.BottomCenter).padding(bottom=if(keyboard) 8.dp else 72.dp))
        }
    }
    if(showUpdate) UpdateSheet(updates,state,lan.enabled){showUpdate=false}
    if(settings) Preferences(state,studio,if(state.page==Page.MODELS) null else state.loaded){settings=false}
    if(history) History(state,studio){history=false}
}

@Composable private fun Navigation(page:Page,navigate:(Page)->Unit,lanEnabled:Boolean) {
    HorizontalDivider(color=palette.outlineVariant)
    Row(Modifier.fillMaxWidth().background(palette.surface).padding(vertical=5.dp),
        horizontalArrangement=Arrangement.Center) {
        for(item in Page.entries) {
            val (icon,name)=when(item) {
                Page.CHAT -> Mark.Chat to "对话"
                Page.IMAGE -> Mark.Picture to "生图"
                Page.MODELS -> Mark.Library to "模型"
                Page.DEVICE -> Mark.Device to "设备"
            }
            val current=item==page
            val color=if(current) palette.primary else palette.onSurfaceVariant
            Column(Modifier.weight(1f).semantics {selected=current}
                .clickable(role=Role.Tab){navigate(item)}.padding(vertical=2.dp),
                horizontalAlignment=Alignment.CenterHorizontally) {
                Box(Modifier.width(54.dp).height(30.dp).clip(RoundedCornerShape(50))
                    .background(if(current) palette.primaryContainer else palette.surface),contentAlignment=Alignment.Center){
                    Symbol(icon,color,21.dp)
                    if(item==Page.DEVICE && lanEnabled) Box(Modifier.align(Alignment.TopEnd)
                        .padding(end=5.dp,top=3.dp).size(7.dp).clip(RoundedCornerShape(50))
                        .background(palette.secondary).semantics {
                            contentDescription="局域网 API 已开启"
                        })
                }
                Text(name,color=color,fontSize=12.sp,lineHeight=18.sp,fontWeight=if(current) FontWeight.SemiBold else FontWeight.Normal)
            }
        }
    }
}
