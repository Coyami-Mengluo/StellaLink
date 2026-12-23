package io.stellalink.app

import android.content.Intent
import androidx.core.net.toUri
import android.provider.Settings
import android.widget.Toast
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.compose.LocalLifecycleOwner
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import java.text.DateFormat
import java.util.Date

@Composable internal fun UpdateEntry(update:UpdateState,show:()->Unit) {
    Panel {
        Row(verticalAlignment=Alignment.CenterVertically,horizontalArrangement=Arrangement.spacedBy(10.dp)) {
            Symbol(Mark.Download,palette.primary,20.dp)
            Column(Modifier.weight(1f)) {
                Heading("应用更新")
                Hint(when {
                    update.step==UpdateStep.CHECK -> "正在检查新版本…"
                    update.step==UpdateStep.DOWNLOAD -> "正在下载 v"+update.release?.version
                    update.step==UpdateStep.READY -> "v"+update.release?.version+"  ·  可安装"
                    update.hasUpdate -> "发现新版 v"+update.release?.version
                    update.step==UpdateStep.CURRENT -> "v"+BuildConfig.VERSION_NAME+"  ·  已是最新"
                    else -> "v"+BuildConfig.VERSION_NAME+"  ·  "+if(update.automatic) "自动检查" else "手动检查"
                })
            }
            TextButton(onClick=show) { Text(if(update.hasUpdate || update.busy) "查看更新" else "检查更新") }
        }
    }
}

@Composable internal fun UpdateSheet(updates:AppUpdates,screen:Screen,lanOn:Boolean,close:()->Unit) {
    val context=LocalContext.current
    val owner=LocalLifecycleOwner.current
    val state by updates.state.collectAsStateWithLifecycle()
    val transfer by Transfers.status.collectAsStateWithLifecycle()
    val next=state.release
    var permission by remember {mutableStateOf(false)}
    val blocked=when {
        transfer?.active==true -> "请先暂停或完成模型下载，再安装更新。"
        lanOn -> "请先关闭局域网 API，再安装更新。"
        screen.busy -> "请先等当前任务结束，再安装更新。"
        else -> null
    }
    val installAllowed by rememberUpdatedState(blocked==null)
    val alive=remember{mutableStateOf(true)}
    DisposableEffect(Unit){onDispose{alive.value=false}}
    fun launch(i:Intent) {
        if(alive.value && owner.lifecycle.currentState.isAtLeast(Lifecycle.State.RESUMED))
            runCatching{context.startActivity(i)}.onFailure {
                Toast.makeText(context,"无法打开系统页面，请检查可用应用。",Toast.LENGTH_LONG).show()
            }
    }
    fun requestInstall() {
        if(!context.packageManager.canRequestPackageInstalls()) permission=true
        else updates.install {intent-> if(installAllowed) launch(intent)}
    }

    Sheet("应用更新",close) {
        Column(Modifier.weight(1f,false).verticalScroll(rememberScrollState()),
            verticalArrangement=Arrangement.spacedBy(14.dp)) {
            Panel {
                Row(verticalAlignment=Alignment.CenterVertically) {
                    Column(Modifier.weight(1f)) {
                        Heading("StellaLink")
                        Hint("已安装 v"+BuildConfig.VERSION_NAME+"  ·  arm64")
                    }
                    if(state.step==UpdateStep.CURRENT) Symbol(Mark.Check,palette.secondary,23.dp)
                }
                if(next!=null) {
                    HorizontalDivider(color=palette.outlineVariant)
                    Heading("新版本 v"+next.version+"  ·  "+capacity(next.size))
                    if(next.notes.isNotBlank()) Text(next.notes,fontSize=14.sp,lineHeight=21.sp,color=palette.onSurfaceVariant)
                }
                when(state.step) {
                    UpdateStep.CHECK,UpdateStep.VERIFY -> {
                        Hint(if(state.step==UpdateStep.CHECK) "正在检查 GitHub 正式版…" else "正在复核安装包和签名…")
                        LinearProgressIndicator(Modifier.fillMaxWidth())
                    }
                    UpdateStep.DOWNLOAD -> {
                        val mb=next?.size ?: 1L
                        Hint(if(state.done<mb) capacity(state.done)+" / "+capacity(mb) else "正在校验完整性和签名…")
                        LinearProgressIndicator(progress={ (state.done.toFloat()/mb).coerceIn(0f,1f) },
                            modifier=Modifier.fillMaxWidth())
                    }
                    UpdateStep.FOUND -> Hint("安装包从 GitHub 下载。下载后会检查 SHA-256、版本、包名和签名。")
                    UpdateStep.READY -> {
                        Hint("已下载安装包。点击安装后会再次校验，由 Android 确认升级。")
                        if(blocked!=null) Hint(blocked,color=palette.error)
                    }
                    UpdateStep.CURRENT -> Hint("当前已是最新正式版。")
                    UpdateStep.IDLE -> Hint("从 GitHub Releases 检查新版本。")
                }
                state.message?.let{Hint(it,color=palette.error)}
                if(state.lastChecked>0L) Hint("上次检查  ·  "+DateFormat.getDateTimeInstance(
                    DateFormat.SHORT,DateFormat.SHORT).format(Date(state.lastChecked)))
            }
            Row(verticalAlignment=Alignment.CenterVertically,horizontalArrangement=Arrangement.spacedBy(12.dp)) {
                Column(Modifier.weight(1f)) {
                    Text("自动检查更新",fontSize=16.sp,color=palette.onSurface)
                    Hint("打开应用时，在非计费 Wi-Fi 上每天最多检查一次。下载和安装由你确认。")
                }
                Switch(state.automatic,onCheckedChange=updates::automatic)
            }
            Row(Modifier.fillMaxWidth(),horizontalArrangement=Arrangement.SpaceBetween) {
                TextButton(onClick={launch(Intent(Intent.ACTION_VIEW,(
                    next?.page ?: ReleaseInfo.PROJECT+"/releases").toUri()))}) {Text("GitHub 发布页")}
                if(next!=null && !state.busy) TextButton(onClick={updates.checkNow()}) {Text("重新检查")}
            }
        }
        Spacer(Modifier.height(10.dp))
        when {
            state.busy -> OutlinedButton(onClick=updates::cancel,modifier=Modifier.fillMaxWidth()) {Text("取消")}
            state.step==UpdateStep.READY -> StarButton("安装更新",Modifier.fillMaxWidth(),
                enabled=blocked==null,icon=Mark.Check,onClick=::requestInstall)
            state.step==UpdateStep.FOUND -> StarButton("下载更新",Modifier.fillMaxWidth(),icon=Mark.Download,
                onClick=updates::download)
            else -> StarButton("检查更新",Modifier.fillMaxWidth(),icon=Mark.Refresh) {updates.checkNow()}
        }
    }
    if(permission) Confirm("允许安装更新","Android 需要你允许此应用安装更新。可在系统设置中授权，返回后再点一次安装更新。","打开设置",
        {permission=false}) {
        permission=false
        launch(Intent(Settings.ACTION_MANAGE_UNKNOWN_APP_SOURCES,("package:"+context.packageName).toUri()))
    }
}
