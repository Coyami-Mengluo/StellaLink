package io.stellalink.app

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import androidx.core.net.toUri
import android.os.IBinder
import android.os.SystemClock
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.asStateFlow
import java.io.IOException
import java.util.concurrent.Executors

internal fun networkError(t:Throwable):String=when(t) {
    is NetStatus, is Paused -> t.message.orEmpty()
    is java.net.UnknownHostException -> "无法解析平台地址，请检查网络或切换来源"
    is java.net.SocketTimeoutException -> "连接超时，请重试或切换来源"
    is javax.net.ssl.SSLException -> "无法验证服务器的安全连接"
    is org.json.JSONException -> "平台返回的目录无法解析"
    is java.net.ConnectException -> "暂时无法连接该平台，请检查网络或切换来源"
    is IOException -> if(t.message?.contains("校验未通过")==true) t.message!! else "网络或文件读写中断，可稍后重试"
    is android.system.ErrnoException -> "写入失败，请检查可用存储空间"
    is SecurityException -> "本次下载的文件授权已失效，请重新选择"
    else -> t.message?.take(160) ?: "请求未完成，请稍后重试"
}

/** One resumable, user-triggered transfer. No polling or automatic downloads on launch. */
internal object Transfers {
    private val mutable=MutableStateFlow<Transfer?>(null)
    val status=mutable.asStateFlow()
    private var journal:PendingDownload?=null
    @Volatile private var worker:ModelTransfer?=null
    @Volatile private var stopping=false
    @Synchronized fun restore(ctx:Context) {
        if(journal!=null) return
        val file=PendingDownload(ctx.applicationContext)
        mutable.value=file.read()
        journal=file
    }
    @Synchronized fun enqueue(ctx:Context,selection:ChoiceFile,wifiOnly:Boolean,connections:Int=4) {
        restore(ctx)
        require(selection.complete) {"仓库中的分片不完整"}
        val old=mutable.value
        check(old==null || (old.phase==Phase.READY && old.detail.isNotEmpty())) {"请先完成当前下载"}
        start(ctx,Transfer(selection,wifiOnly,connections=connections))
    }
    @Synchronized fun resume(ctx:Context,wifiOnly:Boolean,connections:Int) {
        val t=mutable.value ?: return
        check(!t.active && t.phase!=Phase.READY)
        start(ctx,t.copy(phase=Phase.QUEUED,wifiOnly=wifiOnly,detail="",speed=0,connections=connections))
    }
    private fun start(ctx:Context,t:Transfer) {
        stopping=false
        journal!!.save(t)
        mutable.value=t
        try {
            ctx.startForegroundService(Intent(ctx,TransferService::class.java).putExtra("id",t.id))
        } catch(e:Exception) {
            mutable.value=t.copy(phase=Phase.ERROR,detail="请在前台重新开始下载")
        }
    }
    @Synchronized fun pause() {
        val t=mutable.value ?: return
        if(!t.active || stopping) return
        stopping=true
        mutable.value=t.copy(phase=Phase.PAUSING)
        worker?.let { source -> Thread({runCatching{source.interrupt()}},"stop-model-connection").start() }
    }
    @Synchronized fun discard(ctx:Context) {
        val t=mutable.value ?: return
        check(!t.active) {"请先暂停"}
        if(t.phase!=Phase.READY && t.uri.isNotEmpty()) {
            val uri=t.uri.toUri()
            if(ModelTransfer.ownedPending(ctx,uri)) {
                val count=ctx.contentResolver.delete(uri,"is_pending=?",arrayOf("1"))
                check(count==1) {"删除临时文件失败，请重试"}
            }
        }
        journal?.save(null)
        mutable.value=null
    }
    @Synchronized fun consumed(id:String,detail:String) {
        val t=mutable.value ?: return
        if(t.id==id && t.phase==Phase.READY) {
            val complete=t.copy(detail=detail)
            journal?.save(complete)
            mutable.value=complete
        }
    }
    @Synchronized private fun publish(value:Transfer,save:Boolean) {
        if(value.id!=mutable.value?.id) return
        if(save) journal?.save(value)
        mutable.value=if(stopping && value.active) value.copy(phase=Phase.PAUSING) else value
    }
    fun execute(ctx:Context,t:Transfer,onChanged:(Transfer)->Unit) {
        if(t.id!=mutable.value?.id || !t.active) return
        try {
            val source=ModelTransfer(ctx,t,{stopping}) { value,save ->
                publish(value,save)
                onChanged(value)
            }
            worker=source
            publish(source.run(),true)
        } catch(t:Exception) {
            val last=mutable.value ?: return
            val paused=stopping || t is Paused
            val stopped=last.copy(phase=if(paused) Phase.PAUSED else Phase.ERROR,speed=0,checked=0,
                detail=if(stopping) "已保留进度" else networkError(t))
            runCatching{publish(stopped,true)}.onFailure {publish(stopped,false)}
        } finally { worker=null }
    }
}

class TransferService:Service() {
    private val executor=Executors.newSingleThreadExecutor()
    private val notifications by lazy { getSystemService(NotificationManager::class.java) }
    private var runningId:String?=null
    private var sequence=0
    private val main=android.os.Handler(android.os.Looper.getMainLooper())
    private var notified=0L
    override fun onBind(intent:Intent?):IBinder?=null
    override fun onCreate() {
        super.onCreate()
        notifications.createNotificationChannel(NotificationChannel(CHANNEL,"模型下载",NotificationManager.IMPORTANCE_LOW))
    }
    private fun notice(t:Transfer):Notification {
        val flags=PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT
        val open=PendingIntent.getActivity(this,0,Intent(this,MainActivity::class.java)
            .addFlags(Intent.FLAG_ACTIVITY_SINGLE_TOP or Intent.FLAG_ACTIVITY_CLEAR_TOP)
            .putExtra("downloads",true),flags)
        val pause=PendingIntent.getService(this,1,Intent(this,TransferService::class.java)
            .setAction(PAUSE).putExtra("id",t.id),flags)
        val action=Notification.Action.Builder(null,"暂停",pause).build()
        return Notification.Builder(this,CHANNEL)
            .setSmallIcon(android.R.drawable.stat_sys_download)
            .setContentTitle(t.label+"  ·  "+(t.progress*100).toInt()+"%"+if(t.eta.isNotEmpty()) "  ·  "+t.eta else "")
            .setContentText(t.choice.name).setOnlyAlertOnce(true).setOngoing(true)
            .setProgress(1000,(t.progress*1000).toInt(),t.phase==Phase.INDEX)
            .setContentIntent(open).addAction(action).build()
    }
    override fun onStartCommand(intent:Intent?,flags:Int,startId:Int):Int {
        sequence=startId
        val task=Transfers.status.value
        if(intent?.action==PAUSE) {
            if(task?.id==intent.getStringExtra("id")) Transfers.pause()
            if(runningId==null) stopSelf(startId)
            return START_NOT_STICKY
        }
        if(task==null || !task.active || intent?.getStringExtra("id")!=task.id) {
            if(runningId==null) stopSelf(startId)
            return START_NOT_STICKY
        }
        startForeground(ID,notice(task),ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC)
        runningId=task.id
        executor.execute {
            try {
                Transfers.execute(applicationContext,task) { t ->
                    val now=SystemClock.elapsedRealtime()
                    if(now-notified>=1000 && (android.os.Build.VERSION.SDK_INT<33 ||
                        checkSelfPermission(android.Manifest.permission.POST_NOTIFICATIONS)==android.content.pm.PackageManager.PERMISSION_GRANTED)) {
                        notified=now
                        try { notifications.notify(ID,notice(t)) }
                        catch(_:SecurityException) { /* The runtime grant can change while transferring. */ }
                    }
                }
            } finally {
                main.post {
                    val current=Transfers.status.value
                    if(runningId==task.id && current?.active!=true) {
                        runningId=null
                        stopSelfResult(sequence)
                    }
                }
            }
        }
        return START_NOT_STICKY
    }
    override fun onTimeout(startId:Int,fgsType:Int) {
        Transfers.pause()
        stopSelf()
    }
    override fun onDestroy() {
        executor.shutdown()
        super.onDestroy()
    }
    companion object {
        private const val CHANNEL="download-models"
        private const val ID=3104
        private const val PAUSE="io.stellalink.app.PAUSE_MODEL_DOWNLOAD"
    }
}
