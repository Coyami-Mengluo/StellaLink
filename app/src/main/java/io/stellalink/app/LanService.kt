package io.stellalink.app

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import java.util.concurrent.atomic.AtomicReference

/** Only a grant in the current process can start the non-exported service.
 * A reboot, task removal or process restart cannot reopen the listener. */
class LanService:Service() {
    companion object {
        internal val live=AtomicReference<LanHost?>(null)
        private const val CHANNEL="local-inference"
        private const val ID=3105
        private const val STOP="io.stellalink.app.STOP_LAN"
    }
    private val main=Handler(Looper.getMainLooper())
    private var current:LanHost?=null
    private var latest=0
    override fun onBind(intent:Intent?):IBinder?=null

    private fun notice(host:LanHost):Notification {
        val flags=PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT
        val open=PendingIntent.getActivity(this,12,Intent(this,MainActivity::class.java)
            .addFlags(Intent.FLAG_ACTIVITY_SINGLE_TOP or Intent.FLAG_ACTIVITY_CLEAR_TOP)
            .putExtra("api",true),flags)
        val stop=PendingIntent.getService(this,host.id.hashCode(),Intent(this,LanService::class.java)
            .setAction(STOP).putExtra("session",host.id),flags)
        return Notification.Builder(this,CHANNEL)
            .setSmallIcon(R.drawable.ic_lan_notice)
            .setContentTitle(if(host.worker!=null) "StellaLink  ·  Windows 分层协同" else "StellaLink  ·  局域网 API")
            .setContentText("推理服务已开启，点按查看连接信息")
            .setVisibility(Notification.VISIBILITY_PRIVATE)
            .setOngoing(true).setOnlyAlertOnce(true).setContentIntent(open)
            .addAction(Notification.Action.Builder(null,"关闭服务",stop).build()).build()
    }
    override fun onCreate() {
        super.onCreate()
        getSystemService(NotificationManager::class.java).createNotificationChannel(
            NotificationChannel(CHANNEL,"局域网推理",NotificationManager.IMPORTANCE_LOW))
    }
    override fun onStartCommand(intent:Intent?,flags:Int,startId:Int):Int {
        latest=startId
        val host=live.get()
        if(host==null || host.id!=intent?.getStringExtra("session")) {
            if(current==null || current?.closed==true) stopSelf(startId)
            return START_NOT_STICKY
        }
        if(intent.action==STOP) {
            host.close()
            stopSelf(startId)
            return START_NOT_STICKY
        }
        try {
            startForeground(ID,notice(host),ServiceInfo.FOREGROUND_SERVICE_TYPE_CONNECTED_DEVICE)
            current=host
            host.launch {
                main.post {
                    if(current===host) {
                        current=null
                        stopSelfResult(latest)
                    }
                }
            }
        } catch(_:Exception) {
            host.close("系统未允许局域网前台服务，请在前台重试。")
            stopSelf(startId)
        }
        return START_NOT_STICKY
    }
    override fun onDestroy() {
        current?.close("局域网服务已停止。")
        current=null
        super.onDestroy()
    }
}
