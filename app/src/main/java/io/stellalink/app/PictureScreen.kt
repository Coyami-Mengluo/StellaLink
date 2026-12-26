package io.stellalink.app

import android.content.Context
import android.content.ActivityNotFoundException
import android.content.Intent
import android.graphics.BitmapFactory
import android.provider.DocumentsContract
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalFocusManager
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

private class SelectWeight:ActivityResultContracts.OpenDocument() {
    override fun createIntent(context:Context,input:Array<String>):Intent =
        super.createIntent(context,input).putExtra(Intent.EXTRA_LOCAL_ONLY,true)
            .putExtra(DocumentsContract.EXTRA_INITIAL_URI,DocumentsContract.buildDocumentUri(
                "com.android.externalstorage.documents","primary:Download/StellaLink"))
}

@Composable private fun <T> Choice(title:String,current:T,items:List<T>,label:(T)->String,
                                  enabled:Boolean,change:(T)->Unit) {
    var opened by remember {mutableStateOf(false)}
    Box(Modifier.fillMaxWidth()) {
        Row(Modifier.fillMaxWidth().clip(RoundedCornerShape(12.dp)).background(palette.surfaceVariant)
            .clickable(enabled){opened=true}.padding(horizontal=13.dp,vertical=13.dp),
            verticalAlignment=Alignment.CenterVertically) {
            Text(title,fontSize=13.sp,color=palette.onSurfaceVariant)
            Spacer(Modifier.width(12.dp))
            Text(label(current),Modifier.weight(1f),fontSize=14.sp,fontWeight=FontWeight.SemiBold,
                maxLines=1,overflow=TextOverflow.Ellipsis)
            Symbol(Mark.Down,palette.primary,16.dp)
        }
        DropdownMenu(expanded=opened,onDismissRequest={opened=false},containerColor=palette.surface) {
            for(item in items) DropdownMenuItem(text={Text(label(item),color=if(current==item)palette.primary else palette.onSurface)},
                onClick={opened=false;change(item)})
        }
    }
}

@Composable private fun NumberField(title:String,value:String,on:Boolean,modifier:Modifier,decimal:Boolean=false,
                                    change:(String)->Unit) {
    OutlinedTextField(value,{if(it.length<=10)change(it)},modifier=modifier,label={Text(title,maxLines=1)},
        singleLine=true,enabled=on,shape=RoundedCornerShape(12.dp),
        keyboardOptions=KeyboardOptions(keyboardType=if(decimal)KeyboardType.Decimal else KeyboardType.Number))
}

@Composable internal fun PictureScreen(studio:Studio,screen:Screen,wide:Boolean,download:()->Unit) {
    val pictures=studio.pictures
    val state by pictures.state.collectAsStateWithLifecycle()
    val d=state.draft
    val focus=LocalFocusManager.current
    val scroll=rememberScrollState()
    var chosen by rememberSaveable {mutableStateOf(ImageSlot.MAIN)}
    var more by rememberSaveable {mutableStateOf(false)}
    var files by rememberSaveable(d.mode) {mutableStateOf(false)}
    val pick=rememberLauncherForActivityResult(remember{SelectWeight()}) {uri->
        if(uri!=null) pictures.file(chosen,uri)
    }
    val active=state.running
    val on=!screen.busy && !active
    LaunchedEffect(active,state.detail) { if(!wide && (active || state.result.isNotEmpty())) scroll.scrollTo(0) }
    val result:@Composable ()->Unit={
        Panel {
            Row(verticalAlignment=Alignment.CenterVertically) {
                Heading("生成结果",Modifier.weight(1f))
                if(state.lastSeed!=null) TextButton(onClick={pictures.edit{it.copy(seed=state.lastSeed.toString())}},enabled=on) {
                    Text("复用种子")
                }
            }
            if(state.result.isNotBlank()) {
                val bitmap by produceState<androidx.compose.ui.graphics.ImageBitmap?>(null,state.result,state.detail,state.lastSeed) {
                    value=withContext(Dispatchers.IO) { BitmapFactory.decodeFile(state.result)?.asImageBitmap() }
                }
                bitmap?.let {image->
                    Image(image,contentDescription="本地生成的图片",modifier=Modifier.fillMaxWidth()
                        .heightIn(max=if(wide)480.dp else 390.dp).aspectRatio(image.width.toFloat()/image.height)
                        .clip(RoundedCornerShape(14.dp)),contentScale=ContentScale.Fit)
                }
                Hint(state.detail)
                OutlinedButton(studio::savePicture,Modifier.fillMaxWidth(),enabled=on) {Text("保存到相册")}
            } else if(!active) {
                Hint("选好模型并输入画面描述。图片在手机上生成，最近一次结果保存在应用内。")
            }
            if(active) {
                val fraction=state.ratio
                if(fraction==null) LinearProgressIndicator(Modifier.fillMaxWidth())
                else LinearProgressIndicator({fraction},Modifier.fillMaxWidth())
                Hint(state.status,color=palette.primary)
                OutlinedButton(studio::stop,Modifier.fillMaxWidth(),enabled=!screen.stopping) {
                    Text(if(screen.stopping)"正在停止" else "停止生成")
                }
            } else if(state.status=="已停止") Hint(state.status)
        }
    }
    val controls:@Composable ()->Unit={
        Panel {
            Row(Modifier.fillMaxWidth(),verticalAlignment=Alignment.CenterVertically,
                horizontalArrangement=Arrangement.SpaceBetween) {
                Heading("生图模型")
                TextButton(onClick=download,enabled=on) {
                    Symbol(Mark.Download,palette.primary,16.dp)
                    Spacer(Modifier.width(5.dp))
                    Text("搜索下载")
                }
            }
            Choice("类型",d.mode,PictureMode.entries,{it.label},on) {pictures.select(it)}
            val visible=if(files)listOf(ImageSlot.MAIN)+d.mode.extras else listOf(ImageSlot.MAIN)+d.mode.required
            for(slot in visible) {
                val file=d.files[slot]
                val label=d.mode.slotLabel(slot)
                Row(Modifier.fillMaxWidth(),verticalAlignment=Alignment.CenterVertically) {
                    Column(Modifier.weight(1f).clip(RoundedCornerShape(8.dp)).clickable(on) {
                        chosen=slot
                        try {pick.launch(arrayOf("*/*"))} catch(_:ActivityNotFoundException){studio.message("无法打开文件选择器")}
                    }.padding(vertical=5.dp)) {
                        Text(label,fontSize=13.sp,color=palette.onSurfaceVariant)
                        Text(file?.name?:"选择文件",fontSize=15.sp,color=palette.primary,
                            maxLines=2,overflow=TextOverflow.Ellipsis)
                    }
                    if(file!=null) Tool(Mark.X,"移除"+label,on){pictures.file(slot,null)}
                    else Tool(Mark.Upload,"选择"+label,on) {
                        chosen=slot
                        try {pick.launch(arrayOf("*/*"))} catch(_:ActivityNotFoundException){studio.message("无法打开文件选择器")}
                    }
                }
            }
            TextButton({files=!files},contentPadding=PaddingValues(0.dp)) {
                Text(if(files)"收起可选组件" else "可选组件与 LoRA"+if(d.files.keys.any {it!=ImageSlot.MAIN && it !in d.mode.required})" · 已配置" else "")
            }
            if(ImageSlot.LORA in d.files && files) NumberField("LoRA 强度",d.lora,on,Modifier.fillMaxWidth(),true) {s->pictures.edit {it.copy(lora=s)}}
            Hint(when(d.mode) {
                PictureMode.TURBO,PictureMode.TURBO_UNET -> "建议 1 至 4 步。CFG 为 1 时反向提示词不生效。"
                PictureMode.SD3 -> "可在上方的可选组件中添加 T5-XXL 编码器。"
                else -> "支持本地 GGUF 和 SafeTensors。请选择对应的生图权重。"
            })
        }
        Panel {
            Heading("画面描述")
            OutlinedTextField(d.prompt,{s->pictures.edit{it.copy(prompt=s.take(8000))}},Modifier.fillMaxWidth(),
                label={Text("提示词")},placeholder={Text("例如  a red fox under a starry sky, watercolor")},minLines=3,maxLines=8,
                shape=RoundedCornerShape(12.dp),enabled=on)
            OutlinedTextField(d.negative,{s->pictures.edit{it.copy(negative=s.take(8000))}},Modifier.fillMaxWidth(),
                label={Text("负面提示词 · 可选")},maxLines=4,shape=RoundedCornerShape(12.dp),enabled=on)
            Row(horizontalArrangement=Arrangement.spacedBy(10.dp)) {
                NumberField("宽度",d.width,on,Modifier.weight(1f)){s->pictures.edit {it.copy(width=s)}}
                NumberField("高度",d.height,on,Modifier.weight(1f)){s->pictures.edit {it.copy(height=s)}}
            }
            Row(horizontalArrangement=Arrangement.spacedBy(6.dp)) {
                for((w,h) in listOf(512 to 512,512 to 768,768 to 512)) {
                    FilterChip(d.width=="$w" && d.height=="$h",
                        {pictures.edit{it.copy(width=w.toString(),height=h.toString())}},
                        {Text("$w×$h",fontSize=12.sp,maxLines=1)},enabled=on)
                }
            }
            Choice("计算设备",d.device,PictureDevice.entries.filter{it!=PictureDevice.VULKAN||BuildConfig.IMAGE_VULKAN},
                {it.label},on){dev->pictures.edit {it.copy(device=dev)}}
            TextButton({more=!more},contentPadding=PaddingValues(0.dp)) {
                Text((if(more)"收起参数" else "更多参数")+"  ·  "+d.steps+" 步  ·  CFG "+d.cfg)
            }
            if(more) {
                Row(horizontalArrangement=Arrangement.spacedBy(10.dp)) {
                    NumberField("步数",d.steps,on,Modifier.weight(1f)){s->pictures.edit {it.copy(steps=s)}}
                    NumberField("CFG",d.cfg,on,Modifier.weight(1f),true){s->pictures.edit {it.copy(cfg=s)}}
                }
                NumberField("种子 · 留空随机",d.seed,on,Modifier.fillMaxWidth()){s->pictures.edit {it.copy(seed=s)}}
                Choice("采样",d.sampler,listOf("","euler","euler_a","heun","dpm++2m","dpm++2m_sde","lcm","ddim_trailing"),
                    {it.ifEmpty {"模型默认"}},on){s->pictures.edit {it.copy(sampler=s)}}
                Choice("调度",d.scheduler,listOf("","discrete","karras","exponential","ays","simple","sgm_uniform","lcm","flux","flux2"),
                    {it.ifEmpty {"模型默认"}},on){s->pictures.edit {it.copy(scheduler=s)}}
                NumberField("CPU 线程",d.threads,on,Modifier.fillMaxWidth()){s->pictures.edit {it.copy(threads=s)}}
                Row(verticalAlignment=Alignment.CenterVertically) {
                    Text("VAE 分块解码",Modifier.weight(1f))
                    Switch(d.tiled,{v->pictures.edit {it.copy(tiled=v)}},enabled=on)
                }
            }
            if(screen.loaded!=null) Hint("生成前会卸载聊天模型以释放内存，保留对话。")
            if(!active) {
                state.failure?.let {Hint(it,color=palette.error)}
                StarButton("生成图片",Modifier.fillMaxWidth(),enabled=on) {focus.clearFocus();studio.drawPicture()}
                Hint("请保持应用在前台。大模型可尝试量化权重、较低分辨率和分块解码。")
            }
        }
    }
    val gap=Arrangement.spacedBy(14.dp)
    if(wide) Row(Modifier.fillMaxSize().padding(horizontal=16.dp),horizontalArrangement=gap) {
        Column(Modifier.weight(1f).verticalScroll(scroll).padding(vertical=10.dp),verticalArrangement=gap) {controls()}
        Column(Modifier.weight(1f).verticalScroll(rememberScrollState()).padding(vertical=10.dp)) {result()}
    } else Column(Modifier.fillMaxSize().verticalScroll(scroll).padding(14.dp),verticalArrangement=gap) {
        if(active || state.result.isNotEmpty() || state.status=="已停止") result()
        controls()
    }
}
