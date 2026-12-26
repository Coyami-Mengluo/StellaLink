package io.stellalink.app

import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

internal data class Results(
    val hub:Hub=Hub.MS, val query:String="", val gguf:Boolean=true, val latest:Boolean=false,
    val submitted:String="", val items:List<Repo> = emptyList(), val next:String?=null,
    val total:Int?=null, val repo:Repo?=null, val files:List<ChoiceFile> = emptyList(),
    val filter:String="", val working:Boolean=false, val error:String?=null, val images:Boolean=false
)

/** Search is only initiated by a user action. Never pre-fetch using chat or clipboard text. */
internal class Discover:ViewModel() {
    private val mutable=MutableStateFlow(Results())
    val state=mutable.asStateFlow()
    private var job:Job?=null
    private var client:HubClient?=null
    private fun stop() {
        job?.cancel()
        job=null
        client?.let { old -> Thread({ runCatching{old.cancel()} },"cancel-repository-request").start() }
        client=null
    }
    private fun request(initial:Results,read:(HubClient)->Results) {
        stop()
        val http=HubClient()
        client=http
        mutable.value=initial.copy(working=true,error=null)
        job=viewModelScope.launch {
            try {
                val result=withContext(Dispatchers.IO) { read(http) }
                if(client===http) mutable.value=result.copy(working=false,error=null)
            } catch(e:CancellationException) {
                throw e
            } catch(e:Exception) {
                if(client===http) mutable.update {it.copy(working=false,error=networkError(e))}
            } finally {
                if(client===http) client=null
            }
        }
    }
    fun edit(value:String) {
        val v=value.take(512)
        val current=mutable.value
        if(v==current.query) return
        configure(query=v)
    }
    fun configure(query:String=state.value.query,hub:Hub=state.value.hub,gguf:Boolean=state.value.gguf,
                  latest:Boolean=state.value.latest, images:Boolean=state.value.images) {
        stop()
        mutable.value=Results(hub,query,gguf,latest,images=images)
    }
    fun imageMode(images:Boolean) {
        if(images!=state.value.images) configure(gguf=!images,images=images)
    }
    fun search(more:Boolean=false) {
        val s=mutable.value
        val query=s.query.trim()
        if(query.isEmpty()) return
        val direct=try {Repo.direct(query,s.hub)} catch(e:Exception) {
            mutable.value=s.copy(error=networkError(e))
            return
        }
        if(direct!=null) {
            open(direct)
            return
        }
        val start=if(more) s else Results(s.hub,s.query,s.gguf,s.latest,query,images=s.images)
        val cursor=if(more) s.next ?: return else null
        request(start) { http ->
            val result=http.search(s.hub,query,s.gguf,s.latest,cursor)
            start.copy(items=(start.items+result.items).distinctBy{it.id},
                next=result.next?.takeUnless{it==cursor},total=result.total)
        }
    }
    fun open(repo:Repo) {
        val start=mutable.value.copy(hub=repo.hub,repo=repo,files=emptyList(),filter="")
        request(start) { http -> start.copy(files=http.files(repo,start.images)) }
    }
    fun back() {
        stop()
        mutable.update { it.copy(repo=null,files=emptyList(),filter="",working=false,error=null) }
    }
    fun filter(value:String) {mutable.update{it.copy(filter=value.take(180))}}
    fun retry() {
        val s=mutable.value
        if(s.repo!=null) open(s.repo) else search(s.next!=null)
    }
    fun cancel() {
        stop()
        mutable.update {it.copy(working=false,error="已停止请求")}
    }
    override fun onCleared() { stop() }
}
