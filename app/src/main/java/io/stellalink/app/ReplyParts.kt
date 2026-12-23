package io.stellalink.app

internal data class ReplyParts(val thought:String?,val body:String,val complete:Boolean)

private const val openThought="<think>"
private const val closeThought="</think>"

/** Parse only a leading reasoning block. Keep the role of the original turn
 * when settings change or a partial response is restored from history. */
internal fun Turn.replyParts(live:Boolean=false):ReplyParts {
    if(user) return ReplyParts(null,text,true)
    val raw=text.trimStart()
    val opening=raw.startsWith(openThought)
    if(!opening && (live || thinking) && raw.isNotEmpty() && openThought.startsWith(raw))
        return ReplyParts("","",false)
    if(!thinking && !opening) return ReplyParts(null,raw,true)
    val first=if(opening) openThought.length else 0
    val boundary=raw.indexOf(closeThought,first)
    if(boundary>=0) {
        val thought=raw.substring(first,boundary).trim().takeIf{it.isNotEmpty()}
        return ReplyParts(thought,raw.substring(boundary+closeThought.length).trimStart(),true)
    }
    // The tokenizer or a byte fallback may split a delimiter across callbacks.
    var end=raw.length
    for(i in minOf(end-first,closeThought.length-1) downTo 1) {
        if(raw.regionMatches(end-i,closeThought,0,i)) {end-=i;break}
    }
    return ReplyParts(raw.substring(first,end).trim(),"",false)
}
