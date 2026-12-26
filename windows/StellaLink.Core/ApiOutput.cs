using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;
using static StellaLink.Core.ApiJson;

namespace StellaLink.Core;

/// <summary>Decode model text incrementally. Stop words, hidden reasoning, and partial tags
/// are retained until unambiguous. Calls are delivered only after checking the entire response.</summary>
internal sealed class ApiOutput(ApiChat request,ToolFormat format,Action<string> write)
{
    private readonly StringBuilder answer=new(), call=new();
    private readonly string open=format==ToolFormat.Deep ? "<｜DSML｜ calls>" : "<tool_call>";
    private readonly string close=format==ToolFormat.Deep ? "</｜DSML｜ calls>" : "</tool_call>";
    private bool beginning=true,thinking,inside,plain;
    private string pending="",possible="";
    private int scan,depth;
    private bool quoted,escape;
    private int jsonStart=-1,jsonEnd=-1;
    internal List<ToolCall> Calls { get; }=[];
    internal string Content => answer.ToString();
    internal bool Stopped { get; private set; }

    private void Text(string value)
    {
        if (value.Length==0) return;
        if (answer.Length+value.Length>16<<20) throw new ApiFault(502,"answer_too_large","模型输出过长。");
        answer.Append(value);
        write(value);
    }
    internal void Push(string piece,bool final=false)
    {
        if (Stopped) return;
        pending+=piece;
        if (beginning)
        {
            var trimmed=pending.TrimStart();
            if (!final && trimmed.Length<7 && "<think>".StartsWith(trimmed,StringComparison.Ordinal))
            {
                if (trimmed.Length==0 && pending.Length>2048) pending="";
                return;
            }
            thinking=trimmed.StartsWith("<think>",StringComparison.Ordinal);
            beginning=false;
        }
        if (thinking)
        {
            var end=pending.IndexOf("</think>",StringComparison.Ordinal);
            if (end<0)
            {
                if (pending.Length>7) pending=pending[^7..];
                return;
            }
            pending=pending[(end+8)..];
            thinking=false;
        }
        int count=pending.Length,hold=0;
        foreach (string stop in request.Stops)
        {
            int at=pending.IndexOf(stop,StringComparison.Ordinal);
            if (at>=0) { Stopped=true; count=Math.Min(at,count); }
            if (!final) hold=Math.Max(hold,Suffix(pending,stop));
        }
        if (!Stopped) count-=hold;
        string text=pending[..count];
        pending=pending[count..];
        Split(text,final||Stopped);
    }

    internal void Complete()
    {
        Push("",true);
        request.Tools.Verify(Calls.Count);
    }

    private static int Suffix(string value,string marker)
    {
        for (int n=Math.Min(value.Length,marker.Length-1);n>0;n--)
            if (value.AsSpan(value.Length-n).SequenceEqual(marker.AsSpan(0,n))) return n;
        return 0;
    }

    private void Split(string value,bool final)
    {
        if (!request.Tools.Enabled || plain) { Text(value); return; }
        string incoming=possible+value;
        possible="";
        while (incoming.Length>0 || inside)
        {
            bool bare=format==ToolFormat.Llama;
            if (!inside)
            {
                if (bare)
                {
                    if (string.IsNullOrWhiteSpace(incoming) && !final && incoming.Length<4096) { possible=incoming;return; }
                    if (!incoming.TrimStart().StartsWith('{')) { plain=true;Text(incoming);return; }
                }
                else
                {
                    int index=incoming.IndexOf(open,StringComparison.Ordinal);
                    if (index<0)
                    {
                        int hold=final?0:Suffix(incoming,open);
                        Text(incoming[..(incoming.Length-hold)]);
                        possible=incoming[(incoming.Length-hold)..];
                        return;
                    }
                    Text(incoming[..index]);
                    incoming=incoming[(index+open.Length)..];
                }
                inside=true;
                call.Clear();
                scan=depth=0;
                quoted=escape=false;
                jsonStart=jsonEnd=-1;
            }
            call.Append(incoming);
            int end=-1;
            while (scan<call.Length)
            {
                char c=call[scan];
                if (jsonStart==-1 && !char.IsWhiteSpace(c)) jsonStart=c=='{' ? scan : -2;
                if (jsonStart>=0 && jsonEnd==-1)
                {
                    if (quoted)
                    {
                        if (escape) escape=false;
                        else if (c=='\\') escape=true;
                        else if (c=='"') quoted=false;
                    }
                    else if (c=='"') quoted=true;
                    else if (c is '{' or '[') depth++;
                    else if (c is '}' or ']' && --depth==0) jsonEnd=scan+1;
                    scan++;
                    if (bare && jsonEnd>=0) { end=jsonEnd; break; }
                    continue;
                }
                if (!bare && c=='<')
                {
                    int k=0;
                    while (k<close.Length && scan+k<call.Length && call[scan+k]==close[k]) k++;
                    if (k==close.Length) { end=scan; break; }
                    if (scan+k==call.Length) break;
                }
                scan++;
            }
            if (end<0)
            {
                if (final || call.Length>ArgumentLimit)
                {
                    plain=true;
                    Text((bare?"":open)+call);
                    call.Clear();
                }
                return;
            }
            int consumed=end+(bare?0:close.Length);
            string block=call.ToString(0,end).Trim();
            var parsed=ParseCalls(block);
            if (parsed.Count==0) Text((bare?"":open)+call.ToString(0,consumed));
            else
            {
                if (Calls.Count+parsed.Count>64) throw new ApiFault(502,"too_many_tool_calls","模型生成了过多调用。");
                Calls.AddRange(parsed);
            }
            incoming=call.ToString(consumed,call.Length-consumed);
            inside=false;
            call.Clear();
            if (bare && parsed.Count==0) { plain=true;Text(incoming);return; }
        }
    }

    private ToolCall Create(string name,string args)
    {
        if (!request.Tools.Accepts(name)) throw Invalid("未声明的函数。");
        using var parsed=Arguments(args);
        return new("call_"+Guid.NewGuid().ToString("N"),name,Json(parsed.RootElement));
    }

    private List<ToolCall> ParseCalls(string block)
    {
        if (block.Length>ArgumentLimit) return [];
        try
        {
            if (format==ToolFormat.Deep) return ParseDeep(block);
            if (format is ToolFormat.Xml or ToolFormat.Qwen4 && block.StartsWith("<function=",StringComparison.Ordinal))
                return [ParseXml(block)];
            using var body=Arguments(block);
            var root=body.RootElement;
            var property=format==ToolFormat.Llama?"parameters":"arguments";
            root.Only("name",property);
            var args=root.Field(property);
            return args.ValueKind==JsonValueKind.Object ? [Create(root.Str("name"),Json(args))] : [];
        }
        catch (Exception ex) when (ex is ApiFault or JsonException or ArgumentException or RegexMatchTimeoutException) { return []; }
    }

    private static HashSet<string> Types(JsonElement schema,string key)
    {
        HashSet<string> result=[];
        HashSet<string> seen=[];
        Stack<JsonElement> work=new();
        work.Push(schema.Field("properties").Field(key));
        while (work.TryPop(out var prop))
        {
            var type=prop.Field("type");
            if (type.ValueKind==JsonValueKind.String) result.Add(type.GetString()!);
            if (type.ValueKind==JsonValueKind.Array)
                foreach (var v in type.EnumerateArray()) result.Add(v.GetString()!);
            foreach (var field in new[]{"oneOf","anyOf","allOf"})
                if (prop.Field(field) is {ValueKind:JsonValueKind.Array} set)
                    foreach (var value in set.EnumerateArray()) work.Push(value);
            if (prop.Field("$ref") is { ValueKind:JsonValueKind.String } r && r.GetString() is string ptr &&
                ptr.StartsWith("#/",StringComparison.Ordinal) && seen.Add(ptr))
            {
                var p=schema;
                foreach (var part in ptr[2..].Split('/')) p=p.Field(part.Replace("~1","/").Replace("~0","~"));
                if (p.ValueKind==JsonValueKind.Object) work.Push(p);
            }
        }
        return result;
    }

    private static object Parameter(string raw,HashSet<string> types)
    {
        if (types.Contains("string") && !(raw=="null" && types.Contains("null"))) return raw;
        try
        {
            using var document=ApiJson.Parse(Encoding.UTF8.GetBytes(raw),false);
            var v=document.RootElement;
            var actual=v.ValueKind switch {
                JsonValueKind.True or JsonValueKind.False=>"boolean", JsonValueKind.Array=>"array", JsonValueKind.Object=>"object",
                JsonValueKind.Number=>types.Contains("integer") && v.GetDouble()%1==0 ? "integer" : "number",
                JsonValueKind.Null=>"null",_=>"string"
            };
            if (types.Count!=0 && !types.Contains(actual)) throw Invalid("参数类型不符。");
            return v.Clone();
        }
        catch (ApiFault) when (types.Count==0) { return raw; }
    }

    private ToolCall ParseXml(string block)
    {
        int at=block.IndexOf('>');
        if (at<=10 || !block.EndsWith("</function>",StringComparison.Ordinal)) throw Invalid("无效调用。");
        string name=block[10..at];
        if (!request.Tools.Definitions.TryGetValue(name,out var f)) throw Invalid("未知函数。");
        var rest=block.AsSpan(at+1,block.Length-at-12).Trim();
        Dictionary<string,object> args=[];
        while (!rest.IsEmpty)
        {
            if (!rest.StartsWith("<parameter=")) throw Invalid("无效参数。");
            int h=rest.IndexOf('>'),end=rest.IndexOf("</parameter>");
            if (h<=11 || end<=h) throw Invalid("无效参数。");
            string key=rest[11..h].ToString();
            ToolPolicy.ValidateKey(key,format);
            var raw=rest[(h+1)..end];
            if (raw.StartsWith("\n")) raw=raw[1..];
            if (raw.EndsWith("\n")) raw=raw[..^1];
            if (!args.TryAdd(key,Parameter(raw.ToString(),Types(f.Schema,key)))) throw Invalid("参数名重复。");
            rest=rest[(end+12)..].Trim();
        }
        return Create(name,Json(args));
    }

    private static readonly Regex Invoke=new("\\G<｜DSML｜ invoke name=\"([A-Za-z0-9_./:-]{1,128})\">",
        RegexOptions.CultureInvariant,TimeSpan.FromSeconds(1));
    private static readonly Regex Argument=new("\\G<｜DSML｜ parameter name=\"([^\"<>\\r\\n]{1,100})\" string=\"(true|false)\">",
        RegexOptions.CultureInvariant,TimeSpan.FromSeconds(1));
    private List<ToolCall> ParseDeep(string block)
    {
        const string endParam="</｜DSML｜ parameter>",endCall="</｜DSML｜ invoke>";
        List<ToolCall> result=[];
        int pos=0;
        void Space() { while (pos<block.Length && char.IsWhiteSpace(block[pos])) pos++; }
        while (pos<block.Length)
        {
            var head=Invoke.Match(block,pos);
            if (!head.Success) throw Invalid("无效调用。");
            pos+=head.Length;
            Space();
            Dictionary<string,object> args=[];
            while (!block.AsSpan(pos).StartsWith(endCall))
            {
                var p=Argument.Match(block,pos);
                if (!p.Success) throw Invalid("无效参数。");
                pos+=p.Length;
                int end=block.IndexOf(endParam,pos,StringComparison.Ordinal);
                if (end<pos) throw Invalid("参数未闭合。");
                string text=block[pos..end];
                object value=text;
                if (p.Groups[2].Value=="false")
                {
                    using var parsed=ApiJson.Parse(Encoding.UTF8.GetBytes(text),false);
                    value=parsed.RootElement.Clone();
                }
                if (!args.TryAdd(p.Groups[1].Value,value)) throw Invalid("重复的函数参数。");
                pos=end+endParam.Length;
                Space();
            }
            pos+=endCall.Length;
            Space();
            result.Add(Create(head.Groups[1].Value,Json(args)));
        }
        return result;
    }
}
