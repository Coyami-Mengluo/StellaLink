using System.Text;
using System.Text.Encodings.Web;
using System.Text.Json;
using System.Text.RegularExpressions;
using static StellaLink.Core.ApiJson;

namespace StellaLink.Core;

internal sealed class ApiFault(int status,string code,string reason) : Exception(reason)
{
    internal int Status => status;
    internal string Code => code;
    internal object Body => new { error = new { message = Message, code, param = (string?)null,
        type = status switch { 401=>"authentication_error",429=>"rate_limit_error",>=500=>"server_error",_=>"invalid_request_error" } } };
    internal static ApiFault Busy() => new(429,"engine_busy","推理任务繁忙，请稍后重试。");
    internal static ApiFault Unavailable() => new(503,"unavailable","模型服务已停止。");
}

internal static class ApiJson
{
    internal const int BodyLimit = 8 << 20, ArgumentLimit = 65536;
    internal static readonly JsonSerializerOptions Compact = new() { Encoder=JavaScriptEncoder.UnsafeRelaxedJsonEscaping,MaxDepth=72 };
    internal static string Json(object value) => JsonSerializer.Serialize(value,Compact);
    internal static ApiFault Invalid(string why) => new(400,"invalid_request",why);
    internal static JsonElement Field(this JsonElement item,string name) =>
        item.ValueKind==JsonValueKind.Object && item.TryGetProperty(name,out var field) ? field : default;
    internal static bool Missing(this JsonElement item) => item.ValueKind is JsonValueKind.Null or JsonValueKind.Undefined;
    internal static string Str(this JsonElement item,string name) => item.Field(name) is { ValueKind:JsonValueKind.String } field ?
        field.GetString()! : throw Invalid(name+" 必须为字符串。");
    internal static bool Flag(this JsonElement item,string name,bool fallback=false) => item.Field(name).ValueKind switch {
        JsonValueKind.True=>true, JsonValueKind.False=>false, JsonValueKind.Null or JsonValueKind.Undefined=>fallback,
        _=>throw Invalid(name+" 必须为布尔值。")
    };
    internal static IEnumerable<JsonElement> Items(this JsonElement item,string label,int min=0,int max=int.MaxValue)
    {
        if (item.ValueKind!=JsonValueKind.Array || item.GetArrayLength()<min || item.GetArrayLength()>max)
            throw Invalid(label+" 必须为符合长度要求的数组。");
        return item.EnumerateArray();
    }
    internal static void Only(this JsonElement obj, params string[] names)
    {
        if (obj.ValueKind!=JsonValueKind.Object || obj.EnumerateObject().Any(p=>!names.Contains(p.Name)))
            throw Invalid("对象包含不支持的字段。");
    }

    internal static JsonDocument Parse(ReadOnlyMemory<byte> bytes, bool requireObject=true)
    {
        if (bytes.Length>BodyLimit) throw new ApiFault(413,"request_too_large","请求体超过 8 MiB。");
        JsonDocument? document=null;
        int nodes=0;
        void Validate(JsonElement v)
        {
            if (++nodes>262144) throw Invalid("JSON 值数量超过 262144。");
            switch(v.ValueKind)
            {
                case JsonValueKind.Object:
                    HashSet<string> names=new(StringComparer.Ordinal);
                    foreach (var property in v.EnumerateObject())
                    {
                        if (property.Name.Length>100 || !names.Add(property.Name)) throw Invalid("字段名重复或过长。");
                        Validate(property.Value);
                    }
                    break;
                case JsonValueKind.Array:
                    foreach (var item in v.EnumerateArray()) Validate(item);
                    break;
                case JsonValueKind.Number:
                    if (v.GetRawText().Length>128 || !v.TryGetDouble(out double n) || !double.IsFinite(n)) throw Invalid("数字超出范围。");
                    break;
                case JsonValueKind.String: _=v.GetString(); break;
            }
        }
        try
        {
            document=JsonDocument.Parse(bytes,new JsonDocumentOptions {MaxDepth=64});
            if (requireObject && document.RootElement.ValueKind!=JsonValueKind.Object) throw Invalid("需要 JSON 对象。");
            Validate(document.RootElement);
            return document;
        }
        catch (ApiFault) { document?.Dispose(); throw; }
        catch (Exception e) when (e is JsonException or InvalidOperationException or FormatException)
        {
            document?.Dispose();
            throw Invalid("需要有效的 UTF-8 JSON，最多嵌套 64 层。");
        }
    }

    internal static JsonDocument Arguments(string text)
    {
        if (text.Length>ArgumentLimit) throw Invalid("函数参数超过 65536 字符。");
        return Parse(Encoding.UTF8.GetBytes(text));
    }
}

internal sealed record ToolCall(string Id,string Name,string Arguments)
{
    internal object Wire => new { id=Id,type="function",function=new { name=Name,arguments=Arguments } };
    internal object Delta(int index) => new { index,id=Id,type="function",function=new { name=Name,arguments=Arguments } };
}
internal sealed record ApiMessage(string Role,string Text,List<ToolCall> Calls);
internal sealed record ApiChat(List<ApiMessage> Messages,string System, ToolPolicy Tools,bool Streaming,bool IncludeUsage,
    string[] Stops,Sampling Sample)
{
    internal static ApiChat Parse(ReadOnlyMemory<byte> bytes,string model,Sampling defaults,int context)
    {
        using var document = ApiJson.Parse(bytes);
        var data=document.RootElement;
        double? Number(string name) => data.Field(name).ValueKind switch {
            JsonValueKind.Null or JsonValueKind.Undefined=>null,JsonValueKind.Number=>data.Field(name).GetDouble(),
            _=>throw Invalid(name+" 必须为数字。")
        };
        int? Integer(string name,int minimum)
        {
            if (Number(name) is not double n) return null;
            if (n<minimum || n>int.MaxValue || (int)n!=n) throw Invalid(name+" 超出整数范围。");
            return (int)n;
        }

        if (data.Str("model")!=model) throw new ApiFault(404,"model_not_found","请使用 /v1/models 返回的模型 ID。");
        if ((Integer("n",1)??1)!=1) throw Invalid("每次只能生成一个回答。");
        if (new[]{"functions","function_call","logit_bias","audio","prediction"}.Any(k=>!data.Field(k).Missing()) ||
            data.Flag("logprobs") || data.Flag("store") || (Number("frequency_penalty")??0)!=0 ||
            (Number("presence_penalty")??0)!=0 || !data.Field("response_format").Missing() &&
            data.Field("response_format").Str("type")!="text")
            throw Invalid("不支持旧版函数参数、音频、存储、惩罚或结构化输出。");
        var tools=ToolPolicy.Read(data);
        List<ApiMessage> history=[];
        List<string> system=[];
        HashSet<string> ids=new(StringComparer.Ordinal);
        List<string> pending=[];
        Dictionary<string,ApiMessage> responses=new(StringComparer.Ordinal);
        foreach (var row in data.Field("messages").Items("messages",1,4096))
        {
            var role=row.Str("role");
            if (!row.Field("function_call").Missing()) throw Invalid("请使用 tool_calls。");
            if (role!="assistant" && !row.Field("tool_calls").Missing()) throw Invalid("仅 assistant 可以包含 tool_calls。");
            if (role!="tool" && !row.Field("tool_call_id").Missing()) throw Invalid("仅 tool 可以包含 tool_call_id。");
            if (pending.Count != 0 && role!="tool") throw Invalid("必须先提供完整的工具结果。");
            List<ToolCall> calls=[];
            if (!row.Field("tool_calls").Missing())
                foreach (var raw in row.Field("tool_calls").Items("tool_calls",1,64))
                {
                    string id=raw.Str("id");
                    if (id.Length is <1 or >128 || id.Any(c=>char.IsControl(c)||char.IsWhiteSpace(c)) || !ids.Add(id) ||
                        raw.Str("type")!="function") throw Invalid("工具调用 ID 重复或格式无效。");
                    var fn=raw.Field("function");
                    string name=fn.Str("name"), args=fn.Str("arguments");
                    if (!ToolPolicy.ValidName(name)) throw Invalid("函数名无效。");
                    using var arguments=Arguments(args);
                    calls.Add(new(id,name,args));
                    pending.Add(id);
                }
            var content=row.Field("content");
            string text=content.ValueKind switch {
                JsonValueKind.String => content.GetString()!,
                JsonValueKind.Array => string.Concat(content.EnumerateArray().Select(p=>p.Str("type")=="text" ?
                    p.Str("text") : throw Invalid("仅支持纯文本消息。"))),
                _ when content.Missing() && calls.Count>0 => "",
                _ => throw Invalid("消息需要文本。")
            };
            var message=new ApiMessage(role,text,calls);
            switch (role)
            {
                case "system": case "developer":
                    if (history.Count>0) throw Invalid("系统指令必须放在消息开头。");
                    if (!string.IsNullOrWhiteSpace(text)) system.Add(text);
                    break;
                case "user": case "assistant":
                    if (string.IsNullOrWhiteSpace(text) && calls.Count==0) throw Invalid("消息不能为空。");
                    history.Add(message);
                    break;
                case "tool":
                    var id=row.Str("tool_call_id");
                    if (!pending.Contains(id) || !responses.TryAdd(id,message)) throw Invalid("工具结果 ID 无效或重复。");
                    if (pending.Count==responses.Count)
                    {
                        foreach (string wanted in pending) history.Add(responses[wanted]);
                        pending.Clear(); responses.Clear();
                    }
                    break;
                default: throw Invalid("不支持此消息角色。");
            }
        }
        if (pending.Count!=0 || !history.Any(m=>m.Role=="user") || history[^1].Role is not ("user" or "tool"))
            throw Invalid("需要用户消息，并以提问或完整的工具结果结束。");
        double temperature=Number("temperature")??defaults.Temperature, topP=Number("top_p")??defaults.TopP;
        if (temperature is <0 or >2 || topP is <0 or >1) throw Invalid("temperature 或 top_p 超出范围。");
        int? a=Integer("max_tokens",1),b=Integer("max_completion_tokens",1);
        if (a!=null && b!=null) throw Invalid("请只指定一个输出上限。");
        int limit=Math.Min(a??b??context-1,defaults.Limit==0 ? context-1 : Math.Min(defaults.Limit,context-1));
        var sample=new Sampling(limit,(float)temperature,(float)topP,unchecked((uint)(Integer("seed",int.MinValue)??Random.Shared.Next())));
        bool streaming=data.Flag("stream");
        var options=data.Field("stream_options");
        if (!options.Missing() && (!streaming || options.ValueKind!=JsonValueKind.Object)) throw Invalid("stream_options 需要流式模式。");
        var stop=data.Field("stop");
        string[] stops=stop.Missing()?[]:stop.ValueKind==JsonValueKind.String?[stop.GetString()!]:
            stop.Items("stop",0,4).Select(v=>v.ValueKind==JsonValueKind.String ? v.GetString()! : throw Invalid("停止词需要字符串。")).ToArray();
        if (stops.Any(s=>s.Length is <1 or >256)) throw Invalid("每个停止词需要 1 到 256 个字符。");
        return new(history,string.Join("\n\n",system),tools,streaming,options.Flag("include_usage"),stops,sample);
    }
}
