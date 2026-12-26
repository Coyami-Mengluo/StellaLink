using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;
using static StellaLink.Core.ApiJson;

namespace StellaLink.Core;

internal enum ToolFormat { Qwen, Xml, Qwen4, Llama, Deep, Generic }

internal sealed record ToolDefinition(string Name,string Description,JsonElement Schema)
{
    internal object Definition => new {name=Name,description=Description,parameters=Schema};
}

internal sealed record ToolPolicy(Dictionary<string,ToolDefinition> Definitions,string Choice,string? Selected,bool Parallel)
{
    internal bool Enabled => Choice != "none" && Definitions.Count>0;
    internal bool Required => Choice=="required";
    internal bool Accepts(string name) => Enabled && (Selected==null || name==Selected) && Definitions.ContainsKey(name);
    internal static bool ValidName(string name) => name.Length is >=1 and <=128 &&
        name.All(c=>char.IsAsciiLetterOrDigit(c) || c is '_' or '.' or '/' or ':' or '-');
    internal static ToolFormat ForModel(ModelInfo model) => model.Chat switch {
        10=>ToolFormat.Qwen4, 8=>ToolFormat.Deep, 2=>ToolFormat.Llama,
        _ when model.Architecture is 10 or 11=>ToolFormat.Xml,
        0=>ToolFormat.Qwen, _ when model.Architecture is 0 or 1 or 3 or 4=>ToolFormat.Qwen,
        _=>ToolFormat.Generic
    };
    internal void Verify(int calls)
    {
        if (Required && calls==0) throw new ApiFault(502,"tool_choice_not_satisfied","模型没有生成指定的有效调用，请尝试其他模型或增加输出上限。");
        if (!Parallel && calls>1) throw new ApiFault(502,"parallel_tool_calls_not_satisfied","模型生成了多个调用。");
    }

    internal static ToolPolicy Read(JsonElement data)
    {
        var definitions=new Dictionary<string,ToolDefinition>(StringComparer.Ordinal);
        var tools=data.Field("tools");
        if (!tools.Missing())
        foreach (var tool in tools.Items("tools",0,128))
        {
            if (tool.Str("type")!="function") throw Invalid("仅支持 function 工具。");
            var f=tool.Field("function");
            string name=f.Str("name");
            if (!ValidName(name) || definitions.ContainsKey(name)) throw Invalid("函数名无效或重复。");
            string desc=f.Field("description").Missing() ? "" : f.Str("description");
            if (desc.Length>8192) throw Invalid("工具描述超过 8192 字符。");
            _=f.Flag("strict"); // Accepted as an annotation. This engine has no grammar-constrained decoding.
            var schema=f.Field("parameters");
            if (schema.Missing()) schema=JsonSerializer.SerializeToElement(new {type="object",properties=new {}});
            if (schema.ValueKind!=JsonValueKind.Object || Json(schema).Length>ArgumentLimit)
                throw Invalid("参数 Schema 必须为不超过 65536 字符的对象。");
            ValidateSchema(schema);
            definitions.Add(name,new(name,desc,schema.Clone()));
        }
        var option=data.Field("tool_choice");
        string? selected=null;
        string choice;
        if (option.Missing()) choice=definitions.Count==0 ? "none" : "auto";
        else if (option.ValueKind==JsonValueKind.String) choice=option.GetString()!;
        else
        {
            option.Only("type","function");
            option.Field("function").Only("name");
            selected=option.Field("function").Str("name");
            if (option.Str("type")!="function" || !definitions.ContainsKey(selected))
                throw Invalid("指定的函数必须在 tools 中定义。");
            choice="required";
        }
        if (choice is not ("auto" or "none" or "required") || definitions.Count==0 && choice!="none")
            throw Invalid("tool_choice 无效或缺少工具。");
        return new(definitions,choice,selected,data.Flag("parallel_tool_calls",true));
    }

    // Validate schema shape only. References are data, never instructions to make a request.
    private static void ValidateSchema(JsonElement schema)
    {
        static bool Known(JsonElement v) => v.ValueKind==JsonValueKind.String &&
            v.GetString() is "object" or "array" or "integer" or "number" or "boolean" or "string" or "null";
        var work=new Stack<JsonElement>();
        work.Push(schema);
        while (work.TryPop(out var node))
        {
            if (node.ValueKind is JsonValueKind.True or JsonValueKind.False) continue;
            if (node.ValueKind!=JsonValueKind.Object) throw Invalid("子 Schema 应为对象或布尔值。");
            foreach (var field in node.EnumerateObject())
            {
                var v=field.Value;
                switch (field.Name)
                {
                    case "type":
                        if (!Known(v) && (v.ValueKind!=JsonValueKind.Array || v.GetArrayLength()==0 || !v.EnumerateArray().All(Known)))
                            throw Invalid("Schema type 无效。");
                        break;
                    case "properties": case "$defs": case "definitions": case "dependentSchemas": case "patternProperties":
                        if (v.ValueKind!=JsonValueKind.Object) throw Invalid("Schema 属性必须为对象。");
                        foreach (var child in v.EnumerateObject()) work.Push(child.Value);
                        break;
                    case "required":
                        if (v.Items("required").Any(x=>x.ValueKind!=JsonValueKind.String)) throw Invalid("required 需要字符串数组。");
                        break;
                    case "$ref": case "$dynamicRef": case "$schema": case "$id": case "$anchor": case "$dynamicAnchor":
                        if (v.ValueKind!=JsonValueKind.String) throw Invalid("Schema 引用需要字符串。");
                        break;
                    case "items" when v.ValueKind==JsonValueKind.Array:
                    case "oneOf": case "anyOf": case "allOf": case "prefixItems":
                        foreach (var child in v.Items(field.Name,field.Name=="items"?0:1)) work.Push(child);
                        break;
                    case "items": case "additionalProperties": case "unevaluatedProperties": case "additionalItems":
                    case "unevaluatedItems": case "contains": case "propertyNames": case "if": case "then": case "else": case "not":
                        work.Push(v); break;
                }
            }
        }
    }

    internal static void ValidateKey(string name,ToolFormat format)
    {
        if (name.Length is <1 or >100 || name.IndexOfAny(['<','>','\n','\r'])>=0 || format==ToolFormat.Deep && name.Contains('"'))
            throw Invalid("工具参数名包含不支持的字符。");
    }

    internal static string Render(ToolCall call,ToolFormat format)
    {
        using var args=Arguments(call.Arguments);
        var obj=args.RootElement;
        if (format==ToolFormat.Llama) return Json(new {name=call.Name,parameters=obj});
        if (format is ToolFormat.Qwen or ToolFormat.Generic)
            return "<tool_call>\n"+Json(new{name=call.Name,arguments=obj})+"\n</tool_call>";
        bool deep=format==ToolFormat.Deep;
        var result=new StringBuilder(deep ? $"<｜DSML｜ invoke name=\"{call.Name}\">\n" :
            $"<tool_call>\n<function={call.Name}>\n");
        foreach (var field in obj.EnumerateObject())
        {
            ValidateKey(field.Name,format);
            bool literal=field.Value.ValueKind==JsonValueKind.String;
            var value=literal?field.Value.GetString():Json(field.Value);
            result.Append(deep ? $"<｜DSML｜ parameter name=\"{field.Name}\" string=\"{(literal?"true":"false")}\">{value}</｜DSML｜ parameter>\n" :
                $"<parameter={field.Name}>\n{value}\n</parameter>\n");
        }
        return result.Append(deep ? "</｜DSML｜ invoke>" : "</function>\n</tool_call>").ToString();
    }

    internal Prompt Encode(ApiChat chat,ModelInfo model)
    {
        var format=ForModel(model);
        bool special=Definitions.Count>0 || chat.Messages.Any(m=>m.Calls.Count!=0);
        if (!special)
            return Prompt.Encode(model,chat.Messages.Select(m=>new Turn(m.Role=="user",m.Text)).ToArray(),false,chat.System);
        var instructions=new StringBuilder();
        string qwen4Intro="";
        if (Enabled)
        {
            instructions.Append("# Tools\n\nAvailable function definitions\n");
            if (format!=ToolFormat.Deep) instructions.Append("<tools>\n");
            foreach (var definition in Definitions.Values.Where(d=>Accepts(d.Name)))
            {
                var props=definition.Schema.Field("properties");
                if (format is ToolFormat.Qwen4 or ToolFormat.Xml or ToolFormat.Deep && props.ValueKind==JsonValueKind.Object)
                    foreach (var property in props.EnumerateObject()) ValidateKey(property.Name,format);
                var f=definition.Definition;
                instructions.Append(Json(format==ToolFormat.Deep ? f : new {type="function",function=f})).Append('\n');
            }
            if (format!=ToolFormat.Deep) instructions.Append("</tools>\n\n");
            instructions.Append(format switch {
                ToolFormat.Llama => "For a function call, output a JSON object with name and parameters.\n{\"name\":\"FUNCTION_NAME\",\"parameters\":{\"ARGUMENT_NAME\":\"VALUE\"}}\nUse actual values.\n",
                ToolFormat.Xml or ToolFormat.Qwen4 => "To call a function, output <tool_call>\n<function=FUNCTION_NAME>\n<parameter=PARAMETER_NAME>\nVALUE\n</parameter>\n</function>\n</tool_call>. Include every required parameter. Object and array values are JSON, string values are literal text. Use one parameter block per argument and one tool_call block per call.\n",
                ToolFormat.Deep => "To call tools, emit <｜DSML｜ calls>\n<｜DSML｜ invoke name=\"FUNCTION_NAME\">\n<｜DSML｜ parameter name=\"ARGUMENT_NAME\" string=\"true\">STRING_VALUE</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>. Use one invoke per call. For non-string values set string=\"false\" and write JSON.\n",
                _ => "To call a function, output a JSON object inside <tool_call> and </tool_call>.\n<tool_call>\n{\"name\":\"FUNCTION_NAME\",\"arguments\":{\"ARGUMENT_NAME\":\"VALUE\"}}\n</tool_call>\nUse one block per call.\n"
            });
            if (format==ToolFormat.Qwen4) { qwen4Intro=instructions.ToString().TrimEnd(); instructions.Clear(); }
            instructions.Append("Only call a listed function. After receiving tool results, answer the user's question using those results.\n");
            if (Required) instructions.Append("For this response you MUST call ").Append(Selected??"at least one available function")
                .Append(". Do not fabricate a tool result.\n");
            if (!Parallel) instructions.Append("Call at most one function in this response.\n");
        }
        else instructions.Append("For this response do not call any tools. Answer using the available conversation and tool results.");
        string system=string.Join("\n\n",new[]{chat.System,instructions.ToString().TrimEnd()}.Where(t=>t.Length!=0));
        List<Turn> turns=[];
        bool wasTool=false;
        foreach (var m in chat.Messages)
        {
            if (m.Role=="tool")
            {
                if (format is ToolFormat.Llama or ToolFormat.Qwen4)
                    turns.Add(new Turn(true,m.Text+(format==ToolFormat.Qwen4?"\n":"")) { ResultRole=format==ToolFormat.Llama?"ipython":"tool" });
                else
                {
                    string result=format==ToolFormat.Deep?"<tool_result>"+m.Text+"</tool_result>" : "<tool_response>\n"+m.Text+"\n</tool_response>";
                    if (wasTool) turns[^1]=new Turn(true,turns[^1].Text+(format==ToolFormat.Deep?"\n\n":"\n")+result);
                    else turns.Add(new(true,result));
                }
            }
            else if (m.Role=="assistant")
            {
                var content=Reply.Parse(m.Text,false,false).Body;
                string calls=string.Join(format==ToolFormat.Qwen4?"":"\n",m.Calls.Select(c=>Render(c,format)));
                if (calls.Length!=0 && format==ToolFormat.Deep) calls="<｜DSML｜ calls>\n"+calls+"\n</｜DSML｜ calls>";
                turns.Add(new(false,string.Join(format==ToolFormat.Qwen4?"":"\n",new[]{content,calls}.Where(s=>s.Length>0))));
            }
            else turns.Add(new(true,m.Text));
            wasTool=m.Role=="tool";
        }
        return Prompt.EncodeTools(model,turns,system,qwen4Intro);
    }
}
