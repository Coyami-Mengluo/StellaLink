using System.Globalization;
using System.Text;
using System.Text.RegularExpressions;

namespace StellaLink.Core;

public sealed record Turn(bool User, string Text, string? Thought = null, string? Note = null)
{
    internal string? ResultRole { get; init; }
}

public sealed record Reply(string? Thought, string Body, bool Complete)
{
    public static Reply Parse(string text, bool thinking, bool live)
    {
        const string start = "<think>", end = "</think>";
        string raw = text.TrimStart();
        bool opening = raw.StartsWith(start, StringComparison.Ordinal);
        if (!opening && (live || thinking) && start.StartsWith(raw, StringComparison.Ordinal))
            return new("", "", false);
        if (!thinking && !opening) return new(null, raw, true);
        int first = opening ? start.Length : 0;
        int split = raw.IndexOf(end, first, StringComparison.Ordinal);
        if (split >= 0)
        {
            string thought = raw[first..split].Trim();
            return new(thought.Length == 0 ? null : thought, raw[(split + end.Length)..].TrimStart(), true);
        }
        string rest = raw[first..];
        for (int n = Math.Min(rest.Length, end.Length - 1); n > 0; n--)
            if (rest.AsSpan().EndsWith(end.AsSpan(0, n), StringComparison.Ordinal))
                return new(rest[..^n].Trim(), "", false);
        return new(rest.Trim(), "", false);
    }
}

/// <summary>Template controls are negative cuts, never recognized in user text.</summary>
public sealed record Prompt(byte[] Bytes, int[] Cuts)
{
    private const string Qwen = @"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+";
    private const string Gpt = @"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";
    private static Regex Pattern(string pattern) => new(pattern, RegexOptions.CultureInvariant, TimeSpan.FromSeconds(2));
    private static readonly Regex[] Rules = [
        Pattern(Qwen), Pattern(Qwen.Replace(@"\p{N}|", @"\p{N}{1,3}|")), Pattern(Gpt),
        Pattern(@"[\s\S]+"), Pattern(Qwen), Pattern(@"\p{N}|" + Gpt.Replace(@" ?\p{N}+|", "")),
        Pattern(@"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")
    ];

    // .NET regex categories operate on UTF-16 code units. Match one representative
    // per supplementary scalar, then slice the original text at the mapped offsets.
    private static string ScalarView(string text, out int[]? offsets)
    {
        offsets = null;
        if (!text.Any(char.IsSurrogate)) return text;
        var view = new StringBuilder(text.Length);
        offsets = new int[text.Length + 1];
        int p = 0;
        foreach (var r in text.EnumerateRunes())
        {
            offsets[view.Length] = p;
            p += r.Utf16SequenceLength;
            view.Append(r.IsBmp ? (char)r.Value : Rune.IsLetter(r) ? '字' : Rune.IsNumber(r) ? '0'
                : Rune.GetUnicodeCategory(r) is UnicodeCategory.NonSpacingMark or UnicodeCategory.SpacingCombiningMark
                    or UnicodeCategory.EnclosingMark ? '\u0300' : '☆');
        }
        offsets[view.Length] = p;
        return view.ToString();
    }

    private static readonly Regex ToolMarkers = Pattern("<tool_call>|</tool_call>|<tool_response>|</tool_response>|｜DSML｜");
    public static Prompt Encode(ModelInfo model, IReadOnlyList<Turn> turns, bool thinking = false, string system = "") =>
        EncodeCore(model,turns,thinking,system,false,"");
    internal static Prompt EncodeTools(ModelInfo model,IReadOnlyList<Turn> turns,string system,string intro) =>
        EncodeCore(model,turns,false,system,true,intro);
    private static Prompt EncodeCore(ModelInfo model,IReadOnlyList<Turn> turns,bool thinking,string system,bool tools,string intro)
    {
        if (turns.Count == 0 || !turns[^1].User || turns[^1].ResultRole==null && string.IsNullOrWhiteSpace(turns[^1].Text))
            throw new ArgumentException("请输入问题");
        int kind = model.Chat;
        var regex = Rules[model.Split];
        using var data = new MemoryStream();
        var cuts = new List<int>();
        void Mark(int id)
        {
            if (cuts.Count >= 4 << 20) throw new ArgumentException("文字分段过多，请缩短输入");
            cuts.Add(id);
        }
        void Emit(ReadOnlySpan<char> value)
        {
            if (value.Length == 0) return;
            int length = Encoding.UTF8.GetByteCount(value);
            if (data.Length + length > 16 << 20) throw new ArgumentException("对话超过 16 MiB，请新建对话");
            int old = (int)data.Length;
            data.SetLength(old + length);
            Encoding.UTF8.GetBytes(value, data.GetBuffer().AsSpan(old, length));
            Mark((int)data.Length);
        }
        void PlainPart(string value)
        {
            if (value.Length > 16 << 20) throw new ArgumentException("请缩短输入");
            if (model.Split == 3) { Emit(value); return; }
            string view = ScalarView(value, out var offsets);
            int pos = 0;
            foreach (var m in regex.EnumerateMatches(view))
            {
                int start = offsets?[m.Index] ?? m.Index;
                int end = offsets?[m.Index + m.Length] ?? m.Index + m.Length;
                Emit(value.AsSpan(pos, start - pos));
                Emit(value.AsSpan(start, end - start));
                pos = end;
            }
            Emit(value.AsSpan(pos));
        }
        void Part(string value)
        {
            if (!tools) { PlainPart(value); return; }
            int start = 0;
            foreach (var match in ToolMarkers.EnumerateMatches(value))
            {
                if (match.Index > start) PlainPart(value[start..match.Index]);
                var marker = value.AsSpan(match.Index,match.Length);
                if (kind == 10 && marker.SequenceEqual("<tool_call>")) Mark(-7);
                else if (kind == 10 && marker.SequenceEqual("</tool_call>")) Mark(-8);
                else Emit(marker);
                start = match.Index + match.Length;
            }
            if (start < value.Length) PlainPart(value[start..]);
        }
        void EmptyThought() { Mark(-3); Part("\n\n"); Mark(-4); Part("\n\n"); }
        void Header(string role)
        {
            Mark(-1);
            Part(role);
            if (kind == 2) { Mark(-2); Part("\n\n"); } else Part("\n");
        }
        void Write(string role, string content)
        {
            switch (kind)
            {
                case 0: case 1: case 10:
                    Header(role);
                    if (role == "assistant")
                    {
                        if (kind == 0) EmptyThought();
                        if (kind == 10) { Mark(-3); Mark(-4); content = content.Trim(); }
                    }
                    Part(content); Mark(-2); Part("\n"); break;
                case 2: Header(role); Part(content.Trim()); Mark(-3); break;
                case 3:
                    Mark(-1); Part((role == "user" ? "user\n" : "model\n") + content.Trim());
                    Mark(-2); Part("\n"); break;
                case 4:
                    Mark(role == "user" ? -1 : role == "assistant" ? -2 : -3);
                    Part("\n" + content); Mark(-4); Part("\n"); break;
                case 5:
                    if (role == "user") Part("[INST] " + content.Trim() + " [/INST]");
                    else { Part(" " + content.Trim()); Mark(-6); if (model.AddBos) Mark(-5); }
                    break;
                case 6: Part("<|" + role + "|>\n" + content); Mark(-6); Part("\n"); break;
                case 7: Part(role + "\n" + content + "\n"); break;
                case 8:
                    if (role == "user") Mark(-1);
                    if (role == "assistant") Mark(-2);
                    Part(content);
                    if (role == "assistant") Mark(-6);
                    break;
                default: throw new NotSupportedException("暂未适配该对话模板");
            }
        }
        if (model.LlamaOnly && kind == 7)
        {
            // Pass raw message bodies separately from trusted role delimiters.
            if (!string.IsNullOrWhiteSpace(system)) { Mark(-103); Emit(system); }
            foreach (var turn in turns)
                if (!string.IsNullOrWhiteSpace(turn.Text)) { Mark(turn.User ? -101 : -102); Emit(turn.Text); }
            return new Prompt(data.ToArray(), cuts.ToArray());
        }
        if (model.AddBos) Mark(-5);
        if (kind == 10) Write("system", "Reasoning effort is set to " + (thinking ? "high" : "off") + "." +
            (intro.Length == 0 ? "" : "\n\n" + intro));
        bool fold = kind is 3 or 5 && !string.IsNullOrWhiteSpace(system);
        if (!fold && !string.IsNullOrWhiteSpace(system)) Write("system", system);
        foreach (var turn in turns)
        {
            if (turn.ResultRole==null && string.IsNullOrWhiteSpace(turn.Text)) continue;
            string content = turn.Text;
            if (fold && turn.User)
            {
                content = (kind == 5 ? "<<SYS>>\n" + system + "\n<</SYS>>\n\n" : system + "\n\n") + content;
                fold = false;
            }
            Write(turn.ResultRole ?? (turn.User ? "user" : "assistant"), content);
        }
        switch (kind)
        {
            case 0: Header("assistant"); if (!thinking) EmptyThought(); break;
            case 1: case 2: Header("assistant"); break;
            case 3: Mark(-1); Part("model\n"); break;
            case 4: Mark(-2); Part("\n"); break;
            case 6: Part("<|assistant|>\n"); break;
            case 7: Part("assistant\n"); break;
            case 8: Mark(-2); break;
            case 10: Header("assistant"); Mark(-3); if (!thinking) Mark(-4); break;
        }
        return new Prompt(data.ToArray(), cuts.ToArray());
    }
}
