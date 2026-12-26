using System.IO;
using System.Security.Cryptography;
using System.Text.Json;
using StellaLink.Core;

namespace StellaLink;

internal sealed class Chat
{
    public List<Turn> Turns { get; set; } = [];
    public string Model { get; set; } = "";
    public string Title
    {
        get
        {
            var text = Turns.FirstOrDefault()?.Text.Trim().Replace('\n', ' ').Replace('\r', ' ') ?? "新对话";
            return text.Length > 64 ? text[..(char.IsHighSurrogate(text[63]) ? 63 : 64)] + "…" : text;
        }
    }
}

internal sealed class Journal
{
    public List<Chat> Chats { get; set; } = [];
    public List<string> Recent { get; set; } = [];
    public bool UseGpu { get; set; } = true;
    public InferenceEngine Engine { get; set; } = InferenceEngine.StellaLink;
    public GpuBackend Backend { get; set; } = GpuBackend.Auto;
    public KvPolicy Kv { get; set; } = KvPolicy.Auto;
    public int Ram { get; set; }
    public int ExpertMiB { get; set; } = 512;
    public bool AutoExperts { get; set; } = true;
    public bool CudaAllLayers { get; set; } = true;
    public bool? DenseAllLayers { get; set; }
    public int Vram { get; set; }
    // Preview 1 stored a single pair for the whole application.
    public int Context { get; set; }
    public int Limit { get; set; }
    public Dictionary<string, TokenSettings> Tokens { get; set; } = [];
    internal void MigrateTokens()
    {
        if (Context < 64) return;
        if (Recent.Count > 0 && (Context != 4096 || Limit != 512))
            Tokens.TryAdd(Recent[0], new TokenSettings(Context, Limit));
        Context = Limit = 0;
    }
    public int Threads { get; set; } = Math.Clamp(Environment.ProcessorCount / 2, 1, 8);
    public float Temperature { get; set; } = .45f;
}

internal sealed record TokenSettings(int Context = 0, int Limit = 0)
{
    internal TokenSettings ForModel(int maximum)
    {
        int context = Context >= 64 ? Math.Min(Context, maximum) : maximum;
        return new(context, Math.Clamp(Limit, 0, context - 1));
    }
}

/// <summary>Local history bound to the current Windows profile, excluding phone credentials.</summary>
internal sealed class HistoryStore(string directory)
{
    private readonly ProfileFile<Journal> file = new(directory,"history-v1.dat");
    internal Journal Read()
    {
        var journal = file.Read();
        journal.Chats.RemoveAll(chat => chat.Turns.Count == 0);
        return journal;
    }
    internal void Write(Journal journal) => file.Write(journal);
}

internal sealed class ProfileFile<T>(string directory,string name) where T : class, new()
{
    private readonly string path = Path.Combine(directory,name);
    internal T Read()
    {
        if (!File.Exists(path)) return new T();
        byte[] plain = ProtectedData.Unprotect(File.ReadAllBytes(path), null, DataProtectionScope.CurrentUser);
        try
        {
            return JsonSerializer.Deserialize<T>(plain) ?? throw new InvalidDataException();
        }
        finally { CryptographicOperations.ZeroMemory(plain); }
    }

    internal void Write(T journal)
    {
        Directory.CreateDirectory(directory);
        var temp = Path.Combine(directory, Guid.NewGuid().ToString("N") + ".tmp");
        byte[] plain = JsonSerializer.SerializeToUtf8Bytes(journal);
        try
        {
            File.WriteAllBytes(temp, ProtectedData.Protect(plain, null, DataProtectionScope.CurrentUser));
            File.Move(temp, path, overwrite: true);
        }
        finally
        {
            CryptographicOperations.ZeroMemory(plain);
            if (File.Exists(temp)) File.Delete(temp);
        }
    }
}
