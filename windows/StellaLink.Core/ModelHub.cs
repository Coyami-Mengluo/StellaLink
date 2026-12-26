using System.Buffers;
using System.Net;
using System.Net.Http.Headers;
using System.Text.Json;

namespace StellaLink.Core;

/// <summary>Public repositories only. Never forwards credentials or follows a pagination URL verbatim.</summary>
public sealed class ModelHub : IDisposable
{
    private const int PageSize = 24, JsonLimit = 24 << 20;
    private readonly HttpClient client;
    public ModelHub(HttpMessageHandler? handler = null)
    {
        client = new HttpClient(handler ?? new SocketsHttpHandler
        {
            AllowAutoRedirect = false, UseCookies = false, UseProxy = true,
            AutomaticDecompression = DecompressionMethods.None,
            ConnectTimeout = TimeSpan.FromSeconds(15), PooledConnectionLifetime = TimeSpan.FromMinutes(5),
            MaxConnectionsPerServer = 12
        }) { Timeout = Timeout.InfiniteTimeSpan };
        client.DefaultRequestHeaders.UserAgent.ParseAdd("StellaLink/0.1 (Windows)");
        client.DefaultRequestHeaders.AcceptEncoding.ParseAdd("identity");
    }
    public void Dispose() => client.Dispose();

    private async Task<HttpResponseMessage> RequestAsync(string url, RangeHeaderValue? range, CancellationToken token)
    {
        var uri = new Uri(url);
        for (int i = 0; i < 8; i++)
        {
            if (uri.Scheme != Uri.UriSchemeHttps || uri.UserInfo.Length != 0 || !uri.IsDefaultPort || uri.IsLoopback ||
                uri.HostNameType != UriHostNameType.Dns)
                throw new InvalidDataException("下载地址无效，已停止重定向。");
            using var request = new HttpRequestMessage(HttpMethod.Get, uri);
            if (range == null) request.Headers.Accept.ParseAdd("application/json");
            else request.Headers.Range = range;
            var response = await client.SendAsync(request,HttpCompletionOption.ResponseHeadersRead,token).ConfigureAwait(false);
            int status = (int)response.StatusCode;
            if (status == 200 || status == 206 && range != null) return response;
            using (response)
            {
                if (status is 301 or 302 or 303 or 307 or 308 && response.Headers.Location is Uri next)
                {
                    uri = new Uri(uri, next);
                    continue;
                }
                string error = status switch {
                    401 or 403 => "仓库或文件需要授权，请选择其他公开模型。",
                    404 => "仓库或文件不存在，请刷新目录。",
                    416 => "文件范围已变化，请重新选择模型。",
                    429 => "请求过于频繁，请降低并行数或稍后重试。",
                    _ => $"模型服务返回 HTTP {status}，请稍后重试。"
                };
                throw new HttpRequestException(error, null, response.StatusCode);
            }
        }
        throw new InvalidDataException("下载重定向次数过多。");
    }

    private static string? NextCursor(HttpResponseMessage response)
    {
        if (!response.Headers.TryGetValues("Link", out var links)) return null;
        foreach (string header in links)
        foreach (string item in header.Split(','))
        {
            int end = item.IndexOf('>');
            if (end < 1 || !item[(end+1)..].Replace("\"","").Contains("rel=next", StringComparison.OrdinalIgnoreCase) ||
                !Uri.TryCreate(item[..end].Trim().TrimStart('<'), UriKind.Absolute, out var uri)) continue;
            foreach (var part in uri.Query.TrimStart('?').Split('&'))
                if (part.StartsWith("cursor=", StringComparison.Ordinal) && part.Length is > 7 and < 8192)
                    return Uri.UnescapeDataString(part[7..]);
        }
        return null;
    }

    private async Task<(JsonDocument Document, string? Next)> JsonAsync(string url, CancellationToken token)
    {
        using var timeout = CancellationTokenSource.CreateLinkedTokenSource(token);
        timeout.CancelAfter(TimeSpan.FromSeconds(35));
        try
        {
            using var response = await RequestAsync(url, null, timeout.Token).ConfigureAwait(false);
            if (response.Content.Headers.ContentLength > JsonLimit) throw new InvalidDataException("仓库目录太大。");
            using var data = new MemoryStream();
            await using var content = await response.Content.ReadAsStreamAsync(timeout.Token).ConfigureAwait(false);
            byte[] buffer = new byte[65536];
            while (true)
            {
                int n = await content.ReadAsync(buffer, timeout.Token).ConfigureAwait(false);
                if (n == 0) break;
                if (data.Length + n > JsonLimit) throw new InvalidDataException("仓库目录太大。");
                data.Write(buffer, 0, n);
            }
            return (JsonDocument.Parse(data.GetBuffer().AsMemory(0,(int)data.Length)), NextCursor(response));
        }
        catch (OperationCanceledException) when (!token.IsCancellationRequested) { throw new IOException("模型服务连接超时，请重试。"); }
        catch (HttpRequestException e) when (url.StartsWith("https://www.modelscope.cn/",StringComparison.Ordinal) &&
            (e.StatusCode == null || (int)e.StatusCode >= 500))
        {
            return await JsonAsync(url.Replace("https://www.modelscope.cn/","https://modelscope.cn/"),token).ConfigureAwait(false);
        }
        catch (JsonException e) { throw new InvalidDataException("服务未返回有效的仓库目录，请检查网络和代理。",e); }
    }

    private static JsonElement Value(JsonElement json,string name) =>
        json.ValueKind == JsonValueKind.Object && json.TryGetProperty(name, out var item) ? item : default;
    private static string Field(JsonElement obj, string key) =>
        Value(obj,key) is { ValueKind: JsonValueKind.String } field ? field.GetString()! : "";
    private static long Count(JsonElement obj, string key) =>
        Value(obj,key) is { ValueKind: JsonValueKind.Number } field && field.TryGetInt64(out long n) ? n : 0;
    private static bool Restricted(JsonElement obj, string key) =>
        Value(obj,key).ValueKind is not (JsonValueKind.Undefined or JsonValueKind.Null or JsonValueKind.False) &&
        !string.Equals(Field(obj,key), "false", StringComparison.OrdinalIgnoreCase);
    private static string Cursor(string? cursor) => cursor == null ? "" : "&cursor=" + Uri.EscapeDataString(cursor);

    public async Task<ModelPage> SearchAsync(ModelSource source, string query, bool ggufOnly = true, bool latest = false,
        string? cursor = null, CancellationToken token = default)
    {
        string input = query.Trim();
        if (input.Length is < 1 or > 512 || input.Any(char.IsControl)) throw new ArgumentException("请输入模型名或仓库链接。");
        var direct = Repository.Direct(input,source);
        if (direct != null) return new([direct], null);
        string term = Uri.EscapeDataString(input);
        bool ms = source == ModelSource.ModelScope;
        int page = 1;
        if (ms && cursor != null && (!int.TryParse(cursor,out page) || page is < 1 or > 10000))
            throw new ArgumentException("页码无效。");
        string url = ms
            ? $"https://www.modelscope.cn/openapi/v1/models?search={term}&sort={(latest?"last_modified":"downloads")}&page_size={PageSize}&page_number={page}" +
                (ggufOnly ? "&filter.library=gguf" : "")
            : $"https://huggingface.co/api/models?search={term}&sort={(latest?"lastModified":"downloads")}&direction=-1&limit={PageSize}" +
                (ggufOnly ? "&filter=gguf" : "") + Cursor(cursor);
        var (document, next) = await JsonAsync(url,token).ConfigureAwait(false);
        using var data = document;
        var root = data.RootElement;
        var array = ms ? Value(Value(root,"data"),"models") : root;
        if (array.ValueKind != JsonValueKind.Array) throw new InvalidDataException("仓库搜索返回异常，请稍后重试。");
        List<Repository> results = [];
        long? total = null;
        if (ms)
        {
            var n = Count(Value(root,"data"),"total_count");
            if (n > 0) total = n;
            next = (total.HasValue ? page * PageSize < total : array.GetArrayLength() >= PageSize)
                ? (page+1).ToString() : null;
        }
        foreach (var row in array.EnumerateArray())
        {
            var id = Field(row,"id");
            if (id.Length == 0) id = Field(row,"modelId");
            if (!Repository.ValidId(id) || Restricted(row,"private") || Restricted(row,"gated")) continue;
            string license = Field(row,"license");
            if (license.Length == 0 && Value(row,"tags") is { ValueKind: JsonValueKind.Array } tags)
                foreach (var tag in tags.EnumerateArray())
                    if (tag.ValueKind == JsonValueKind.String && tag.GetString() is string s && s.StartsWith("license:"))
                    { license = s[8..]; break; }
            var revision = Field(row,"sha");
            if (ms || revision.Length != 40 || !revision.All(Uri.IsHexDigit)) revision = "";
            results.Add(new(source,id,Count(row,"downloads"),Count(row,"likes"),
                new string(license.Where(c=>!char.IsControl(c)).Take(100).ToArray()),revision));
        }
        return new(results, next == cursor ? null : next, total);
    }

    public async Task<IReadOnlyList<ModelVariant>> FilesAsync(Repository repo, CancellationToken token = default,
        bool includeImages = false)
    {
        repo.Check();
        string id = Repository.Escape(repo.Id);
        bool ms = repo.Source == ModelSource.ModelScope;
        List<ModelPart> files = [];
        HashSet<string> cursors = [];
        string? cursor = null;
        do
        {
            string url = ms ? $"{repo.Host}/api/v1/models/{id}/repo/files?Revision=master&Recursive=true" :
                $"{repo.Host}/api/models/{id}/tree/{repo.Branch}?recursive=true&expand=false&limit=500" + Cursor(cursor);
            var (document, next) = await JsonAsync(url,token).ConfigureAwait(false);
            using var data = document;
            var root = data.RootElement;
            var array = ms ? Value(Value(root,"Data"),"Files") : root;
            if (array.ValueKind != JsonValueKind.Array) throw new InvalidDataException("该仓库未返回可读取的文件目录。");
            foreach (var row in array.EnumerateArray())
            {
                if (!ms && Field(row,"type") != "file") continue;
                string path = Field(row,ms ? "Path" : "path");
                if (ms && path.Length == 0) path = Field(row,"Name");
                var size = Count(row,ms ? "Size" : "size");
                if (!ImageWeights.Supported(path) || !includeImages && ImageWeights.IsSafeTensors(path) ||
                    size is < 24 or > (1L << 40)) continue;
                string digest = ms ? Field(row,"Sha256") : Field(Value(row,"lfs"),"oid");
                if (digest.StartsWith("sha256:",StringComparison.OrdinalIgnoreCase)) digest = digest[7..];
                if (digest.Length != 64 || !digest.All(Uri.IsHexDigit)) digest = "";
                files.Add(new(path,size,digest.ToLowerInvariant()));
                if (files.Count > 50000) throw new InvalidDataException("仓库文件过多。");
            }
            cursor = ms ? null : next;
            if (cursor != null && (!cursors.Add(cursor) || cursors.Count >= 100))
                throw new InvalidDataException("仓库目录分页异常。");
        } while (cursor != null);
        return ModelVariant.Group(repo,files);
    }
    internal sealed class RangeUnavailable() : IOException("来源不支持分段下载。请改用完整文件下载或更换来源。");

    // The sink must support overwrites at the same offset. A short or interrupted range is retried from its start.
    internal async Task ReadRangeAsync(Repository repo, ModelPart part, long from, long length,
        Func<long,ReadOnlyMemory<byte>, CancellationToken,ValueTask> write, CancellationToken token,
        bool sequential = false)
    {
        if (from < 0 || length <= 0 || from > part.Size - length || sequential && (from != 0 || length != part.Size))
            throw new ArgumentOutOfRangeException(nameof(from));
        var request = sequential ? null : new RangeHeaderValue(from, from + length - 1);
        string url = repo.DownloadUrl(part);
        byte[] buffer = ArrayPool<byte>.Shared.Rent(256 * 1024);
        try
        {
            for (int attempt = 0; ; attempt++)
            {
                using var timeout = CancellationTokenSource.CreateLinkedTokenSource(token);
                timeout.CancelAfter(TimeSpan.FromSeconds(40));
                try
                {
                    using var response = await RequestAsync(url,request,timeout.Token).ConfigureAwait(false);
                    var headers = response.Content.Headers;
                    if (response.StatusCode == HttpStatusCode.PartialContent)
                    {
                        var r = headers.ContentRange;
                        if (r == null || !r.Unit.Equals("bytes",StringComparison.OrdinalIgnoreCase) || r.From != from ||
                            r.To != from + length - 1 || r.Length != part.Size)
                            throw new InvalidDataException("服务器返回的字节范围与目录不符，请检查代理或重新搜索。");
                    }
                    else if (from != 0 || length != part.Size) throw new RangeUnavailable();
                    if (headers.ContentLength is long size && size != length ||
                        headers.ContentEncoding.Any(s => !s.Equals("identity",StringComparison.OrdinalIgnoreCase)))
                        throw new InvalidDataException("文件长度或编码发生变化，请刷新仓库。");
                    await using var stream = await response.Content.ReadAsStreamAsync(timeout.Token).ConfigureAwait(false);
                    for (long pos = 0; pos < length;)
                    {
                        timeout.CancelAfter(TimeSpan.FromSeconds(40));
                        int n = await stream.ReadAsync(buffer.AsMemory(0,(int)Math.Min(buffer.Length, length - pos)),
                            timeout.Token).ConfigureAwait(false);
                        if (n == 0) throw new EndOfStreamException("下载连接提前结束。");
                        await write(pos,buffer.AsMemory(0,n),token).ConfigureAwait(false);
                        pos += n;
                    }
                    if (headers.ContentLength == null && await stream.ReadAsync(buffer.AsMemory(0,1),timeout.Token).ConfigureAwait(false) != 0)
                        throw new InvalidDataException("来源返回了多余的数据，下载已停止。");
                    return;
                }
                catch (OperationCanceledException) when (!token.IsCancellationRequested)
                {
                    if (attempt >= 2) throw new IOException("读取超时，可稍后继续下载。");
                }
                catch (HttpRequestException e) when (attempt < 2 && (e.StatusCode == null ||
                    (int)e.StatusCode is 408 or 429 or >= 500)) { }
                catch (IOException e) when (attempt < 2 && e is EndOfStreamException or HttpIOException) { }
                await Task.Delay(TimeSpan.FromMilliseconds(750 << attempt), token).ConfigureAwait(false);
            }
        }
        finally { ArrayPool<byte>.Shared.Return(buffer); }
    }
}
