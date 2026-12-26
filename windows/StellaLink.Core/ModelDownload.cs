using System.Buffers;
using System.Diagnostics;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json.Serialization;
using Microsoft.Win32.SafeHandles;

namespace StellaLink.Core;

public sealed record DownloadJob(Guid Id, ModelVariant Variant, string Folder, string FileName)
{
    [JsonIgnore] public string Output => Path.Combine(Folder,FileName);
    internal string Partial => Path.Combine(Folder,$".stellalink-{Id:N}.part");
    internal string Map => Partial + ".map";

    private static string SafeName(string name)
    {
        string stem = Path.GetFileNameWithoutExtension(name);
        var invalid = Path.GetInvalidFileNameChars();
        stem = string.Concat(stem.Normalize().Select(c => invalid.Contains(c) ? '_' : c)).Trim(' ','.');
        if (stem.Length > 150) stem = stem[..(char.IsHighSurrogate(stem[149]) ? 149 : 150)];
        if (stem.Length == 0) stem = "model";
        string first = stem.Split('.')[0].Trim().ToUpperInvariant();
        if (first is "CON" or "PRN" or "NUL" or "AUX" or "CONIN$" or "CONOUT$" ||
            first.Length == 4 && (first.StartsWith("COM") || first.StartsWith("LPT")) && "0123456789¹²³".Contains(first[3]))
            stem = "_" + stem;
        return stem + (ImageWeights.IsSafeTensors(name) ? ".safetensors" : ".gguf");
    }

    public static DownloadJob Create(ModelVariant variant,string directory)
    {
        variant.Check();
        string folder = Path.GetFullPath(directory);
        string name = SafeName(variant.LocalName);
        for (int n=1; n<=999; n++)
        {
            string target = n == 1 ? name : $"{Path.GetFileNameWithoutExtension(name)} ({n}){Path.GetExtension(name)}";
            string path = Path.Combine(folder,target);
            if (!File.Exists(path) && !Directory.Exists(path)) return new(Guid.NewGuid(),variant,folder,target);
        }
        throw new IOException("同名文件过多，请选择其他位置。");
    }

    internal void Check()
    {
        Variant.Check();
        if (Id == Guid.Empty || !Path.IsPathFullyQualified(Folder) || !ImageWeights.Supported(FileName) ||
            ImageWeights.IsSafeTensors(FileName) != Variant.SafeTensors ||
            FileName != Path.GetFileName(FileName) || FileName.Length > 176 || FileName.IndexOfAny(Path.GetInvalidFileNameChars()) >= 0)
            throw new InvalidDataException("下载任务路径无效。");
        foreach (string path in new[] {Partial, Map})
            if (File.Exists(path) && File.GetAttributes(path).HasFlag(FileAttributes.ReparsePoint))
                throw new IOException("临时文件路径异常，请选择其他目录。");
    }

    public void DiscardPartial()
    {
        Check();
        if (!Directory.Exists(Folder)) return;
        File.Delete(Partial);
        File.Delete(Map);
    }
}

public enum TransferStage { Preparing, Downloading, Sequential, Verifying, Completed }
public sealed record TransferProgress(TransferStage Stage, long Bytes, long Total, double BytesPerSecond = 0);

/// <summary>Each durable map byte represents one fully written range in the final layout.
/// Cancellation never publishes a partial model. Hashes cover the original headers and payloads.</summary>
public sealed class ModelDownload(ModelHub hub)
{
    private const int ChunkSize = 16 << 20;
    // In-flight ranges are useful for the live speed reading, but cannot be resumed.
    // Read the persisted bitmap after workers stop, including any invalidated by verification.
    public TransferProgress? Checkpoint { get; private set; }
    private sealed record Chunk(int Index,GgufSection Section,long Offset,long Length);
    private sealed class Meter(IProgress<TransferProgress>? progress,TransferStage stage,long total,long initial)
    {
        private long current = initial;
        private long previous = initial;
        private long last;
        private double rate;
        private readonly Stopwatch watch = Stopwatch.StartNew();
        public void Advance(long delta, bool force=false)
        {
            lock (watch)
            {
                current += delta;
                long time = watch.ElapsedMilliseconds;
                if (!force && time - last < 160) return;
                if (time - last > 0)
                {
                    double sample = Math.Max(0,1000.0 * (current - previous)/(time - last));
                    rate = rate <= 0 ? sample : .8*rate+.2*sample;
                }
                previous = current;
                last = time;
                progress?.Report(new(stage,current,total,rate));
            }
        }
    }

    private static List<Chunk> BuildChunks(GgufLayout layout)
    {
        List<Chunk> chunks = [];
        foreach (var section in layout.Sections)
            for (long at=0; at<section.Length; at+=ChunkSize)
                chunks.Add(new(chunks.Count, section,at, Math.Min(ChunkSize,section.Length-at)));
        return chunks;
    }

    private static byte[] Stamp(DownloadJob job,GgufLayout layout)
    {
        using var memory = new MemoryStream();
        using var writer = new BinaryWriter(memory);
        writer.Write("SLDL1");
        writer.Write(ChunkSize);
        writer.Write(job.Id.ToByteArray());
        writer.Write(job.Variant.Repo.DownloadUrl(job.Variant.Parts[0]));
        writer.Write(layout.Length);
        writer.Write(SHA256.HashData(layout.Prefix));
        foreach (var section in layout.Sections)
        {
            writer.Write(section.Source.Path);
            writer.Write(section.Source.Size);
            writer.Write(section.Source.Sha256);
            writer.Write(section.Destination);
            writer.Write(SHA256.HashData(section.Header));
        }
        return SHA256.HashData(memory.GetBuffer().AsSpan(0,(int)memory.Length));
    }

    private static void EnsureSpace(DownloadJob job, long length)
    {
        var root = Path.GetPathRoot(job.Folder);
        if (root == null || root.StartsWith(@"\\",StringComparison.Ordinal)) return;
        long allocated = File.Exists(job.Partial) ? new FileInfo(job.Partial).Length : 0;
        long needed = Math.Max(length - allocated,0);
        long available = new DriveInfo(root).AvailableFreeSpace;
        if (needed > available) throw new IOException($"磁盘空间不足。还需 {needed/1073741824d:F2} GiB，可用 {available/1073741824d:F2} GiB。");
    }

    private async Task DownloadChunksAsync(DownloadJob job,List<Chunk> chunks,byte[] done,int workers,
        SafeFileHandle target,SafeFileHandle map,int baseOffset,IProgress<TransferProgress>? progress,CancellationToken token)
    {
        long total = chunks.Sum(c => c.Length);
        long initial = chunks.Where(c => done[c.Index] == 1).Sum(c => c.Length);
        var meter = new Meter(progress,TransferStage.Downloading,total,initial);
        meter.Advance(0,true);
        try
        {
            await Parallel.ForEachAsync(chunks.Where(c=>done[c.Index] == 0),
                new ParallelOptions { MaxDegreeOfParallelism = workers, CancellationToken = token },
                async (chunk,ct) =>
                {
                    var section = chunk.Section;
                    long prior = 0;
                    await hub.ReadRangeAsync(job.Variant.Repo,section.Source,section.Header.LongLength+chunk.Offset,
                        chunk.Length,async (pos,bytes,cancel) => {
                            await RandomAccess.WriteAsync(target,bytes,section.Destination+chunk.Offset+pos,cancel).ConfigureAwait(false);
                            meter.Advance(pos + bytes.Length - prior);
                            prior = pos + bytes.Length;
                        }, ct).ConfigureAwait(false);
                    done[chunk.Index] = 1;
                    RandomAccess.Write(map, done.AsSpan(chunk.Index,1),baseOffset+chunk.Index);
                }).ConfigureAwait(false);
        }
        catch (ModelHub.RangeUnavailable) when (job.Variant.Expected == 1)
        {
            // An HTTP 200 response to a partial range must never be written at a nonzero offset.
            // On a host without byte ranges, retry as a single whole-file transfer.
            token.ThrowIfCancellationRequested();
            Array.Clear(done);
            RandomAccess.Write(map,done,baseOffset);
            meter = new Meter(progress, TransferStage.Sequential,total,0);
            meter.Advance(0,true);
            long prior = 0;
            await hub.ReadRangeAsync(job.Variant.Repo,job.Variant.Parts[0],0,total,
                async (pos,bytes,cancel) => {
                    await RandomAccess.WriteAsync(target,bytes,pos,cancel).ConfigureAwait(false);
                    meter.Advance(pos + bytes.Length - prior);
                    prior = pos + bytes.Length;
                },token,true).ConfigureAwait(false);
            Array.Fill(done,(byte)1);
            RandomAccess.Write(map,done,baseOffset);
        }
        meter.Advance(0,true);
    }

    private static async Task VerifyAsync(GgufLayout layout,FileStream output,FileStream map,List<Chunk> chunks,
        int baseOffset, IProgress<TransferProgress>? progress,CancellationToken token)
    {
        var meter = new Meter(progress,TransferStage.Verifying,layout.Sections.Sum(s=>s.Source.Size),0);
        meter.Advance(0,true);
        byte[] buffer = ArrayPool<byte>.Shared.Rent(1 << 20);
        try
        {
            foreach (var section in layout.Sections)
            {
                token.ThrowIfCancellationRequested();
                if (section.Source.Sha256.Length == 0)
                {
                    meter.Advance(section.Source.Size);
                    continue;
                }
                using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
                hash.AppendData(section.Header);
                meter.Advance(section.Header.Length);
                output.Position = section.Destination;
                long remaining = section.Length;
                while (remaining > 0)
                {
                    int n = (int)Math.Min(buffer.Length,remaining);
                    await output.ReadExactlyAsync(buffer.AsMemory(0,n),token).ConfigureAwait(false);
                    hash.AppendData(buffer,0,n);
                    remaining -= n;
                    meter.Advance(n);
                }
                if (!Convert.ToHexString(hash.GetHashAndReset()).Equals(section.Source.Sha256,StringComparison.OrdinalIgnoreCase))
                {
                    foreach (var chunk in chunks.Where(c => c.Section == section))
                        RandomAccess.Write(map.SafeFileHandle,[0],baseOffset+chunk.Index);
                    throw new InvalidDataException("SHA-256 校验失败。继续时将重下受影响的文件。");
                }
            }
            await ImageWeights.CheckAsync(output,layout.Sections[0].Source.Path,token).ConfigureAwait(false);
            meter.Advance(0,true);
        }
        finally { ArrayPool<byte>.Shared.Return(buffer); }
    }

    public async Task RunAsync(DownloadJob job,int workers,IProgress<TransferProgress>? progress,CancellationToken token)
    {
        Checkpoint = null;
        if (workers is < 1 or > 8) throw new ArgumentOutOfRangeException(nameof(workers));
        job.Check();
        token.ThrowIfCancellationRequested();
        if (File.Exists(job.Output)) throw new IOException("目标文件已存在，请重新选择下载位置。");
        progress?.Report(new(TransferStage.Preparing,0,job.Variant.Size));
        Directory.CreateDirectory(job.Folder);
        EnsureSpace(job, job.Variant.Size);
        var layout = await GgufLayout.PrepareAsync(hub,job.Variant,token).ConfigureAwait(false);
        token.ThrowIfCancellationRequested();
        EnsureSpace(job,layout.Length);
        var chunks = BuildChunks(layout);
        var stamp = Stamp(job,layout);
        var done = new byte[chunks.Count];
        bool resume = File.Exists(job.Map);
        using (var map = new FileStream(job.Map,resume ? FileMode.Open : FileMode.CreateNew,FileAccess.ReadWrite,FileShare.None,1))
        {
            if (resume && map.Length > 0)
            {
                var saved = new byte[stamp.Length];
                if (map.Length != stamp.Length + done.Length) throw new InvalidDataException("进度文件不完整，请移除此任务后重试。");
                map.ReadExactly(saved);
                if (!saved.SequenceEqual(stamp)) throw new InvalidDataException("文件清单已经变化，请重新选择。");
                map.ReadExactly(done);
                if (done.Any(n=>n>1)) throw new InvalidDataException("下载进度异常，请移除此任务后重试。");
            }
            else
            {
                map.Write(stamp);
                map.Write(done);
                map.Flush(true);
            }
            bool exists = resume && File.Exists(job.Partial);
            await using var output = new FileStream(job.Partial, exists ? FileMode.Open : FileMode.CreateNew,
                FileAccess.ReadWrite, FileShare.Read, 1, FileOptions.Asynchronous | FileOptions.RandomAccess);
            if (output.Length != layout.Length || !job.Variant.VerifiedSource && job.Variant.Repo.Revision.Length == 0)
            {
                Array.Clear(done);
                RandomAccess.Write(map.SafeFileHandle,done,stamp.Length);
                output.SetLength(layout.Length);
            }
            if (layout.Prefix.Length != 0)
                await RandomAccess.WriteAsync(output.SafeFileHandle,layout.Prefix,0,token).ConfigureAwait(false);
            try
            {
                await DownloadChunksAsync(job,chunks,done,workers,output.SafeFileHandle,map.SafeFileHandle,stamp.Length,
                    progress,token).ConfigureAwait(false);
                token.ThrowIfCancellationRequested();
                if (output.Length != layout.Length || done.Any(b => b != 1)) throw new IOException("文件尚未完整写入。");
                await VerifyAsync(layout,output,map,chunks,stamp.Length,progress,token).ConfigureAwait(false);
            }
            finally
            {
                output.Flush(true);
                map.Flush(true);
                map.Position = stamp.Length;
                map.ReadExactly(done);
                bool pinned = job.Variant.VerifiedSource || job.Variant.Repo.Revision.Length != 0;
                long saved = pinned ? chunks.Where(c => done[c.Index] == 1).Sum(c => c.Length) : 0;
                Checkpoint = new(TransferStage.Downloading,saved,chunks.Sum(c => c.Length));
            }
        }
        token.ThrowIfCancellationRequested();
        File.Move(job.Partial,job.Output,overwrite:false);
        try { File.Delete(job.Map); } catch (IOException) { } catch (UnauthorizedAccessException) { }
        progress?.Report(new(TransferStage.Completed,layout.Length,layout.Length));
    }
}
