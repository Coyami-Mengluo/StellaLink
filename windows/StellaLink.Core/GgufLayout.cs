using System.Text;

namespace StellaLink.Core;

// The single output file contains a new tensor directory followed by the original aligned
// payloads. Retaining each original header lets us verify the publisher's per-shard hashes.
internal sealed record GgufSection(ModelPart Source, byte[] Header, long Destination)
{
    public long Length => Source.Size - Header.LongLength;
}

internal sealed record GgufLayout(byte[] Prefix, GgufSection[] Sections, long Length)
{
    private const int MaxHeader = 64 << 20, Magic = 0x46554747;
    private static readonly UTF8Encoding StrictUtf8 = new(false,true);
    private static long Align(long n,int alignment) => (n + alignment - 1) & -(long)alignment;
    private sealed record Index(byte[] Prefix, int Alignment, int Total, List<Range> Metadata,
        List<(Range Bytes,long Offset)> Tensors);

    private static Index Parse(byte[] data, long size, int ordinal, int parts, HashSet<string> names)
    {
        using var stream = new MemoryStream(data, false);
        using var reader = new BinaryReader(stream);
        int Position() => (int)stream.Position;
        void Require(long n)
        {
            if (n < 0 || n > MaxHeader) throw new InvalidDataException("GGUF 字段过大。");
            if (n > stream.Length - stream.Position) throw new EndOfStreamException();
        }
        void Skip(long count) { Require(count); stream.Position += count; }
        string Key()
        {
            long length = reader.ReadInt64();
            if (length is < 1 or > 2048) throw new InvalidDataException("无效的 GGUF 索引。");
            Require(length);
            var start = Position();
            stream.Position += length;
            return StrictUtf8.GetString(data,start,(int)length);
        }
        void SkipItems(int kind,long count)
        {
            if (count is < 0 or > 16777216) throw new InvalidDataException("GGUF 数组长度异常。");
            if (kind == 8)
            {
                for (long i=0; i<count; i++) Skip(reader.ReadInt64());
            }
            else Skip(count * (kind switch {
                0 or 1 or 7 => 1, 2 or 3 => 2, 4 or 5 or 6 => 4, 10 or 11 or 12 => 8,
                _ => throw new InvalidDataException("GGUF 元数据类型无效。")
            }));
        }

        if (reader.ReadInt32() != Magic) throw new InvalidDataException("下载内容不是小端 GGUF 文件。");
        int version = reader.ReadInt32();
        if (version != 3 && (parts > 1 || version != 2))
            throw new InvalidDataException("支持 GGUF v2/v3 单文件和 v3 分片。");
        long tensors = reader.ReadInt64(), fields = reader.ReadInt64();
        // Some full diffusion GGUFs store tensors only, without any key/value pairs.
        if (tensors is < 0 or > 1048576 || fields is < 0 or > 65536 || parts > 1 && fields == 0)
            throw new InvalidDataException("GGUF 索引数量异常。");
        int number = -1, expected = -1, full = -1, alignment = 32;
        List<Range> metadata = [];
        HashSet<string> keys = new(StringComparer.Ordinal);
        for (int i=0; i<fields; i++)
        {
            int start = Position();
            string name = Key();
            if (!keys.Add(name)) throw new InvalidDataException("GGUF 属性重复。");
            int kind = reader.ReadInt32();
            if (name is "split.no" or "split.count" or "split.tensors.count" or "general.alignment")
            {
                int value = kind switch {
                    0 or 1 => reader.ReadByte(), 2 or 3 => reader.ReadUInt16(), 4 or 5 => reader.ReadInt32(),
                    _ => throw new InvalidDataException("GGUF 分片信息类型无效。")
                };
                switch (name)
                {
                    case "split.no": number = value; break;
                    case "split.count": expected = value; break;
                    case "split.tensors.count": full = value; break;
                    default: alignment = value; break;
                }
            }
            else if (kind == 9) SkipItems(reader.ReadInt32(),reader.ReadInt64());
            else SkipItems(kind,1);
            if (ordinal == 0 && !name.StartsWith("split.",StringComparison.Ordinal)) metadata.Add(start..Position());
        }
        if (parts > 1 && (number != ordinal || expected != parts || full is < 1 or > 1048576) ||
            parts == 1 && (expected > 1 || number > 0 || tensors == 0) || ordinal == 0 && metadata.Count == 0 && fields != 0)
            throw new InvalidDataException("GGUF 分片次序、数量或内容不符。");
        if (alignment is < 8 or > 65536 || (alignment & (alignment-1)) != 0)
            throw new InvalidDataException("GGUF 对齐参数无效。");
        HashSet<string> local = new(StringComparer.Ordinal);
        HashSet<long> offsets = [];
        List<(Range,long)> descriptors = [];
        for (int i=0; i<tensors; i++)
        {
            int first = Position();
            string name = Key();
            if (!local.Add(name) || names.Contains(name)) throw new InvalidDataException("GGUF 含同名张量。");
            int rank = reader.ReadInt32();
            if (rank is < 1 or > 4) throw new InvalidDataException("GGUF 张量维度无效。");
            for (int d=0; d<rank; d++)
                if (reader.ReadInt64() <= 0) throw new InvalidDataException("GGUF 张量长度无效。");
            reader.ReadUInt32();
            int last = Position();
            long offset = reader.ReadInt64();
            if (offset < 0 || offset % alignment != 0 || !offsets.Add(offset))
                throw new InvalidDataException("GGUF 张量位置无效。");
            descriptors.Add((first..last, offset));
        }
        int header = (int)Align(Position(),alignment);
        Require(header-Position());
        if (size < header || offsets.Any(o => o >= size-header)) throw new InvalidDataException("GGUF 张量超出文件范围。");
        names.UnionWith(local);
        return new(data[..header],alignment,full,metadata,descriptors);
    }

    // Fetch only enough metadata to build a split layout. A single intact file needs no remote probe.
    private static async Task<Index> ReadIndexAsync(long size, int ordinal, int parts, int budget,
        HashSet<string> names, Func<int,Memory<byte>,Task> read)
    {
        byte[] data = [];
        for (int step = ordinal == 0 ? 1024 * 1024 : 65536; ; step = Math.Min(MaxHeader,step * 2))
        {
            int end = (int)Math.Min(size, Math.Min(budget,step)), start = data.Length;
            if (start >= end) throw new InvalidDataException("GGUF 索引截断或总计超过 64 MiB。");
            Array.Resize(ref data,end);
            await read(start,data.AsMemory(start)).ConfigureAwait(false);
            try { return Parse(data,size,ordinal,parts,names); }
            catch (EndOfStreamException) { }
        }
    }

    internal static async Task CheckLocalAsync(Stream file, CancellationToken token)
    {
        file.Position = 0;
        await ReadIndexAsync(file.Length,0,1,MaxHeader,[],(_,memory) => file.ReadExactlyAsync(memory, token).AsTask())
            .ConfigureAwait(false);
    }

    internal static async Task<GgufLayout> PrepareAsync(ModelHub hub, ModelVariant choice, CancellationToken token)
    {
        choice.Check();
        if (choice.Expected == 1) return new([], [new(choice.Parts[0],[],0)], choice.Size);
        HashSet<string> names = new(StringComparer.Ordinal);
        List<Index> indices = [];
        int budget = MaxHeader;
        for (int i=0; i<choice.Expected; i++)
        {
            var part = choice.Parts[i];
            var index = await ReadIndexAsync(part.Size,i,choice.Expected,budget,names,(start, target) =>
                hub.ReadRangeAsync(choice.Repo,part,start,target.Length,(pos,bytes,_) => {
                    bytes.CopyTo(target[(int)pos..]);
                    return ValueTask.CompletedTask;
                },token)).ConfigureAwait(false);
            indices.Add(index);
            budget -= index.Prefix.Length;
        }

        var first = indices[0];
        if (indices.Any(h => h.Total != names.Count || h.Alignment != first.Alignment))
            throw new InvalidDataException("GGUF 分片不属于同一模型。");
        using var output = new MemoryStream();
        using var writer = new BinaryWriter(output);
        writer.Write(Magic);
        writer.Write(3);
        writer.Write((long)names.Count);
        writer.Write((long)first.Metadata.Count);
        foreach (var range in first.Metadata) writer.Write(first.Prefix.AsSpan(range));
        long bottom = 0;
        List<GgufSection> sections = [];
        for (int i=0; i<indices.Count; i++)
        {
            var h = indices[i];
            bottom = Align(bottom,first.Alignment);
            foreach (var (bytes,relative) in h.Tensors)
            {
                writer.Write(h.Prefix.AsSpan(bytes));
                writer.Write(bottom + relative);
            }
            var part = new GgufSection(choice.Parts[i],h.Prefix,bottom);
            sections.Add(part);
            bottom += part.Length;
        }
        output.SetLength(Align(output.Length,first.Alignment));
        var prefix = output.ToArray();
        return new(prefix,sections.Select(s => s with { Destination = s.Destination + prefix.Length }).ToArray(),
            prefix.LongLength + bottom);
    }
}
