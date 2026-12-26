using System.Net;
using System.Security.Cryptography;
using System.Text.Json;
using StellaLink.Core;

internal static partial class DownloadChecks
{
    public static async Task Updates(string[] args)
    {
        const string older="0.1.0-preview.2", next="0.1.0-preview.10";
        const string installer=WindowsUpdate.InstallerName;
        var bytes="test bytes, never executed"u8.ToArray();
        var digest=Convert.ToHexString(SHA256.HashData(bytes));
        using var signer=ECDsa.Create(ECCurve.NamedCurves.nistP256);
        byte[] key=signer.ExportSubjectPublicKeyInfo();
        byte[] Manifest(string version=next,string file=installer,string edition="standard",bool corrupt=false)
        {
            byte[] payload=JsonSerializer.SerializeToUtf8Bytes(new {format=1,product="StellaLink-Windows-x64",version,
                assets=new[]{new{edition,name=file,bytes=bytes.Length,sha256=digest}}});
            byte[] signature=signer.SignData(payload,HashAlgorithmName.SHA256,DSASignatureFormat.IeeeP1363FixedFieldConcatenation);
            if(corrupt)payload[^1]^=1;
            return JsonSerializer.SerializeToUtf8Bytes(new{payload,signature});
        }
        async Task Invalid(byte[] envelope,byte[] publicKey,string label) =>
            await Reject<InvalidDataException>(()=>Task.FromResult(WindowsUpdate.VerifyManifest(envelope,publicKey,WindowsUpdate.Edition)),label);
        Check(WindowsUpdate.VersionKey(next).CompareTo(WindowsUpdate.VersionKey(older))>0 &&
            WindowsUpdate.VersionKey("0.1.0").CompareTo(WindowsUpdate.VersionKey(next))>0,
            "numeric previews sort before stable");
        await Invalid(Manifest(corrupt:true),key,"detect manifest change");
        await Invalid(Manifest(),WindowsUpdate.PinnedKey(),"production key rejects other signer");
        await Invalid(Manifest(file:"../different.exe"),key,"asset name must match");
        await Invalid(Manifest(edition:"other"),key,"edition must match");
        await Invalid(Manifest(version:"0.9.0../"),key,"malformed version cannot be cached");
        await Invalid(new byte[32769],key,"manifest size bounded");
        var signed=Manifest();
        var sent=(byte[])bytes.Clone();
        int downloads=0;
        Stub Service() => new((request,_) =>
        {
            string path=request.RequestUri!.AbsolutePath;
            if(!request.RequestUri.AbsoluteUri.StartsWith("https://github.com/Coyami-Mengluo/StellaLink/releases/download/windows-latest/",StringComparison.Ordinal))
                throw new InvalidOperationException("unexpected endpoint");
            if(path.EndsWith("/windows-x64.json",StringComparison.Ordinal))return Task.FromResult(Data(signed,null));
            if(!path.EndsWith("/"+installer,StringComparison.Ordinal))throw new Exception("wrong file requested");
            downloads++;
            return Task.FromResult(Data(sent,null));
        });
        using(var current=new WindowsUpdate(Service(),key,next))
            Check(await current.CheckAsync(default)==null,"same version omitted");
        using(var newer=new WindowsUpdate(Service(),key,"0.1.0"))
            Check(await newer.CheckAsync(default)==null,"downgrades omitted");
        using(var redirect=new WindowsUpdate(new Stub((_,_)=>Task.FromResult(new HttpResponseMessage(HttpStatusCode.Found)
            {Headers={Location=new Uri("https://other.invalid/release")}})),key,older))
            await Reject<InvalidDataException>(()=>redirect.CheckAsync(default),"reject unknown release host");
        using(var missing=new WindowsUpdate(new Stub((_,_)=>Task.FromResult(new HttpResponseMessage(HttpStatusCode.NotFound))),key,older))
            await Reject<IOException>(()=>missing.CheckAsync(default),"missing channel is not a false up-to-date result");
        var folder=Path.Combine(Path.GetTempPath(),"StellaLink-Update-"+Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(folder);
        try
        {
            using var client=new WindowsUpdate(Service(),key,older);
            var update=(await client.CheckAsync(default))!;
            Check(update.Version==next && update.Sha256==digest && update.Bytes==bytes.Length,"read signed update");
            sent[2]^=1;
            await Reject<InvalidDataException>(()=>client.DownloadAsync(update,folder,null,default),"reject incorrect installer digest");
            Check(!Directory.EnumerateFiles(folder).Any(),"discard incomplete installer");
            sent[2]^=1;
            await client.DownloadAsync(update,folder,null,default);
            await client.DownloadAsync(update,folder,null,default);
            Check(downloads==2,"recheck and reuse valid update");
            string path=Directory.GetFiles(folder).Single();
            using (await client.LockVerifiedAsync(update,folder,default))
                await Reject<IOException>(()=>File.WriteAllBytesAsync(path,bytes),"verified installer locked against changes");
            await File.WriteAllBytesAsync(path,new byte[bytes.Length]);
            await Reject<InvalidDataException>(()=>client.LockVerifiedAsync(update,folder,default),"verify again before launch");
            await client.DownloadAsync(update,folder,null,default);
            Check(downloads==3,"replace broken cached installer");
            await client.CheckAsync(default);
            await Reject<InvalidOperationException>(()=>client.DownloadAsync(update,folder,null,default),"stale offer cannot install");
            if(args.Length==0)return;

            string dist=Path.GetFullPath(args[0]);
            byte[] manifest=await File.ReadAllBytesAsync(Path.Combine(dist,"windows-x64.json"));
            using var real=new WindowsUpdate(new Stub((request,_)=>Task.FromResult(
                request.RequestUri!.AbsolutePath.EndsWith("/windows-x64.json",StringComparison.Ordinal)
                    ?Data(manifest,null)
                    :new HttpResponseMessage(HttpStatusCode.OK){Content=new StreamContent(File.OpenRead(Path.Combine(dist,installer)))})),
                WindowsUpdate.PinnedKey(),older);
            var actual=await real.CheckAsync(default) ?? throw new Exception("expected a real upgrade");
            Check(actual.Version==WindowsUpdate.Current,"distributed manifest matches pinned key and app version");
            await real.DownloadAsync(actual,folder,null,default);
            using var verified=await real.LockVerifiedAsync(actual,folder,default);
            Check(verified.Length==actual.Bytes,"real installer passed update download and launch verification");
            Console.WriteLine($"Verified {actual.Version} {actual.Sha256} {verified.Length} bytes");
        }
        finally
        {
            foreach(string file in Directory.EnumerateFiles(folder))File.Delete(file);
            Directory.Delete(folder);
        }
    }
}
