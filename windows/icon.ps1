# Reuse the Android vector geometry at multiple desktop icon sizes.
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName PresentationCore,PresentationFramework,WindowsBase
[xml]$vector=Get-Content -Raw -LiteralPath "$PSScriptRoot\..\app\src\main\res\drawable\ic_app.xml"
$namespace='http://schemas.android.com/apk/res/android'
$sizes=@(16,24,32,48,64,128,256)
$images=foreach ($size in $sizes) {
    $drawing=[System.Windows.Media.DrawingVisual]::new()
    $ctx=$drawing.RenderOpen()
    $ctx.PushTransform([System.Windows.Media.ScaleTransform]::new($size/108,$size/108))
    $ctx.DrawRoundedRectangle([System.Windows.Media.BrushConverter]::new().ConvertFromString('#111730'),$null,[System.Windows.Rect]::new(0,0,108,108),23,23)
    foreach ($path in $vector.vector.path | Select-Object -Skip 1) {
        $fill=$null
        $pen=$null
        $color=$path.GetAttribute('fillColor',$namespace)
        if ($color.StartsWith('#')) {$fill=[System.Windows.Media.BrushConverter]::new().ConvertFromString($color)}
        $stroke=$path.GetAttribute('strokeColor',$namespace)
        if ($stroke) {
            $pen=[System.Windows.Media.Pen]::new([System.Windows.Media.BrushConverter]::new().ConvertFromString($stroke),3.4)
        }
        $ctx.DrawGeometry($fill,$pen,[System.Windows.Media.Geometry]::Parse($path.GetAttribute('pathData',$namespace)))
    }
    $ctx.Pop()
    $ctx.Close()
    $bmp=[System.Windows.Media.Imaging.RenderTargetBitmap]::new($size,$size,96,96,[System.Windows.Media.PixelFormats]::Pbgra32)
    $bmp.Render($drawing)
    $encoder=[System.Windows.Media.Imaging.PngBitmapEncoder]::new()
    $encoder.Frames.Add([System.Windows.Media.Imaging.BitmapFrame]::Create($bmp))
    $stream=[System.IO.MemoryStream]::new()
    $encoder.Save($stream)
    ,$stream.ToArray()
    $stream.Dispose()
}
$writer=[System.IO.BinaryWriter]::new([System.IO.File]::Create("$PSScriptRoot\StellaLink\StellaLink.ico"))
try {
    $writer.Write([uint16]0)
    $writer.Write([uint16]1)
    $writer.Write([uint16]$images.Count)
    $offset=6+16*$images.Count
    for ($i=0;$i -lt $sizes.Count;$i++) {
        $writer.Write([byte]($sizes[$i]%256))
        $writer.Write([byte]($sizes[$i]%256))
        $writer.Write([uint16]0)
        $writer.Write([uint16]1)
        $writer.Write([uint16]32)
        $writer.Write([uint32]$images[$i].Length)
        $writer.Write([uint32]$offset)
        $offset+=$images[$i].Length
    }
    foreach ($image in $images) {$writer.Write([byte[]]$image)}
} finally {$writer.Dispose()}
