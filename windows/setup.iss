#ifndef Payload
  #error Build with build-installer.ps1
#endif

[Setup]
AppId=io.stellalink.windows.{#Edition}
AppName={#Title}
AppVersion={#AppVersion}
AppPublisher=StellaLink
AppPublisherURL=https://github.com/Coyami-Mengluo/StellaLink
AppSupportURL=https://github.com/Coyami-Mengluo/StellaLink/issues
VersionInfoVersion={#NumericVersion}
VersionInfoProductVersion={#NumericVersion}
VersionInfoProductTextVersion={#AppVersion}
VersionInfoTextVersion={#AppVersion}
VersionInfoDescription={#Title} Setup
SetupIconFile=StellaLink\StellaLink.ico
UninstallDisplayIcon={app}\StellaLink.exe
UninstallDisplayName={#Title}
DefaultDirName={localappdata}\Programs\{#Title}
DefaultGroupName={#Title}
PrivilegesRequired=lowest
SetupArchitecture=x64
ArchitecturesAllowed=x64os
ArchitecturesInstallIn64BitMode=x64os
MinVersion=10.0
AllowNoIcons=yes
DisableProgramGroupPage=yes
DisableDirPage=auto
WizardStyle=modern dynamic
CloseApplications=no
RestartApplications=no
UsePreviousAppDir=yes
UsePreviousTasks=yes
CreateUninstallRegKey=not Unregistered
OutputDir={#Output}
OutputBaseFilename={#OutputName}
Compression=lzma2/fast
SolidCompression=no
LZMANumBlockThreads=2
SetupLogging=no
ChangesAssociations=no

[Languages]
Name: "chinesesimp"; MessagesFile: "compiler:Languages\ChineseSimplified.isl"
Name: "english"; MessagesFile: "compiler:Default.isl"

[CustomMessages]
chinesesimp.VcRuntime=从微软获取 llama.cpp 需要的 Visual C++ x64 运行库
english.VcRuntime=Get the Visual C++ x64 runtime for llama.cpp from Microsoft
chinesesimp.OtherEdition=此目录属于另一个版本。请选择其他安装位置。
english.OtherEdition=The directory belongs to a different edition. Choose another location.

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
Source: "{#Payload}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\{#Title}"; Filename: "{app}\StellaLink.exe"; WorkingDir: "{app}"; Check: not Unregistered
Name: "{autodesktop}\{#Title}"; Filename: "{app}\StellaLink.exe"; WorkingDir: "{app}"; Tasks: desktopicon; Check: not Unregistered

[Run]
Filename: "https://aka.ms/vs/17/release/vc_redist.x64.exe"; Description: "{cm:VcRuntime}"; Flags: postinstall shellexec unchecked skipifsilent; Check: MissingRuntime
Filename: "{app}\StellaLink.exe"; Description: "{cm:LaunchProgram,{#Title}}"; WorkingDir: "{app}"; Flags: nowait postinstall skipifsilent

[Code]
function Unregistered: Boolean;
begin
  Result := ExpandConstant('{param:UNREGISTERED|0}') = '1';
end;

function MissingRuntime: Boolean;
begin
  Result := not (FileExists(ExpandConstant('{sys}\VCRUNTIME140.dll')) and
    FileExists(ExpandConstant('{sys}\VCRUNTIME140_1.dll')) and
    FileExists(ExpandConstant('{sys}\MSVCP140.dll')));
end;

function PrepareToInstall(var NeedsRestart: Boolean): String;
var
  Data: TArrayOfString;
begin
  Result := '';
  if LoadStringsFromFile(ExpandConstant('{app}\installed.txt'), Data) then
    if GetArrayLength(Data) > 0 then
      if Data[0] <> '{#Edition}' then
        Result := CustomMessage('OtherEdition');
end;
