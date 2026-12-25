#define AppName "Darija Transcription Studio"
#define AppVersion "0.1.0"
#define AppExe "DarijaTranscriber.exe"

[Setup]
AppId={{B35E811A-54A0-4D42-B1FC-03C573D8D2E4}
AppName={#AppName}
AppVersion={#AppVersion}
DefaultDirName={autopf}\Darija Transcription Studio
DefaultGroupName={#AppName}
PrivilegesRequired=admin
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir=..\..\build\installer
OutputBaseFilename=DarijaTranscriptionStudio-Setup-{#AppVersion}
SetupIconFile=assets\app.ico
UninstallDisplayIcon={app}\{#AppExe}
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
DisableProgramGroupPage=yes

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; Flags: unchecked

[Files]
Source: "..\..\build\gguf-dist\DarijaTranscriber\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\{#AppName}"; Filename: "{app}\{#AppExe}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppExe}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#AppExe}"; Description: "Launch {#AppName}"; Flags: nowait postinstall skipifsilent

; User models, transcripts and settings live in LocalAppData and are retained on uninstall.
