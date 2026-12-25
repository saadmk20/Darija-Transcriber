#define AppName "Darija Transcription Studio"
[Setup]
AppId={{6BD5A28A-C279-48C1-90E6-768C359FE107}
AppName={#AppName}
AppVersion=0.1.0
DefaultDirName={autopf}\Darija Transcription Studio
PrivilegesRequired=admin
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir=..\..\build\installer
OutputBaseFilename=DarijaTranscriptionStudio-Python-Setup
SetupIconFile=assets\app.ico
WizardStyle=modern
Compression=lzma2
SolidCompression=yes

[Files]
Source: "..\..\build\venv-payload\*"; DestDir: "{app}\payload"; Flags: recursesubdirs createallsubdirs ignoreversion

[Run]
Filename: "{sys}\wscript.exe"; Parameters: """{app}\payload\StartStudio.vbs"""; Description: "Launch {#AppName}"; Flags: nowait postinstall skipifsilent

[Icons]
Name: "{group}\{#AppName}"; Filename: "{sys}\wscript.exe"; Parameters: """{app}\payload\StartStudio.vbs"""; IconFilename: "{app}\payload\app.ico"

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; Flags: unchecked

[Icons]
Name: "{autodesktop}\{#AppName}"; Filename: "{sys}\wscript.exe"; Parameters: """{app}\payload\StartStudio.vbs"""; IconFilename: "{app}\payload\app.ico"; Tasks: desktopicon

[Code]
var Ready: Boolean;
function RunStep(Exe, Args: String): Boolean;
var Code: Integer;
begin
  Result := Exec(Exe, Args, ExpandConstant('{app}'), SW_HIDE, ewWaitUntilTerminated, Code);
  if Result then Result := Code = 0;
end;

procedure CurStepChanged(CurStep: TSetupStep);
var AppDir: String;
begin
  if CurStep <> ssPostInstall then Exit;
  AppDir := ExpandConstant('{app}');
  WizardForm.StatusLabel.Caption := 'Creating private Python environment...';
  Ready := RunStep(AppDir + '\payload\Python\python.exe', '-m venv "' + AppDir + '\venv"');
  WizardForm.StatusLabel.Caption := 'Installing application libraries...';
  if Ready then Ready := RunStep(AppDir + '\venv\Scripts\python.exe',
    '-m pip install --no-index --find-links="' + AppDir + '\payload\wheels" -r "' + AppDir + '\payload\requirements.txt"');
  if not Ready then begin
    MsgBox('Python or dependency installation failed. Check the installer log and reinstall.', mbError, MB_OK);
    Abort;
  end;
end;
