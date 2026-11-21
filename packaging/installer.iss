; Inno-Setup-Skript für den Offline-Installer von TLV (App + aktuelles Modell).
; Bauen:  .\scripts\build_installer.ps1
; Werte unten lassen sich per ISCC /DName=Wert überschreiben (macht das Build-Skript automatisch).

#ifndef AppVersion
  #define AppVersion "0.1.0"
#endif
#ifndef ModelName
  #define ModelName "tlv-small-v3_1-sft"
#endif
#ifndef DistDir
  #define DistDir "..\dist\TLV-AI"
#endif
#ifndef PayloadDir
  #define PayloadDir "..\build\installer_payload"
#endif

[Setup]
AppId={{7E3B1C52-4A8E-4C1B-9E1D-5B2F6A0C3D71}
AppName=TLV
AppVersion={#AppVersion}
AppVerName=TLV {#AppVersion} (Modell {#ModelName})
AppPublisher=TLV
VersionInfoDescription=TLV – lokale KI ({#ModelName})
; Pro Benutzer installieren: keine Admin-Rechte nötig, Ordner bleibt beschreibbar (Chats, Training, Gedächtnis)
PrivilegesRequired=lowest
DefaultDirName={localappdata}\Programs\TLV
DefaultGroupName=TLV
DisableProgramGroupPage=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
OutputDir=..\dist\installer
OutputBaseFilename=TLV-Setup-{#AppVersion}-{#ModelName}
SetupIconFile=..\tlv_ai\desktop\tlv.ico
UninstallDisplayIcon={app}\TLV-AI.exe
UninstallDisplayName=TLV (lokale KI)
WizardStyle=modern
; Große Datenmengen (PyTorch/CUDA): schnell & solide komprimieren, ohne Solid-Archiv
Compression=lzma2/normal
SolidCompression=no
LZMAUseSeparateProcess=yes
LZMANumBlockThreads=8
CloseApplications=yes
RestartApplications=no

[Languages]
Name: "de"; MessagesFile: "compiler:Languages\German.isl"

[Tasks]
Name: "desktopicon"; Description: "Verknüpfung auf dem Desktop anlegen"; GroupDescription: "Zusätzliche Verknüpfungen:"

[Files]
; Programm
Source: "{#DistDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
; Aktuelles Modell
Source: "{#PayloadDir}\checkpoints\*"; DestDir: "{app}\checkpoints"; Flags: ignoreversion recursesubdirs createallsubdirs
; Startdaten (Einstellungen, Datenbank, Tokenizer) – bei Updates und Deinstallation bleiben Chats & Einstellungen erhalten
Source: "{#PayloadDir}\data\*"; DestDir: "{app}\data"; Flags: onlyifdoesntexist uninsneveruninstall recursesubdirs createallsubdirs

[Icons]
Name: "{group}\TLV"; Filename: "{app}\TLV-AI.exe"; WorkingDir: "{app}"
Name: "{group}\TLV deinstallieren"; Filename: "{uninstallexe}"
Name: "{autodesktop}\TLV"; Filename: "{app}\TLV-AI.exe"; WorkingDir: "{app}"; Tasks: desktopicon

[Run]
Filename: "{app}\TLV-AI.exe"; Description: "TLV jetzt starten"; WorkingDir: "{app}"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
; Laufzeit-Reste der Datenbank (die Datenbank selbst bleibt erhalten)
Type: files; Name: "{app}\data\*.db-wal"
Type: files; Name: "{app}\data\*.db-shm"
