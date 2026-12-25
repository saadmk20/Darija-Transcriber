Set fso = CreateObject("Scripting.FileSystemObject")
Set shell = CreateObject("WScript.Shell")
root = fso.GetParentFolderName(WScript.ScriptFullName)
shell.CurrentDirectory = root
Set env = shell.Environment("PROCESS")
env("DARIJA_LLAMA_DIR") = root & "\llama\bin"
env("PATH") = root & "\ffmpeg\bin;" & env("PATH")
shell.Run Chr(34) & root & "\..\venv\Scripts\pythonw.exe" & Chr(34) & " -m app.main", 0, False
