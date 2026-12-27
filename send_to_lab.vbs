' Model Lab launcher - duoc goi tu Explorer context menu voi argument la duong dan file.
' 1) Kiem tra server co chay khong, neu chua thi mo an (pythonw, khong co console)
' 2) Mo trinh duyet mac dinh toi trang phan tich cua file do
Option Explicit

Dim sh, fso, appDir, filePath, url, i

Set sh = CreateObject("WScript.Shell")
Set fso = CreateObject("Scripting.FileSystemObject")
If WScript.Arguments.Count < 1 Then WScript.Quit 1
filePath = WScript.Arguments(0)
appDir = fso.GetParentFolderName(WScript.ScriptFullName)

Function ServerUp()
    On Error Resume Next
    Dim h
    Set h = CreateObject("MSXML2.XMLHTTP")
    h.Open "GET", "http://127.0.0.1:8777/api/health", False
    h.Send
    ServerUp = (Err.Number = 0)
    On Error GoTo 0
End Function

If Not ServerUp() Then
    On Error Resume Next
    sh.Run "pythonw.exe """ & appDir & "\app.py""", 0, False
    If Err.Number <> 0 Then
        Err.Clear
        sh.Run "python.exe """ & appDir & "\app.py""", 0, False
    End If
    On Error GoTo 0
    For i = 1 To 20
        WScript.Sleep 500
        If ServerUp() Then Exit For
    Next
End If

url = "http://127.0.0.1:8777/?path=" & Enc(filePath)
sh.Run url, 1, False

Function Enc(s)
    Enc = Escape(s)
End Function
