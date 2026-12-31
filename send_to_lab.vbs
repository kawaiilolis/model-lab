' Model Lab launcher - duoc goi tu Explorer context menu voi argument la duong dan file.
' 1) Kiem tra server co chay khong, neu chua thi mo an (pythonw, khong co console)
' 2) Mo trinh duyet mac dinh toi trang phan tich cua file do
Option Explicit

Const BASE_URL = "http://127.0.0.1:8777"

Dim sh, fso, appDir, filePath, url, i

Set sh = CreateObject("WScript.Shell")
Set fso = CreateObject("Scripting.FileSystemObject")
If WScript.Arguments.Count < 1 Then WScript.Quit 1
filePath = WScript.Arguments(0)
appDir = fso.GetParentFolderName(WScript.ScriptFullName)

Function ServerUp()
    On Error Resume Next
    Dim h
    ServerUp = False
    Set h = CreateObject("MSXML2.XMLHTTP")
    h.Open "GET", BASE_URL & "/api/health", False
    h.Send
    If Err.Number = 0 Then
        If h.Status = 200 Then ServerUp = True
    End If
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
    For i = 1 To 30
        WScript.Sleep 300
        If ServerUp() Then Exit For
    Next
End If

If Not ServerUp() Then
    MsgBox "Khong the khoi dong Model Lab server (python app.py)." & vbCrLf & _
           "Hay chay thu 'python """ & appDir & "\app.py""' trong cua so terminal de xem loi.", _
           vbExclamation, "Model Lab"
    WScript.Quit 1
End If

url = BASE_URL & "/?path=" & UrlEncode(filePath)
sh.Run url, 1, False

' Percent-encode UTF-8 (VBScript Escape() sinh %uXXXX khong chuan cho query string,
' nen duong dan co dau tieng Viet se bi loi).
Function UrlEncode(s)
    Dim stm, bin, i, b, out, startPos
    Set stm = CreateObject("ADODB.Stream")
    stm.Type = 2
    stm.Charset = "utf-8"
    stm.Open
    stm.WriteText s
    stm.Position = 0
    stm.Type = 1
    bin = stm.Read
    stm.Close
    startPos = 1
    If LenB(bin) >= 3 Then
        If AscB(MidB(bin, 1, 1)) = &HEF And AscB(MidB(bin, 2, 1)) = &HBB And AscB(MidB(bin, 3, 1)) = &HBF Then startPos = 4
    End If
    out = ""
    For i = startPos To LenB(bin)
        b = AscB(MidB(bin, i, 1))
        If (b >= 48 And b <= 57) Or (b >= 65 And b <= 90) Or (b >= 97 And b <= 122) Or b = 45 Or b = 46 Or b = 95 Or b = 126 Then
            out = out & Chr(b)
        Else
            out = out & "%" & Right("0" & Hex(b), 2)
        End If
    Next
    UrlEncode = out
End Function
