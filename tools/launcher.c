#ifndef UNICODE
#define UNICODE
#endif
#ifndef _UNICODE
#define _UNICODE
#endif
#include <windows.h>
#include <wchar.h>
#include <stdio.h>

/* Portable klasör konumundan başlat; PATH veya kurulu Python gerekmez. */
int WINAPI wWinMain(HINSTANCE h, HINSTANCE prev, PWSTR cmd, int show) {
    (void)h; (void)prev; (void)cmd; (void)show;
    wchar_t dir[32768], exe[32768], script[32768], args[32768];
    DWORD n = GetModuleFileNameW(NULL, dir, 32768);
    if (!n || n >= 32768) return 1;
    wchar_t *end = wcsrchr(dir, L'\\');
    if (!end) return 1;
    *end = 0;
    if (swprintf(exe, 32768, L"%ls\\runtime\\pythonw.exe", dir) < 0 ||
        swprintf(script, 32768, L"%ls\\app\\portable_start.py", dir) < 0 ||
        swprintf(args, 32768, L"\"%ls\" -X utf8 \"%ls\"", exe, script) < 0 ||
        GetFileAttributesW(exe) == INVALID_FILE_ATTRIBUTES ||
        GetFileAttributesW(script) == INVALID_FILE_ATTRIBUTES) {
        MessageBoxW(NULL, L"PID Studio dosyalari eksik. ZIP dosyasinin tamamini ayiklayin.", L"PID Studio", MB_OK | MB_ICONERROR);
        return 2;
    }
    STARTUPINFOW si = {0};
    PROCESS_INFORMATION pi = {0};
    si.cb = sizeof(si);
    if (!CreateProcessW(exe, args, NULL, NULL, FALSE, 0, NULL, dir, &si, &pi)) {
        MessageBoxW(NULL, L"Python baslatilamadi. Portable klasorunu kontrol edin.", L"PID Studio", MB_OK | MB_ICONERROR);
        return 3;
    }
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return 0;
}
