"""Windows portable giriş noktası; açılış hatasını dosyaya kaydeder."""
import sys
import traceback
from pathlib import Path

if __name__ == '__main__':
    log = Path(__file__).resolve().parent.parent / 'acilis_hatasi.txt'
    try:
        from main import main
        sys.exit(main())
    except Exception:
        log.write_text(traceback.format_exc(), encoding='utf-8')
        if sys.platform == 'win32':
            import ctypes
            ctypes.windll.user32.MessageBoxW(None, f'Uygulama açılamadı.\nAyrıntı: {log}', 'PID Studio', 0x10)
        else:
            raise
