qwen38-engine — server 27B untuk GTX 1070 Ti (sm_61), Kiroween 2026

Jalankan:
  1) tar xf qwen38-engine-*.tar.gz && cd qwen38-engine-*/
  2) ./start.sh
     (cek GPU → unduh model 6 GB sekali saja → server hidup di http://<ip>:8080)
  3) buka http://<ip>:8080/ dari HP atau laptop di WiFi yang sama;
     http://<ip>:8080/admin untuk QR code dan API key.

Prasyarat (dicek otomatis oleh start.sh):
  Driver NVIDIA >= 560 · GPU compute capability 6.1 (GTX 10xx)
  VRAM >= 7,2 GB · RAM >= 11 GB · tanpa compiler, tanpa Python.

Angka terukur: decode 4K 30,35 tok/s (55,79 dengan MTP), 102K 19,39 tok/s.
Dokumentasi: https://mcpe500.github.io/legacy1070qi38/ · Model: MODELS.md.

Uninstall: hapus folder ini. start.sh tidak menulis file lain di luar ~/models.
