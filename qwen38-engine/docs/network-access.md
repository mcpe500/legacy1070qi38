# Akses jaringan yang aman (issue #89)

Engine dirancang untuk **satu mesin, satu GPU**. Dokumen ini mencatat cara membukanya ke jaringan
tanpa membuka celah: siapa yang boleh masuk, apa yang mereka boleh lakukan, dan bagaimana semua
itu dibuktikan dengan pengukuran nyata di mesin acuan (GTX 1070 Ti, Ryzen 5 2400G).

## Model ancaman

| Ancaman | Kontrol |
|---|---|
| Orang tanpa key memakai GPU | `--api-key` wajib untuk bind non-loopback; engine **menolak mulai** tanpa key |
| Brute force key | Jeda per-IP setelah 401 ke-4 (tumbuh sampai 2 s), setiap 401 dicatat di log (IP + endpoint, tanpa key) |
| Key dibaca di jalur jaringan | TLS di depan engine (Caddy); engine tetap di `127.0.0.1` |
| Body raksasa / koneksi menggantung | `--max-body-mib` (default 32), `--net-timeout-s` (default 900) |
| Satu orang mengunci GPU dengan `max_tokens` panjang | `--max-tokens-cap` dijepit di sisi server |
| Antrean diam-diam | Slot 1 berjalan + 1 antre; sisanya langsung `429` + `Retry-After` |
| Orang biasa mengubah state server (hapus cache, tulis state) | Endpoint state butuh **admin key** terpisah, atau hanya boleh dari loopback |

## Dua kunci, bukan satu

| Key | Flag | Dipakai untuk | Cara dikirim |
|---|---|---|---|
| API key | `--api-key <key>\|auto` | Semua endpoint `/v1/*` kecuali `/health` | `Authorization: Bearer <key>` |
| Admin key | `--admin-key <key>\|auto` | `POST /v1/cache/clear`, `/v1/state/save`, `/v1/state/load` | header `X-Admin-Key`, atau `Authorization: Bearer <admin-key>` |

`auto` membuat 64 karakter hex acak (32 byte dari `/dev/urandom`, 256 bit) dan mencetaknya ke
stderr sekali di awal. Perbandingan key memakai perbandingan waktu-konstan (`const_time_eq`).

Aturan endpoint state:

1. Request membawa admin key yang benar → diterima, dari alamat mana pun.
2. Tanpa admin key yang benar → harus lulus cek API key, **dan** berasal dari loopback
   (`127.0.0.0/8`, `::1`). Dari luar: `403`.
3. Tanpa `--admin-key` sama sekali → hanya loopback.

Batas desain yang harus diketahui: di belakang reverse proxy di mesin yang sama, semua request
terlihat berasal dari `127.0.0.1`. Maka **mode proxy wajib memakai `--admin-key`** — tanpa itu,
pembatasan loopback tidak membedakan siapa pun (start.sh `--public` sudah selalu mengaturnya).

## Mode publik: satu perintah

```bash
./start.sh --public
```

Yang dilakukan perintah itu (tanpa konfigurasi manual):

1. Membuat API key + admin key acak (256 bit) dan menyimpannya di
   `~/.config/qwen38-client/keys.env` (mode 0600); dipakai ulang saat restart.
2. Menjalankan engine di `127.0.0.1:$PORT` (default 8080) dengan
   `--api-key … --admin-key … --max-body-mib 32 --net-timeout-s 900 --max-tokens-cap 4096`.
3. Memasang Caddy (unduh otomatis ke `~/.local/bin/caddy` bila belum ada) sebagai reverse proxy
   TLS di `https://$SITE:$PUBLIC_PORT` (default 8443; port 443 butuh root atau `setcap`).
4. Tanpa domain: `tls internal` — CA lokal Caddy; root sertifikatnya ada di
   `~/.config/qwen38-client/caddy/caddy/pki/authorities/local/root.crt`, dipasang manual di
   perangkat klien. Dengan domain: `PUBLIC_DOMAIN=contoh.com ./start.sh --public` memakai
   sertifikat Let's Encrypt otomatis (butuh DNS mengarah ke mesin dan port 80/443 terbuka).
5. Mencetak blok READY dengan URL setup `https://…/admin?k=<api key>`: dibuka di mesin ini, lalu
   QR di `/admin` dipindai dari HP — key ikut di dalam QR, tanpa mengetik.

Mode LAN biasa (`./start.sh`) tetap ada untuk demo berdampingan; sekarang ia juga selalu memasang
API key, dan mencatat bahwa `http://` tidak terenkripsi.

## Sisi klien

- `qwen38-client set-server <url> --api-key K [--admin-key A]` menyimpan keduanya di
  `server.toml`; admin key otomatis dikirim sebagai `X-Admin-Key` untuk endpoint state (resume
  `--resume` tetap bekerja dari jaringan, selama admin key benar).
- URL `http://` ke mesin lain memunculkan peringatan tegas saat `set-server`, saat `doctor`, dan di
  awal setiap sesi chat: isi chat (dan key) terkirim polos. Peringatan, bukan tolakan — dipilih
  opsi "minimal memberi peringatan jelas" dari issue #89, agar demo LAN tetap jalan.
- Halaman `/admin` menyuntik kedua key hanya untuk request yang terautentikasi (`?k=` atau Bearer);
  QR memakai skema URL halaman, jadi lewat proxy ia otomatis `https://…`.

## Bukti terukur

Semua angka dari mesin acuan, tanpa mock. Sumber: `tests/net_hardening.py`,
`tests/tls_proxy.py`, log di `bench/kv_reuse/`.

### Auth, batas, antrean (`tests/net_hardening.py`)

(angka dari run terakhir; lihat tabel hasil di komentar issue #89)

### TLS: key tidak terlihat di jalur jaringan (`tests/tls_proxy.py`)

Capture butuh `CAP_NET_RAW` yang tidak dimiliki user biasa, maka seluruh stack (engine + Caddy +
klien + sniffer) dijalankan di dalam network namespace (`unshare -r -n`). Sniffer menangkap frame
 mentah di interface yang dituju dan hanya frame TCP port yang diminta (`tests/sniff.py`).

| Pemeriksaan | Hasil |
|---|---|
| `https://127.0.0.1:8443/v1/models` + key benar | **200** |
| sama, tanpa key | **401** |
| Capture leg TLS (port 8443, loopback) | 56 frame, 13.764 byte — **key tidak ada** di capture; byte handshake TLS `0x16 0x03` ada |
| Kontrol: `http://127.0.0.1:8899` polos, key yang sama | 20 frame, 2.180 byte — **key terlihat 2×** di capture (membuktikan capture memang melihat byte request) |
| Klien dari **network namespace kedua** lewat veth (`10.0.0.2` → `10.0.0.1:8443`) + key | **200**; capture veth 24 frame, 4.323 byte — **key tidak ada** |

Kontrol di baris keempat adalah kunci logikanya: alat capture yang sama melihat key yang sama
lewat `http://` polos, jadi ketidakhadirannya di capture TLS berarti link terenkripsi — bukan
capture yang kosong.

### Biaya jalur CPU (konteks angka)

Dengan `--gpu-layers 0` (tes tidak menyentuh GPU): prefill 58 token = **205,8 s** (0,28 tok/s),
decode 4 token = **11,2 s** (0,36 tok/s). Itu sebabnya bagian concurrency tes jalan beberapa menit
secara bawaan; mode GPU (`--gpu-layers 64`) mempercepatnya ke detik.

## Yang belum terbukti (jujur)

- **Belum diuji dari HP fisik atau mesin lain sungguhan.** "Mesin lain" disimulasikan dengan
  network namespace kedua lewat veth — stack jaringan yang benar-benar terpisah, tapi bukan
  perangkat keras kedua.
- Let's Encrypt **belum dijalankan** (butuh domain publik yang mengarah ke mesin); yang terukur
  adalah CA lokal Caddy (`tls internal`).
- Port 443 belum diuji (butuh root); default perintah adalah 8443.
- Pasang root CA di iOS/Android belum diuji (langkahnya terdokumentasi, buktinya belum).
- Engine sendiri tetap HTTP biasa di loopback; TLS berakhir di Caddy. Lompatan hop lain (mis.
  SSH tunnel) tidak dites di sini.

## Daftar periksa kriteria issue #89

1. ✅ `--host 0.0.0.0` tanpa key menolak mulai (exit 2), kecuali `--insecure-no-auth`.
2. ✅ Key salah → 401 (dengan jeda per-IP); key benar → 200; **terenkripsi** — dibuktikan dengan
   capture paket (tabel di atas). Dari "mesin lain" (namespace kedua) → 200.
3. ✅ Batas body (413), timeout, pembatasan percobaan, `max_tokens` cap, 429 + `Retry-After` —
   semua lewat `tests/net_hardening.py`.
4. ✅ Tes lama lulus tanpa flag baru; default `127.0.0.1` tidak berubah.
5. ⚠️ QR dari HP di jaringan lain: URL setup memuat `https://…` + key (dicek di halaman yang
   dilayani), tapi pemindaian dari HP fisik belum dijalankan.
