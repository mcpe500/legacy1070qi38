# Brand legacy1070qi38: "Resurrection" (Kiroween 2026)

Konsep: sebuah GPU 2017 yang dianggap mati (batu nisan) bangun lagi. Chip di batu nisan membuka mata, retakan hijau muncul, dan jaringan neural naik dari puncaknya seperti arwah. Nuansa Halloween berasal dari warna (malam, labu, ektoplasma) dan ikon kuburan. Tidak ada darah atau horor, supaya tetap cocok untuk presentasi lomba.

## Aset

| File | Pakai untuk |
|---|---|
| `logo.svg` | Logo horizontal (ikon + wordmark + tagline). Header README, landing page, slide |
| `logo-mark.svg` | Ikon saja (256×256). Avatar, hero landing page, ikon aplikasi client |
| `favicon.svg` | Versi sederhana yang tetap terbaca di 16–64 px. Favicon web, tab server UI |
| `og-card.svg` / `og-card.png` | Kartu sosial 1280×640. Social preview GitHub (Settings → Social preview, wajib PNG) dan meta `og:image` |
| `theme.css` | Token warna, tipografi, dan komponen dasar untuk landing page, server UI, dan client |
| `preview.html` | Contoh semua komponen. Buka langsung di browser |
| `preview/*.png`, `preview/theme-sheet.svg` | Render PNG (cairosvg) untuk melihat tanpa browser, misalnya di PR atau lewat SSH |

Logo di-render dengan font mono sistem (JetBrains Mono → Cascadia Code/Consolas di Windows → DejaVu Sans Mono). Lebar wordmark dikunci dengan `textLength`, jadi tidak meluber kalau font-nya berbeda. Bentuk huruf tetap mengikuti font yang tersedia. Untuk cetak atau slide, ekspor ke PNG.

## Warna

| Token | Hex | Peran |
|---|---|---|
| `--night` | `#0B0A14` | Latar halaman |
| `--crypt` | `#15121F` | Permukaan (card, input) |
| `--stone` | `#2A2540` | Border, permukaan terangkat |
| `--ghost` | `#8B5CF6` | Ungu brand: outline, fokus, link |
| `--pumpkin` | `#FF7A1A` | Aksi utama (tombol download), angka "1070" |
| `--ecto` | `#7CFF6B` | "Hidup": angka live (tok/s, VRAM), sukses, streaming |
| `--bone` | `#EDE6D6` | Teks utama |
| `--mist` | `#A99BD6` | Teks sekunder |
| `--blood` | `#FF4D6D` | Error |

Kontras WCAG (dihitung dari hex): bone di night 15.8:1, mist di night 7.8:1, ecto di crypt 14.4:1, pumpkin di night 7.5:1 (juga teks night di tombol pumpkin), blood di crypt 5.7:1. Semua lolos AA untuk teks normal. `--ghost` di night hanya 4.6:1, jadi pakai untuk outline dan elemen besar. Untuk teks ungu, pakai `--ghost-soft` (10.0:1 di crypt).

## Aturan pakai

- Wordmark selalu tiga warna: `legacy` bone, `1070` pumpkin, `qi38` ecto. Di HTML: `<span class="wm"><b>legacy</b><i>1070</i><u>qi38</u></span>`.
- Hijau ektoplasma khusus untuk hal yang "hidup" dan terukur (tok/s, status online, token yang sedang di-stream). Jangan dipakai untuk dekorasi.
- Oranye labu khusus untuk satu aksi utama per layar.
- Animasi (`.rise`, kursor streaming) mati otomatis saat `prefers-reduced-motion`.
- Tanpa font atau CDN eksternal, sesuai aturan proyek (tanpa build step).
