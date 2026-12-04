# MODELS.md — manifest model untuk tarball rilis (issue #87)

`start.sh` memakai set **bonsai25** secara default. Semua unduhan lewat `./get_models.sh`
(curl saja, resumable, diverifikasi sha256). Sumber: `prism-ml` di Hugging Face.

## Default: Ternary Bonsai 2.5 27B (set `bonsai25`)

| Berkas | Ukuran | SHA256 (awalan) |
|---|---|---|
| `Ternary-Bonsai-2.5-27B-PTQ1_0.gguf` | 5.993.834.848 B (5,99 GB) | `929560ec9d37…dbbe` |
| lokasi | `~/models/27b-bonsai-2.5/` | |

- Repo: `prism-ml/Ternary-Bonsai-2.5-27B-GGUF`
- Dipakai dengan: `qwen38-engine -m <file> --server` (start.sh mengurus flag)
- Angka terukur (GTX 1070 Ti, 8 GB): decode 4K **30,35 tok/s** (55,79 dengan MTP),
  102K **19,39 tok/s**, konteks hingga 126.976 token. Sumber: `bench/max_tps/RESULTS.md`.

## Set lain (`./get_models.sh <set>`)

| Set | Isi | Ukuran |
|---|---|---|
| `bonsai25-mtp` | `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf` — head MTP blk.64 | 6,23 GB |
| `bonsai2` | `Ternary-Bonsai-2-27B-PTQ1_0.gguf` + `Ternary-Bonsai-2-27B-Q2_0.gguf` | 5,95 + 7,63 GB |
| `qwen` | `Qwen3.8-27B-UD-Q4_K_M.gguf` — referensi hibrida CPU/GPU | 16,56 GB |
| `looped` | adapter Looped v3.1 (ckpt_200) + v3 (ckpt_final), rev `1217684…` | 2 × 240 MB |

Catatan hash: revisi looped disematkan satu versi; hash v3.1 json yang benar
`…068d61fb` (tabel README repo sumber salah tulis `…06801fb`).

## Verifikasi manual

```bash
sha256sum ~/models/27b-bonsai-2.5/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf
# 929560ec9d37cf3cadd4b00cc87b51c570082a628dd830b4692dc0b2ed18dbbe
```
