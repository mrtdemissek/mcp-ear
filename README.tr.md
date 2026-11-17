# mcp-ear 👂

**Yapay zeka asistanları için bir kulak.** Claude gibi dil modelleri ses hakkında konuşabilir, hatta ses üretebilir. Ama çoğu sesi dinleyemez. `mcp-ear`, Claude'a (ya da MCP destekleyen herhangi bir yapay zekaya) bilgisayarınızdaki ses dosyalarını dinleme yeteneği kazandıran bir [MCP](https://modelcontextprotocol.io) sunucusudur:

- 🗣️ **Konuşmayı duyar:** yerel Whisper modeliyle yazıya döker (Türkçe dahil 90+ dil, internetsiz, ücretsiz)
- 🎵 **Müziği duyar:** tempo, ritim, ses aralığı, melodinin notaları, ton (tonalite)
- 🔊 **Sesi duyar:** ses seviyesi, dinamik, sessizlikler, frekans dengesi, gürültü mü ton mu
- 👁️ **Sesi görür:** spektrogram görüntüsü üretir, böylece görebilen bir model sesin neye benzediğine bakabilir

Her şey kendi bilgisayarınızda çalışır. API anahtarı gerekmez ve hiçbir ses dışarı gönderilmez.

[English README](README.md)

## Araçlar

| Araç | Ne yapar |
|---|---|
| `audio_info` | Süre, örnekleme hızı, kanal sayısı, biçim |
| `listen` | Konuşmayı ya da şarkı sözlerini zaman damgalarıyla metne çevirir, dili kendisi tanır. Şarkılarda kendiliğinden "müzik modu"na geçer. Whisper'ın uydurduğu bilinen satırları ("Altyazı …", "Müzik çalıyor") ayıklar |
| `analyze` | Ses seviyesi, sessizlikler, tempo, perde aralığı, ton tahmini, frekans bantları, sade dilde ipuçları |
| `melody` | Nota dizisi (ör. Do Re Mi → `C4 D4 E4`), zamanlama ve sapma (cent) |
| `spectrogram` | PNG görüntü: dalga formu + mel spektrogram + perde çizgisi |

Tüm araçlara dosyanın tam yolu (`path`) verilir. Çoğu, uzun dosyaların bir kısmına odaklanmak için `start` / `duration` (saniye) de alır.

**Biçimler:** WAV, FLAC, OGG ve MP3 doğrudan çalışır. M4A, AAC, OPUS, WEBM ve video dosyaları (MP4, MOV…) için [ffmpeg](https://ffmpeg.org/download.html) gerekir.

## Kurulum

Python 3.10 veya üstü gerekir. En kolay yol [uv](https://docs.astral.sh/uv/getting-started/installation/) kullanmaktır.

### Claude Code

```bash
claude mcp add ear -- uvx --from git+https://github.com/mrtdemissek/mcp-ear mcp-ear
```

### Claude Desktop

*Ayarlar → Geliştirici → Yapılandırmayı Düzenle* yolunu izleyip `claude_desktop_config.json` dosyasına şunu ekleyin:

```json
{
  "mcpServers": {
    "ear": {
      "command": "uvx",
      "args": ["--from", "git+https://github.com/mrtdemissek/mcp-ear", "mcp-ear"]
    }
  }
}
```

Claude Desktop'ı yeniden başlatın ve ondan bir dosyayı tam yoluyla dinlemesini isteyin. Örnek: *"C:\Kayıtlar\not.m4a dosyasında ne söyleniyor?"*

> **İlk çalıştırma:** bağımlılıklar birkaç yüz MB tutar. İlk `listen` çağrısında Whisper modeli iner (`small` ≈ 480 MB). Sonrasında internetsiz çalışır.

## Ayarlar

| Değişken | Varsayılan | Anlamı |
|---|---|---|
| `MCP_EAR_WHISPER_MODEL` | `small` | `tiny` … `large-v3`. Model büyüdükçe daha doğru ama daha yavaş çalışır. Türkçe için `medium` önerilir |
| `MCP_EAR_DEVICE` | `auto` | `auto`, `cpu`, `cuda`. Ekran kartı kullanılamazsa kendiliğinden işlemciye geçer |

## Dürüst sınırlar

- Ses **ölçülür**, *hissedilmez*. "Konuşmaya benziyor", "gürültü gibi" gibi ipuçları tahmindir.
- Şarkı sözleri konuşmadan çok daha zordur, bazı kelimeler yanlış duyulabilir. Canlı akustik bir Türkçe şarkıyla yaptığımız testte `medium` modeli satırların çoğunu doğru ya da doğruya çok yakın çıkardı, ama yine de bazı kelimeleri yanlış duydu.
- `melody` tek ses ya da tek enstrümanda en iyi sonucu verir.
- Ses olaylarını (köpek havlaması, kapı zili, alkış) henüz tanımaz, konuşmacıları ayırt etmez ve canlı mikrofonu dinlemez. Bunlar yol haritasında.

## Lisans

MIT
