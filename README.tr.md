# mcp-ear 👂

**Yapay zeka asistanları için bir kulak.** Claude gibi dil modelleri ses hakkında konuşabilir, hatta ses üretebilir. Ama çoğu sesi dinleyemez. `mcp-ear`, Claude'a (ya da MCP destekleyen herhangi bir yapay zekaya) bilgisayarınızdaki sesleri dinleme ve onları bir insanın duyacağı gibi anlatma yeteneği kazandıran bir [MCP](https://modelcontextprotocol.io) sunucusudur:

- 👂 **İnsan gibi dinler:** tek çağrıda (`perceive`) ortamın genel resmi, dikkat çeken/tehlikeli sesler, hangi sesin ne zaman duyulduğu, konuşan kişinin sesi, müzik, arka plan, sesin nasıl *hissettirdiği* ve nereden geldiği; insan dikkatinin sırasıyla
- 🐕 **Sesleri tanır:** 521 gündelik ses türü: köpek havlaması, kedi miyavlaması/mırlaması, kuşlar, araba, motosiklet, rölantide ya da gaz veren motor, yanından geçen araç, siren, rüzgâr, yağmur, kapı, kapı çalma, cam kırılması, öksürük, hapşırık, gülme, ağlama…
- 🎭 **Kişinin nasıl konuştuğunu duyar:** duygu (sinirli, mutlu, üzgün, korkmuş, tiksinmiş, nötr; ayrıca enerji düzeyi ve olumlu/olumsuz ton) ve sesin durumu: kısık/boğuk, nefesli, gergin, yorgun/halsiz, fısıltı, hastalık (soğuk algınlığı) belirtileri. İstenirse kişinin normal sesiyle karşılaştırır
- 🧠 **Ölçmekle kalmaz, algılar:** algılanan yükseklik (son), keskinlik/tizlik, pürüzlülük, dalgalanma, tonalite, hoşluk ve rahatsız edicilik; insanı irkilten ani sesler; arka plan ile ön plan ayrımı; yankıdan oda büyüklüğü; stereo kayıtta sağ/sol yön ve hareket; yaklaşma, uzaklaşma, yanından geçme (Doppler)
- 🗣️ **Konuşmayı duyar:** yerel Whisper modeliyle yazıya döker (Türkçe dahil 90+ dil, internetsiz, ücretsiz)
- 🎵 **Müziği duyar:** duygu/hava, tarz, çalgılar, tempo, ritim, ses aralığı, melodinin notaları, ton (tonalite)
- 👁️ **Sesi görür:** spektrogram görüntüsü üretir, böylece görebilen bir model sesin neye benzediğine bakabilir
- 🎙️ **Canlı dinler:** isteğe bağlı olarak mikrofondan kayıt alır

Her şey kendi bilgisayarınızda çalışır. API anahtarı gerekmez ve hiçbir ses dışarı gönderilmez.

[English README](README.md)

## Nasıl görünür

> **Siz:** `C:\Kayıtlar\sokak.wav` dosyasını dinle. Ne oluyor?
>
> **Claude:** *(`perceive` çağırır)* Arkada rüzgâr olan yaklaşık 20 saniyelik bir kayıt: tam önünüzde biri, alçak ve biraz olumsuz tonlu bir sesle konuşuyor. Sağ tarafta bir köpek iki kez havlıyor, yaklaşık 4. ve 11. saniyede (ikisi de ani ve yüksek, insanı irkiltir). 13. saniyeden itibaren bir araç en soldan gelip sağa doğru geçiyor; önce yükselip sonra uzaklaşıyor. Altta sürekli, alçak bir uğultu var. Ses biraz boğuk gelebilir ama kayıt gürültülü, o yüzden buna fazla anlam yüklemem.

Bu, gerçek bir test sahnesinin çıktısına dayanıyor (CREMA-D'den *üzgün* tonda cümleler okuyan bir oyuncu ortada, ESC-50'den gerçek köpek havlamaları sağda, soldan sağa geçen bir motor kaydı ve rüzgâr). Araç köpeği ve sağda olduğunu, soldan sağa geçen aracı ve sesteki gürültü uyarısını doğru buldu. Sınırlarını da gösterdi: oyuncu *üzüntü* oynuyordu, model "tiksinme" duydu; olumsuz tonu yakaladı ama tam duyguyu değil. Ayrıntılı İngilizce çıktı için [English README](README.md).

## Araçlar

| Araç | Ne yapar |
|---|---|
| `perceive` | **Buradan başlayın.** İnsan gibi dinler: ortam ve seslerin zaman çizelgesi, alarm ve irkilten anlar, konuşan ses (duygu, ses durumu, sözler), müzik, arka plan, algılanan his, oda, yön ve hareket. Kısa bir `narrative` (anlatım) ve ayrıntıları döndürür |
| `identify_sounds` | Ses olayı tanıma (YAMNet ile 521 AudioSet sınıfı): ana sesler, güven puanlı zaman çizelgesi, belirsiz seslerde alternatifler (`or_maybe`), iç/dış mekân tahmini, dikkat isteyen sesler, öksürük/iç çekme/gülme |
| `find_sound` | Belirli bir ses var mı, ne zaman? Ör. `["dog", "glass", "door"]` (İngilizce sınıf adları; Claude çevirir). Listede olmayan bir ses (ör. "pencere açılması") için benzer sınıflar önerir ("Sliding door", "Squeak", "Creak"…) |
| `hear_voice` | Konuşan kişi nasıl görünüyor: duygu olasılıkları, enerji ve ton, tonlama, hız, duraklamalar, ses gücü, ses durumu (kısık, nefesli, gergin, yorgun, fısıltı, hastalık belirtileri) ve gerekçeleri, zaman içinde duygu. `baseline_path` ile aynı kişinin normal sesine göre karşılaştırır |
| `listen` | Konuşmayı ya da şarkı sözlerini zaman damgalarıyla metne çevirir, dili kendisi tanır. Şarkılarda kendiliğinden "müzik modu"na geçer. Whisper'ın uydurduğu bilinen satırları ("Altyazı …", "Müzik çalıyor") ayıklar |
| `analyze` | Ses seviyesi, sessizlikler, tempo, perde aralığı, ton tahmini, frekans bantları, sade dilde ipuçları |
| `melody` | Nota dizisi (ör. Do Re Mi → `C4 D4 E4`), zamanlama ve sapma (cent) |
| `spectrogram` | PNG görüntü: dalga formu + mel spektrogram + perde çizgisi |
| `audio_info` | Süre, örnekleme hızı, kanal sayısı, biçim |
| `record` | Mikrofondan N saniye kaydedip WAV'a yazar (isteğe bağlı, `mcp-ear[mic]` gerekir) |

Tüm araçlara dosyanın tam yolu (`path`) verilir. Çoğu, uzun dosyaların bir kısmına odaklanmak için `start` / `duration` (saniye) de alır.

## Kulak nasıl çalışır

**Sesleri tanıma.** Google'ın AudioSet üzerinde eğitilmiş [YAMNet](https://github.com/tensorflow/models/tree/master/research/audioset/yamnet) modeli her ~1 saniyelik pencere için 521 ses sınıfını puanlar. mcp-ear, YAMNet'in orijinal ağırlıklarını küçük bir numpy uyarlamasıyla çalıştırır; TensorFlow ya da PyTorch kurmak gerekmez, Windows, macOS ve Linux'ta aynı çalışır. Ham puanların üzerine bir dinleyicinin yaptığını yapar: algılamaları zaman çizelgesinde olaylara dönüştürür, "Köpek" dediyse ayrıca "Hayvan" demez, sesleri gündelik kategorilere ayırır, insanın tepki verdiği sesleri işaretler (alarm, çığlık, cam kırılması, bebek ağlaması, kapı çalınması) ve ses belirsizse ikinci bir tahmin verir. Hiç ayar yapmadan, [ESC-50](https://github.com/karolpiczak/ESC-50) çevresel ses testinin 400 kaydının 318'inde (%80) doğru sesi ilk 5 tahmininde bulur; kaçırdıkları insana benzer karışıklıklardır (gıcırdayan kapıyı ağlama, çamaşır makinesini motor sanmak gibi).

**Sesi okumak.** İnsanlar bir sesteki ruh hâlini ve sağlık durumunu birkaç ipucundan duyar; mcp-ear da aynılarını ölçer: perde yüksekliği, aralığı ve hareketi; ses yüksekliği ve değişimi; konuşma hızı, duraklamalar; ve [Praat](https://www.fon.hum.uva.nl/praat/) ile ses kalitesi: jitter, shimmer, harmonik/gürültü oranı, kepstral tepe belirginliği (ses kısıklığının standart klinik ölçüleri), spektral eğim (ses gücü), formantlar (artikülasyon). Küçük bir duygu modeli [CREMA-D](https://github.com/CheyneyComputerScience/CREMA-D) üzerinde eğitildi (7.442 kayıt, 91 oyuncu, 6 duygu). Eğitimde hiç duymadığı konuşmacılarda doğru duyguyu **%54** oranında bulur (6 duygu, şans düzeyi %17). Karşılaştırma için: CREMA-D yazarlarına göre insan değerlendiriciler yalnızca sesten amaçlanan duyguyu yaklaşık %41 oranında tanıyabilmiş. Ses durumu (kısık, nefesli, gergin, yorgun, fısıltı) sağlıklı ses normlarına, ya da `baseline_path` verilirse kişinin kendi normal sesine göre değerlendirilir. Öksürük, hapşırık, burun çekme, boğaz temizleme, hırıltı, iç çekme, gülme ve ağlama YAMNet'ten gelir.

**Algılamak.** Kulak desibel duymaz. mcp-ear şunları modeller: algılanan yükseklik (Zwicker tarzı, son ve fon; ayrıca ITU-R BS.1770 LUFS), keskinlik (DIN 45692, acum), pürüzlülük (asper) ve dalgalanma (vacil), tonalite, duyusal hoşluk ve psikoakustik rahatsızlık. Modeller birimlerin tanımlarına göre doğrulanmıştır (1 kHz 40 dB = 1 son, 60 dB ≈ 4, 80 dB ≈ 16). Ayrıca sabit arka planı (vızıltı, cızırtı, uğultu) ön plandan ayırır, insanı irkilten ani ses sıçramalarını yakalar, sesin sönümlenmesinden yankı süresini (oda büyüklüğü) tahmin eder, stereo kayıtta kanallar arasındaki seviye ve zaman farkından (iki kulak gibi) her sesin yönünü ayrı ayrı bulur, yaklaşan, uzaklaşan ve Doppler etkisiyle yanından geçen sesleri fark eder.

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

> **İlk çalıştırma:** bağımlılıklar birkaç yüz MB tutar. İlk ses tanımada YAMNet ağırlıkları (15 MB, sağlama toplamıyla doğrulanır), ilk yazıya dökmede Whisper modeli iner (`small` ≈ 480 MB). Sonrasında internetsiz çalışır.

**Canlı mikrofon (isteğe bağlı):** `pip install "mcp-ear[mic] @ git+https://github.com/mrtdemissek/mcp-ear"`

## Ayarlar

| Değişken | Varsayılan | Anlamı |
|---|---|---|
| `MCP_EAR_WHISPER_MODEL` | `small` | `tiny` … `large-v3`. Model büyüdükçe daha doğru ama daha yavaş çalışır. Türkçe için `medium` önerilir |
| `MCP_EAR_DEVICE` | `auto` | `auto`, `cpu`, `cuda`. Ekran kartı kullanılamazsa kendiliğinden işlemciye geçer |
| `MCP_EAR_CACHE` | kullanıcı önbellek klasörü | İndirilen ağırlıkların tutulduğu yer |
| `MCP_EAR_YAMNET_WEIGHTS` | — | Yerel bir `yamnet.h5` dosyasının yolu (tamamen internetsiz kurulum için) |
| `MCP_EAR_FULL_SCALE_SPL` | `93` | Mutlak yükseklik (son) için varsayılan dinleme seviyesi |

## Dürüst sınırlar

- Ses **ölçülür ve modellenir**, *yaşanmaz*. Etiketler, duygular ve "his" kelimeleri model çıktısı ve sezgisel tahminlerdir; Claude'a bunları izlenim olarak aktarması söylenir.
- **Yalnızca sesten duygu okumak, insanlar için bile belirsizdir.** Model oyuncuların İngilizce canlandırmalarıyla eğitildi; gerçek duygular daha incedir, başka diller ve kültürler ipuçlarını değiştirir. En çok belirgin farklarda (sakin / sinirli, neşeli / düşük) ve aynı kişinin normal sesine göre değişimlerde işe yarar. Sözlerle ve bağlamla birlikte değerlendirin.
- **Ses durumu bir teşhis değildir.** "Kısık", "yorgun" ya da "hastalık belirtisi" sesin nasıl duyulduğunu anlatır; kötü bir mikrofon, gürültülü bir oda ya da bağıran bir oyuncu da benzer görünebilir.
- Ses tanıma 521 AudioSet sınıfını bilir. Bunların dışındaki sesler (ör. "pencere açılması", "çamaşır makinesi") ancak benzer sınıflarla (gıcırtı, sürgülü kapı; vızıltı, uğultu) yakalanabilir ve bazı sesler gerçekten birbirine karışır.
- Dosya ne kadar yüksek çalınacağını bilmez: mutlak yükseklik tipik bir ses seviyesi varsayar. Karşılaştırmalar mutlak değerlerden daha güvenilirdir. Yön için stereo kayıt gerekir; uzaklık yalnızca kabaca tahmin edilir.
- Şarkı sözleri konuşmadan çok daha zordur, bazı kelimeler yanlış duyulabilir. Türkçe şarkılar için `medium` model önerilir.
- `melody` tek ses ya da tek enstrümanda en iyi sonucu verir. Konuşmacıları ayırt etme ("kim ne zaman konuştu") henüz yok.

Üçüncü taraf modeller ve veriler (YAMNet, CREMA-D'den türetilen duygu modeli) lisanslarıyla birlikte [NOTICE.md](NOTICE.md) dosyasında listelenmiştir.

## Lisans

MIT
