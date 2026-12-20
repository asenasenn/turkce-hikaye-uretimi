# Türkçe Hikâye Üretimi: Türkçe GPT-2 İnce Ayarı ve Ablasyon Çalışması

**YZM-A609 Doğal Dil İşleme — 2026–2027 Güz Dönemi Projesi**
Asena Şen (250708028)

| | |
|---|---|
| 📄 Rapor | [`Sen_YZM-A609_Rapor.pdf`](Sen_YZM-A609_Rapor.pdf) |
| 🤗 Ana model (124M) | `asenasenn/turkce-hikaye-gpt2` — [bağlantı](https://huggingface.co/asenasenn/turkce-hikaye-gpt2) |
| 🤗 Medium model (355M) | `asenasenn/turkce-hikaye-gpt2-medium` — [bağlantı](https://huggingface.co/asenasenn/turkce-hikaye-gpt2-medium) |
| 🎬 Demo videosu | [Video bağlantısı](https://youtu.be/n23bK9OqNmM) |

Bu projede, “Bir varmış bir yokmuş, evvel zaman içinde…” gibi bir başlangıç cümlesinden Türkçe hikâye üretmek amacıyla Türkçe ön eğitimli bir GPT-2 modeline ([ytu-ce-cosmos/turkish-gpt2](https://huggingface.co/ytu-ce-cosmos/turkish-gpt2)) tam ince ayar uygulanmıştır. Eğitim verisi, TinyStories veri setinin Türkçe çevirisinden seçilen 20.000 hikâye ile Vikikaynak’tan alınan 64 Ömer Seyfettin hikâyesi ve halk masalından oluşur (epoch başına yaklaşık 4,5 milyon token). Her belgenin sonuna `<|endoftext|>` işareti eklenerek modelin hikâyeyi kendiliğinden bitirmesi sağlanmıştır.

<p align="center"><img src="sekiller/sekil_demo_t08_s94.png" width="850" alt="Demo arayüzü: ana model ve fine-tune öncesi model aynı girdiyle"></p>

## Sonuçlar

Test kümesindeki sonuçlar (ana model için üç eğitim tohumunun ortalaması ± standart sapması):

| Model | Perplexity (çeviri hikâyeler) | Karakter başına bit | EOS kaybı | Perplexity (edebiyat) | Kendiliğinden biten hikâye |
|---|---|---|---|---|---|
| Fine-tune öncesi (124M) | 26,55 | 1,047 | 4,193 | 72,23 | %45 |
| **Ana model (124M)** | **9,23 ± 0,01** | **0,713 ± 0,001** | **0,575 ± 0,032** | **67,18 ± 0,06** | **%93 ± 3** |
| Fine-tune öncesi (355M) | 21,20 | 0,968 | 7,951 | 50,81 | %55 |
| Medium (355M) | 7,36 | 0,640 | 0,642 | 55,24 | %85 |

**Ablasyon çalışması** (ana modelden tek bir ayarı farklı olan deneyler):

| Deney | Değişiklik | Bulgu |
|---|---|---|
| `block128` | Eğitim penceresi 512 → 128 token | EOS kaybı 0,58 → 1,02; kendiliğinden biten hikâye %93 → %80 |
| `ekd_yok` | Warmup, kosinüs azalması ve gradyan kırpma yok | Çeviri hikâyelerde biraz daha iyi, edebî metinlerde yıkıcı unutma (perplexity 67,2 → 74,8) |
| `medium` | 24 katman, 1024 boyut (355M) | En iyi metin kalitesi (perplexity 7,36) ve insan puanı (3,80/5); 1,7× bellek, 2× üretim süresi |

İnce ayar hikâye yapısını ve bitişini öğretirken masal üslubunu zayıflatmıştır: masal girdilerinde “-mış” kipiyle biten cümlelerin oranı fine-tune öncesi %74’ten ince ayar sonrası %3–15’e düşmüştür. Ayrıntılar ve tartışma raporda yer almaktadır.

<p align="center"><img src="sekiller/sekil_ablasyon_egrileri.png" width="750" alt="Deneylerin doğrulama kayıp eğrileri"></p>

## Depo yapısı

```
notebooks/
  Turkce_GPT2_FineTune_Ablasyon.ipynb   Veri önişleme, ince ayar, test ve deneylerin karşılaştırması
  Turkce_Hikaye_Demo.ipynb              Gradio demo arayüzü
  Kor_Degerlendirme_Analiz.ipynb        Kör insan değerlendirmesinin analizi
sonuclar/
  derlem_raporu.json                    Önişleme istatistikleri (incelenen/elenen hikâyeler)
  surumler_ve_tokenlar.json             Yazılım sürümleri ve token sayıları
  deney_karsilastirma.csv               Bütün deneylerin test ve üretim ölçütleri
  deney_ortalama_std.csv                Ana modelin üç tohumunun ortalaması ± standart sapması
  deneyler/<deney>/                     Her deneyin test ölçütleri, üretilen hikâyeler ve eğitim geçmişi
  kor_degerlendirme/                    Kör değerlendirme tablosu, anahtar, puanlar ve özetler
sekiller/                               Rapordaki şekiller
```

## Çalıştırma

Bütün notebook’lar Google Colab’da çalışacak şekilde hazırlanmıştır.

**1. Eğitim ve deneyler** — `notebooks/Turkce_GPT2_FineTune_Ablasyon.ipynb`
1. *Çalışma zamanı → Çalışma zamanı türünü değiştir → T4 GPU*.
2. Kurulum hücresinde Google Drive bağlantısını açın (sonuçlar Drive’a kaydedilir ve oturum kapansa da kaybolmaz).
3. Ayarlar hücresinde `EXPERIMENT` değerini seçin: `ana`, `ana_s43`, `ana_s44`, `block128`, `ekd_yok` veya `medium`.
4. *Tümünü çalıştır.* Notebook ham veriyi Hugging Face’ten indirip işler, modeli eğitir, test eder ve sonuçları kaydeder. Bir deney T4’te yaklaşık 25 dakika (medium için ~1 saat) sürer.
5. Bütün deneyler bittiğinde son bölüm karşılaştırma tablolarını ve kör değerlendirme tablosunu üretir.

**2. Demo** — `notebooks/Turkce_Hikaye_Demo.ipynb`
1. T4 GPU seçip *Tümünü çalıştır.* Modeller varsayılan olarak Hugging Face’ten indirilir (`KAYNAK = 'hf'`).
2. Arayüz notebook içinde ve geçici bir `gradio.live` bağlantısında açılır.

**3. İnsan değerlendirmesi analizi** — `notebooks/Kor_Degerlendirme_Analiz.ipynb` (GPU gerekmez).

### Modeli doğrudan kullanma

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "asenasenn/turkce-hikaye-gpt2"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id)

inputs = tokenizer("Bir varmış bir yokmuş, evvel zaman içinde…", return_tensors="pt")
output = model.generate(**inputs, max_new_tokens=250, do_sample=True, temperature=0.8, top_k=50, top_p=0.95,
                        repetition_penalty=1.1, eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.eos_token_id)
print(tokenizer.decode(output[0], skip_special_tokens=True))
```

## Veri ve lisanslar

- **Sentetik hikâyeler:** [umarigan/tinystories_tr](https://huggingface.co/datasets/umarigan/tinystories_tr), İngilizce [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) setinin Türkçe çevirisi. Veri kartında lisans belirtilmemiştir; özgün TinyStories seti CDLA-Sharing-1.0 lisanslıdır.
- **Edebî eserler:** [wikimedia/wikisource](https://huggingface.co/datasets/wikimedia/wikisource) Türkçe dökümü (20231201.tr). Ömer Seyfettin’in eserleri kamu malıdır.
- **Temel modeller:** [ytu-ce-cosmos/turkish-gpt2](https://huggingface.co/ytu-ce-cosmos/turkish-gpt2) ve [turkish-gpt2-medium](https://huggingface.co/ytu-ce-cosmos/turkish-gpt2-medium) (MIT).
- **Bu depodaki kod:** MIT lisansı. Eğitilmiş modeller, eğitim verisinin lisans durumu nedeniyle yalnızca eğitim ve araştırma amacıyla paylaşılmaktadır.

İşlenmiş derlem ve model ağırlıkları depoya eklenmemiştir: derlem notebook tarafından ham veriden yeniden oluşturulur, ağırlıklar Hugging Face’te paylaşılır.

## Tekrarlanabilirlik

Veri kaynaklarının sürümleri sabitlenmiştir (TinyStories-tr `bd47d6d`, Wikisource `f31a033`). Veri tohumu 42, eğitim tohumları 42/43/44, üretim tohumları 17/29’dur. Deneyler Python 3.13.18, PyTorch 2.14.1 (CUDA 13.0), Transformers 5.24.1 ve NVIDIA Tesla T4 ile yapılmıştır.
