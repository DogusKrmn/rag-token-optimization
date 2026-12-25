# RAG ile Token Optimizasyonu

**Bir dil modeli, bir makalenin ne kadarını okuyarak doğru ve eksiksiz cevap verebilir?**

Bu proje, aynı belgeyi ve soruyu yerel çalışan Qwen3-8B modeline iki farklı şekilde göndererek bu soruyu araştırıyor. **Full Context** modunda model belgenin tamamını okuyor. **Optimized RAG** modunda ise makine öğrenmesi modelleri önce soruyla ilgili bölümleri seçiyor. Arayüzde iki yanıtı, modele gönderilen metinleri, token sayılarını ve işlem sürelerini inceleyebilirsiniz.

[Makine öğrenmesi](#makine-öğrenmesi-nerede-kullanılıyor) · [Deneyler](#deneylerden-ne-öğrendik) · [Kurulum](#kurulum) · [Deney kayıtları](EXPERIMENTS.md)

## Neden bağlamı küçültüyoruz?

Bir makaleye “Araştırmada hangi yöntem kullanıldı?” diye sorduğumuzda kaynakçayı ve bütün tabloları modele göndermek çoğu zaman gereksiz. Ancak “Kısa ve uzun dönem sonuçları nasıl farklılaşıyor?” sorusunun cevabı iki ayrı sayfaya yayılabilir. Yalnızca en benzer paragrafı seçmek bu kez cevabın yarısını kaybettirebilir.

Bu yüzden projede başarıyı önce **doğruluk ve bilgi bütünlüğü**, ardından **giriş tokenı ve yanıt süresi** ile değerlendiriyoruz. Özellikle tarihler, sayısal değerler, yüzde işaretleri ve belgede karşılığı olmayan sorular üzerinde duruyoruz.

## Makine öğrenmesi nerede kullanılıyor?

Sistem, önceden eğitilmiş üç modeli farklı görevler için bir araya getiriyor. Projede yeni model eğitimi veya ince ayar yapılmadı. Deneylerin odağı, hangi metinlerin seçildiğinin cevap kalitesine ve hesaplama maliyetine etkisi.

| Aşama | Model | Görevi |
| --- | --- | --- |
| Anlamsal arama | [multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small) | Soruyu ve belge parçalarını sayısal vektörlere dönüştürür. Aynı kelimeleri kullanmasalar bile anlamca yakın metinleri bulmaya yardımcı olur. |
| Yeniden sıralama | [bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3) | Soruyu ve her aday parçayı birlikte okur. Parçanın soruyla ne kadar ilgili olduğunu puanlar. Bu adımın süreye ve doğruluğa etkisini ölçmek için arayüzden kapatılabilir. |
| Yanıt üretimi | [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) | Ollama üzerinden çalışır. Kendisine verilen metinden cevap üretir. Metin yetersizse bunu belirtmesi istenir. |

### Bir soru nasıl işleniyor?

```mermaid
flowchart TD
    A[PDF veya TXT] --> B[Metni çıkar]
    B --> C[Tam belge]
    B --> D[İsteğe bağlı temizleme ve parçalama]
    D --> E[E5 ile belge vektörleri]
    Q[Kullanıcı sorusu] --> F[Anlamsal arama]
    E --> F
    F --> G[BGE ile isteğe bağlı yeniden sıralama]
    G --> H[Parçaları seç ve örtüşen metni birleştir]
    C -->|Full Context| I[Qwen3-8B ve kullanıcı sorusu]
    H -->|Optimized RAG| I
    I --> J[Yanıt, token sayıları ve süreler]
```

**Örnek:** “Finansal gelişme, nüfus yoğunluğu ve alternatif enerji tüketiminin kısa ve uzun dönem etkilerini karşılaştır.”

İlk denemelerde arama yalnızca uzun dönem katsayılarının bulunduğu paragrafı getiriyordu. Model, makalede mevcut olan kısa dönem değerlerini göremiyordu. Bu nedenle sistem artık “kısa ve uzun dönem” ifadesini tanıdığında her dönem için ayrı arama yapıyor. Adayları birleştiriyor, aynı metni iki kez göndermemek için örtüşmeleri kaldırıyor ve seçimi bağlam bütçesiyle sınırlıyor.

Bu örnekte **E5 ve BGE metinlerin ilgisini puanlıyor**. Soruyu bölme, tablo numaralarını eşleştirme, makale özetine yer ayırma ve token bütçesini yönetme ise Python ile uygulanan kurallar. Bu ayrım, deneylerde hangi değişikliğin ne işe yaradığını incelemeyi kolaylaştırıyor.

## Deneylerden ne öğrendik?

### Tam belge ve RAG karşılaştırması

Aşağıdaki pilot deneylerde iki yönteme aynı soru, aynı belge ve aynı üretim ayarları verildi. Giriş sayıları Ollama’nın bildirdiği gerçek değerlerdir. SQuAD satırında altı isteğin toplamı gösteriliyor.

| Deney | Full Context | RAG | Giriş tokenı azalması | Yanıt kontrolü |
| --- | ---: | ---: | ---: | --- |
| SQuAD, 10 paragraf ve 6 soru | 7.458 | 3.572 | %52,1 | İki yöntemde de EM ve F1 1,00 |
| Enerji ve karbon salımı makalesi, 1 soru | 18.936 | 1.108 | %94,1 | Dönem ve ARDL yöntemi doğru |
| PISA ve öğrenci başarısı makalesi, 1 soru | 19.495 | 950 | %95,1 | PISA yılı ve en başarılı yöntem doğru |

Bu pilotta **Top-K 2** seçildi, temizleme ve yeniden sıralama kapatıldı. PDF karşılaştırmalarında bağlam sınırı 24.576 tokendı. Bu ayarlar güncel arayüz varsayılanlarından farklıdır.

> **Sonuçların sınırı**  
> Bu küçük örneklemdeki sorular ayar geliştirmek için de kullanıldı. Sonuçlar, her belgede aynı tasarrufun veya aynı cevap kalitesinin elde edileceğini göstermiyor. Örneğin PISA makalesindeki çoklu soru testinde model, bir tablodaki 12 değeri yanlış aktardı. Başka bir tabloda dokuz hata değerini doğru aktardığı hâlde bir ders için en başarılı algoritmayı yanlış seçti.

### Çoklu sorular ve hız

Enerji makalesine tek mesajda 10 soru sorduğumuz son iki tarayıcı testinde model, üç değişkenin kısa ve uzun döneme ait altı katsayısını da doğru aktardı. İstenen tabloyu liste olarak sundu ve bazı kavramları eksik açıkladı.

| Ölçüm | İlk istek | Aynı belgeyle tekrar |
| --- | ---: | ---: |
| Giriş tokenı | 4.049 | 4.049 |
| Çıkış tokenı | 753 | 751 |
| Toplam süre | 62,04 sn | 33,20 sn |

İkinci istek önbellekteki belge indeksini kullandı. Süreler donanıma ve modellerin bellekte olup olmamasına bağlıdır. Bu deneyde tam belge 8.192 tokenlık bağlama sığmadığı için gerçek bir Full Context tasarruf yüzdesi hesaplanmadı.

## Kurulum

Windows üzerinde Python 3.12, [Git](https://git-scm.com/) ve [Ollama](https://ollama.com/) ile test edildi. Ollama çalışırken PowerShell’de aşağıdaki komutları çalıştırın.

```powershell
git clone https://github.com/DogusKrmn/rag-token-optimization.git
cd rag-token-optimization
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
ollama pull qwen3:8b
.\.venv\Scripts\python.exe app.py
```

Tarayıcı otomatik açılır. Varsayılan adres [localhost:5071](http://localhost:5071). Port doluysa terminalde gösterilen adresi kullanın.

İlk çalıştırmada internet bağlantısıyla bir belge yükleyip varsayılan ayarlarla soru sorun. E5, BGE ve Qwen tokenizer dosyaları indirildikten sonra **`baslat.bat`** ile çevrimdışı başlatabilirsiniz. Sunucuyu durdurmak için terminalde `Ctrl+C` kullanın.

## Kendi belgenizle deneyin

1. **Dosya Ekle** ile metin içeren bir PDF veya UTF-8 TXT yükleyin. Dosya sınırı 50 MB. Taranmış PDF’ler için önce OCR gerekir.
2. **Optimized RAG** modunda bir soru sorun. Birden fazla soru için her maddeyi yeni satırda numaralandırın. Belge soruları birbirinden bağımsız işlenir.
3. Yanıtın altındaki parçaları açın. Cevabı destekleyen cümlelerin, tablo satırlarının ve sayfa numaralarının gerçekten getirildiğini kontrol edin.
4. Aynı belgeyi **Full Context** modunda aynı soruyla deneyin. Belge sığmazsa iki mod için de yeterli ve eşit bir bağlam sınırı seçin.
5. Soruyu, modeli ve üretim ayarlarını sabit tutarak yalnızca bir parametreyi değiştirin. Örneğin yeniden sıralamayı kapatıp hangi kaynakların ve cevapların değiştiğine bakın.

### Varsayılan belge ayarları

| Ayar | Değer | Ne değiştirir? |
| --- | --- | --- |
| Parça boyutu / örtüşme | 256 / 32 E5 tokenı | Parça sınırlarında ne kadar ortak metin kalacağını belirler. |
| Reranker | Açık, 12 aday | BGE’nin değerlendirdiği aday sayısıdır. Top-K daha yüksekse aday sayısı da artar. |
| Top-K | 8 | Tüm alt soruların paylaşacağı en fazla parça sayısıdır. |
| Temizlik / kaynakça çıkarma | Açık / kapalı | Tekrarlanan kenar satırlarını azaltır. Çıkarılan satırlar arayüzde incelenebilir. |
| Makale özetini dahil et | Açık | Uygun bir özet başlığı bulunursa bir parçayı özete ayırır. |
| Bağlam / yanıt sınırı | 8.192 / otomatik | Düşünme kapalıyken tek soruya 1.024, çoklu soruya 2.048 token yanıt payı ayırır. |

**Ölçümleri okurken** arayüzdeki `≈` değerlerinin Qwen tokenizer tahmini olduğunu unutmayın. E5 ile ölçülen parça uzunluğu, Qwen giriş tokenı sayısından farklı olabilir. Gerçek tasarrufu iki geçerli çalıştırmadaki Ollama giriş sayaçlarıyla hesaplayın.

```text
Giriş tokenı tasarrufu (%) = 100 × (1 − RAG giriş tokenı / Full Context giriş tokenı)
```

<details>
<summary>Terminalden soru sorma ve pilot deneyi çalıştırma</summary>

Arayüz ve terminal aynı [RAG servisini](rag_service.py) kullanır. Aşağıdaki örnekte PDF yolunu kendi dosyanıza göre değiştirin.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py src/ask_file.py "makale.pdf" "Hangi yöntem kullanıldı?" --num-ctx 24576
& $py src/ask_file.py "makale.pdf" "Hangi yöntem kullanıldı?" --mode full --num-ctx 24576
```

SQuAD pilotu için internet bağlantısıyla veriyi hazırlayın. Uygulama sunucusu 5071 portunda çalışırken testi başlatın.

```powershell
& $py src/prepare_data.py
& $py benchmark.py
```

[benchmark.py](benchmark.py) varsayılan olarak ilk 10 paragrafla ilişkili altı soruyu çalıştırır. İki makale testini de çalıştırmak için `makale.pdf` ve `makale2.pdf` içeren dizini ve sunucu portunu belirtin.

```powershell
& $py benchmark.py "$HOME\Desktop" 5071
```

PDF’ler ve ham deney kayıtları depoda bulunmuyor. Farklı makalelerle çalışırken betikteki soruları kendi belgelerinize uyarlayın. Eski [generate.py](src/generate.py) deneyindeki Full Context seçeneği yalnızca doğru cevabın bulunduğu paragrafı kullanır. Tam belge karşılaştırması için arayüzü veya `benchmark.py` dosyasını kullanın.

</details>

## Proje dosyaları

| Dosya | Görevi |
| --- | --- |
| [app.py](app.py) · [index.html](index.html) | Yerel web sunucusu, sohbet ekranı ve performans paneli |
| [rag_service.py](rag_service.py) | Belge indeksi, çoklu soru araması, yeniden sıralama ve Ollama çağrıları |
| [src/clean_document.py](src/clean_document.py) | PDF/TXT okuma, temizleme ve çıkarılan satırların kaydı |
| [src/retrieve.py](src/retrieve.py) · [src/common.py](src/common.py) | Vektör araması, token sayımı ve değerlendirme işlevleri |
| [EXPERIMENTS.md](EXPERIMENTS.md) | Deney koşulları, ölçülen sonuçlar ve başarısız örnekler |

Belge işleme ve yanıt üretimi yerel bilgisayarda gerçekleşir. Sohbetler tarayıcının yerel depolamasında kalır. Sayfa yenilendiğinde kaynak parçalarını tekrar görmek için belgeyi yeniden seçmeniz gerekir.
