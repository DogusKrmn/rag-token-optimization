# Qwen3 Belge Stüdyosu

PDF ve TXT belgeleri üzerinde tam metin ile RAG yöntemlerini karşılaştıran yerel Python uygulaması. Ollama üzerinde Qwen3-8B ile çalışır. İlgili parçaları multilingual-e5-small ile bulur ve isteğe bağlı olarak BGE reranker ile sıralar. Amaç giriş tokenlarını azaltırken cevap doğruluğunu ölçmektir.

## Windows kurulumu

Python 3.12 ve Ollama kurulu olmalı. Proje klasöründe PowerShell açıp şu komutları çalıştır.

    python -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    ollama pull qwen3:8b
    .\.venv\Scripts\python.exe app.py

İlk çalıştırmada internet bağlantısıyla bir PDF ya da TXT üzerinde varsayılan RAG ayarlarıyla soru sor. Böylece embedding modeli, reranker ve Qwen tokenizer indirilir. Sonraki açılışlarda çevrimdışı başlatıcı kullanılabilir.

## Kullanım

**baslat.bat** dosyasına çift tıkla. Tarayıcı açılır. Sunucuyu kapatmak için terminalde Ctrl+C kullan.
Varsayılan adres http://localhost:5071/ olup port doluysa terminalde yazan adres kullanılır.
HTML dosyasını doğrudan açma.

1. Normal sohbet için **Normal** seç. Belge için **Dosya Ekle** ile metin içeren bir PDF veya UTF-8 TXT seç. Dosya sınırı 50 MB. Yeni belge öncekinin yerini alır.
2. **qwen3:8b** seçili kalsın. **Optimized RAG** ile sorunu yaz. Her belge sorusu bağımsızdır. Önceki soruya gönderme yapıyorsan konuyu tekrar belirt.
3. Yanıt altında parçaları açıp kontrol et. PDF sayfaları birden başlar. Bunlar modele gönderilen pasajlardır. Yanıtın her cümlesinin doğruluğunu garanti etmez.
4. Aynı dosya ve soruyla **Full Context** seçip tekrar gönder. Büyük belgelerde önce Ayarlar üzerinden iki yöntem için de aynı bağlamı seç. Denenen iki makalede 24.576 yeterli oldu. Uzun bağlam daha fazla bellek ve zaman kullanabilir.
5. **≈** işaretli sayaçlar Qwen tokenizer tahminleridir. Gerçek giriş tasarrufu için iki Ollama giriş sayısını kullan. Yüzde tasarruf = 100 × (1 − RAG girişi / Full Context girişi).

Varsayılan parça uzunluğu 256 E5 tokenı, örtüşme 32 ve Top-K 8. Örtüşme en fazla parça boyutunun yarısıdır. Varsayılan bağlam 8.192 tokendır. Temizlik ve BGE reranker açıktır. Reranker, belgede yeterli parça varsa 12 adayı değerlendirir. Top-K daha büyükse aday sayısı Top-K olur. Akademik PDF'lerde özet başlığı içeren parça bir yer kullanabilir. Ayrıntı sorularında bu ayarı kapatmayı dene. Temizleme ve kaynakça çıkarma isteğe bağlıdır. Kaynakça çıkarma sonraki metni de etkileyebilir. Silinen satırları yanıtta kontrol et.

Sohbet ve yanıtlar tarayıcının yerel depolamasında tutulur. Kaynak parçaları ve çıkarılan satırlar sayfa yenilenince kaybolur. Yeniden soru sormak için dosyayı tekrar seç.

## Çoklu soru ve uzun yanıtlar

Standart belge istemi kısa ve doğrudan cevap ister. Daha uzun bir açıklama gerekiyorsa soruda belirt. Her soruyu yeni satıra numaralı yaz. Sistem en fazla 30 alt soruyu ayrı arar, ortak parçaları birleştirir. Top-K tüm soruların paylaştığı parça sayısıdır. Çoklu sorularda tek soruya göre daha fazla parça gerekebilir.

Belge çubuğundaki Yanıt sınırı hem Full Context hem Optimized RAG için geçerlidir. Otomatik ayarda düşünme kapalıyken tek soruya 1.024, çoklu soruya 2.048 token ayrılır. Düşünme açıkken bu değerler 2.048 ve 4.096 olur. Manuel seçimler dahil üst sınır bağlamın üçte biridir. Kullanılmayan yanıt payı üretilmiş token sayılmaz. Bu pay girişe ayrılabilen alanı azaltır.

## Yerel ortam

Başlatıcı proje içindeki .venv ortamını, yoksa eski rag-token-opt2 ortamını veya sistem Python kurulumunu kullanır. Arayüzün JS ve CSS dosyaları yereldir.

Proje dizininden PowerShell ile terminal örneği

    $py = ".\.venv\Scripts\python.exe"
    $env:HF_HUB_OFFLINE = "1"
    & $py src/ask_file.py "$HOME\Desktop\makale.pdf" "Hangi yöntem kullanıldı?"
    & $py src/ask_file.py "$HOME\Desktop\makale.pdf" "Hangi yöntem kullanıldı?" --mode full --num-ctx 24576

Veri kümeleri, kullanıcı belgeleri, yerel modeller ve ham sonuçlar depoya dahil edilmez. SQuAD verisini ilk kez hazırlamak için internet erişimiyle proje kökünde şu komutları çalıştır. PDF dizinini vermezsen yalnızca SQuAD alt kümesi çalışır. PDF testi için dizinde makale.pdf ve makale2.pdf bulunmalıdır. Pilot test eski deney ayarlarını kullanır. Ölçümlerin kapsamı ve sınırlılıkları [deney notlarında](EXPERIMENTS.md) açıklanmıştır.

    $env:HF_HUB_OFFLINE = "0"
    & $py src/prepare_data.py
    & $py benchmark.py
