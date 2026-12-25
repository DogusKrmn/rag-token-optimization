# Pilot ölçümleri

Ollama qwen3:8b, sıcaklık 0, düşünme kapalı. Karşılaştırmalarda aynı soru ve sistem istemi kullanıldı. E5 multilingual small ile 256 tokenlık parçalar ve 32 token örtüşme kullanıldı. Top-K 2, BGE reranker ve temizlik kapalı. Makale özeti seçimi açık. Tablodaki sayılar Ollama prompt_eval_count değerleri. Tasarruf toplam giriş üzerinden hesaplandı.

| Veri | Soru | Bağlam sınırı | Full Context | RAG | Azalma |
|---|---:|---:|---:|---:|---:|
| SQuAD ilk 10 paragraf | 6 | 4.096 | 7.458 | 3.572 | %52,1 |
| makale.pdf | 1 | 24.576 | 18.936 | 1.108 | %94,1 |
| makale2.pdf | 1 | 24.576 | 19.495 | 950 | %95,1 |

SQuAD'da ilk 10 paragrafa bağlı ilk altı soru ve config.yaml içindeki kısa yanıt istemi kullanıldı. İki yöntemde de EM ve F1 1,00. Seçilen parçalarda altı referans yanıtından en az birer eşleşme bulundu. İki soru aynı olguyu soruyor. Tüm 500 soru değerlendirilmedi.

PDF yanıtlarında elle kontrol edilen öğeler birinci makalede 1981–2014 ve ARDL, ikincide PISA 2018 ve BRT. İki yöntem de bu dört öğeyi verdi. Sorular ayar seçiminde kullanıldı. Bağımsız bir kalite değerlendirmesi yapılmadı. İndeks önbelleği ve aynı anda yapılan istekler süreleri etkiledi. Hız üstünlüğü çıkarılamaz.

## Hatalar ve ara denemeler

- Önceki arayüz servisinde 512 token, K=5 ile örnek TXT'de tüm parçalar seçildi. İlk soruda tahmini istem 1.222 yerine 1.225, gerçek giriş 1.245 oldu.
- 4.096 sınırında iki PDF için Full Context isteği reddedildi. Özet seçimi olmadan K=3 ilk makalede 1974–2014 dedi, ikinci makalede bilgi bulamadı. Temizlik bu hataları düzeltmedi.
- 24.576 sınırında özet seçimi ve K=3 ile ilk makalenin dönemi düzeldi ancak model ARDL yerine kritik değerlerden söz etti. İkinci makalede iki öğe de doğruydu. K=2 ile iki sorunun da yanıtı tamamlandı. K=4 ve 4.096 sınırında ilk makalede test adı eksik kaldı.
- Ek TXT denemesinde hakemin doğum yeri sorulduğunda model bilgi bulunmadığını belirtti. Reranker açıkken maç tarihini doğru verdi. 256 tokenlık parçada 180 token örtüşme reddedildi.

## On soruluk kesilme testi

Kullanıcı denemesi 6.598 giriş ve 512 çıkışta 7. soruda kesildi. Yeni sürümde makale.pdf, 16.384 bağlam, 480 parça, 32 örtüşme, K=8, temizlik, özet ve reranker açık, düşünme kapalı, sıcaklık 0, otomatik yanıt payı 2.048. Ollama 6.434 giriş ve 1.313 çıkış bildirdi. Toplam 176,21 sn, reranker 43,95 sn. 10 madde tamamlandı. Full Context sığmadığından tasarruf karşılaştırması geçersiz. Birden fazla değişiklik yapıldığı için kalite farkı tek bir ayara bağlanamaz.

2, 5 ve 6. maddelerde ADF/PP, küçük örneklem ve PD doğru bulundu. 7. maddede uzun dönem doğru ancak kısa dönem eksik. 3. maddede bağımlı değişken de açıklayıcılar arasında listelendi. 9. yanıtın bütünlüğü doğrulanmadı. 10. maddede tahmin uydurulmadı.

## 8K hız deneyleri

makale.pdf, 10 soru tek mesajda, Qwen3 8B, sıcaklık 0, düşünme kapalı, 256 token, 32 örtüşme, K=8. Özet seçimi, temizlik ve BGE açık. Sayılar Ollama sayaçlarından. 8.192 bağlamda tam belge sığmadığı için Full Context tasarruf ölçümü yok.

| Koşul | Giriş | Çıkış | Reranker sn | Toplam sn |
|---|---:|---:|---:|---:|
| Kullanıcı ekranı, 16K, eski istem, 20 aday | 3930 | 1169 | 23,90 | 104 |
| 8K, eski istem, 20 aday, ilk çalışma | 3930 | 710 | 31,35 | 89,05 |
| 8K, eski istem, 12 aday, tekrar | 3930 | 1058 | 14,49 | 38,32 |
| 8K, kısa istem, 12 aday, ilk tarayıcı isteği | 4042 | 695 | 19,62 | 63,24 |
| 8K, kısa istem, 12 aday, tekrar | 4042 | 704 | 15,48 | 32,03 |

İlk istekler yerel modelleri yükleme ve indeksleme süresini içerir. Tekrarlar önbellekten yararlanır. Tekil koşular nedensel hız tahmini vermez. Eski istemle 8K testinde cevapların ardından hatalı olarak bilgi bulunamadı ifadesi tekrarlandı. Kısa istemde bu sorun gözlenmedi. 6. soruda model metinde PD yazmasına rağmen Y dedi. 7. soruda kısa döneme ait açıklama seçilen parçalarda yoktu. 8. soruda yorum eksikti. Bunlar kalite açısından başarısız örneklerdir.

### Son sürüm, dönemler ayrı aranıyor

Yukarıdaki 8K kısa istem koşulunda ayrıca dönem araması ve tablo yorumlama talimatı birlikte değişti. İlk tarayıcı isteği 62,04 sn, 4.049 giriş, 753 çıkış. Aynı dosya ve soru tekrarında 33,20 sn, 4.049 giriş, 751 çıkış. Her iki yanıtta PD ve altı dönem katsayısı doğru. İstenen tablo liste biçiminde geldi. CO2 bağımlı değişken ayrımı ve ÇKE açıklaması eksik. Sonuçlar tek makaleye ve aynı sorulara ait. results/periodcold.json ve results/periodwarm.json kayıtlarına bak.

## Kayıtlar

results/squad2.jsonl son kısa test, full.jsonl tam PDF, k2big.jsonl aynı bağlamda K=2, rag.jsonl özetli K=3, k2.jsonl 4.096 sınırında K=2, results.jsonl ilk K=3 ve temizleme denemeleridir. checks.jsonl ek kontrolleri içerir. Yeni testler için README.md içindeki benchmark komutunu kullan.
