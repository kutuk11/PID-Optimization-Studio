# PID Optimization Studio V2.2

Kayseri Üniversitesi – Bilgisayar Mühendisliği Yüksek Lisans  
Zeki Optimizasyon Teknikleri | Ahmet Kütük  
Proje: Endüstriyel pompa sisteminde PID katsayılarının zeki optimizasyon yöntemleriyle belirlenmesi.

## Amaç
Tek bir pompanın debisini hedefe yaklaştıran Kp, Ki ve Kd değerlerini bulmak; aynı değerlendirme bütçesi altında DE, NSGA-II, CMA-ES, Bayesçi optimizasyon ve öğrenilmiş başlangıçlı CMA-ES (L2O yaklaşımı) yöntemlerini karşılaştırmak. Model gerçek pompa uygulamasından esinlenir; saha ölçümleriyle doğrulanmış bir dijital ikiz değildir. Gerçek bir sürücüye komut göndermeyen çevrimdışı simülasyondur.

## Hızlı çalıştırma
- **Windows portable:** Ayrı portable ZIP'in tamamını ayıkla. Ana klasördeki `PID_Studio.exe` dosyasını aç (Windows 10/11 x64). `app` ve `runtime` klasörleri EXE ile birlikte kalmalı. Sonuçlar `app/results_gui` ve `app/results_batch` altında oluşur. Kurulum ve internet gerekmez. Bu başlatıcı Linux'ta çapraz derlenmiştir; Windows üzerinde son açılış kontrolü yapılmalıdır.
- **Kaynak kod:** Python 3.12 x64 ve VS Code ile aşağıdaki işlemleri proje kökünde yap. İlk kurulum internet gerektirir. Alternatif olarak `CALISTIR.bat` kullanılabilir.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe main.py
```

## Model ve deney tasarımı
- Örnekleme: 0,5 s; ölçüm gecikmesi: 0,5 s (bir örnek); simülasyon süresi: 3600 s. Önceki sürümdeki 300/260 s gecikmeler kullanılmaz.
- Sürücü 30–50 Hz aralığında; 35 Hz altında model debisi sıfır. 50 Hz'de nominal debi 112 m³/h; debi modeli birinci dereceden, zaman sabiti 45 s. Frekans değişimi 0,1 Hz/s ile sınırlı, türev filtresi ve koşullu integral (anti-windup) var.
- Nominal hedef 90 m³/h. Ayrı doğrulamada zaman sabiti 60 s, hedef 1800. saniyede 90'dan 75 m³/h'ye iner; 2700. saniyede debi kapasitesine %10 azalma uygulanır. Doğrulama parametreleri optimizasyonda kullanılmaz.
- Karar vektörü x = [Kp, Ki, Kd]; sınırlar [0,0.4], [0,0.003], [0,5]. Başlangıç PID: [0.10, 0.0025, 0].
- MAE: gerçek model debisinin hedefe göre zaman ortalamalı mutlak hatası (m³/h). TV: frekansın toplam mutlak değişimi (Hz). TV doğrudan enerji ölçümü değildir.
- Amaçlar: f1=MAE/90, f2=TV/100; J=0.9*f1+0.1*f2. DE, CMA-ES ve BO J'yi en aza indirir; NSGA-II iki amacı birlikte değerlendirir, nihai Pareto cephesinden en küçük J seçilir.
- Ana deney: 30 koşu, seed 42–71, yöntem başına 120 online FEs (toplam 18.000). DE ve NSGA-II NP=10, CMA-ES λ=8 ve σ=0.25. FEs eşitliği zaman eşitliği anlamına gelmez. L2O ayrıca 24 sentetik eğitim görevi ×240 FEs=5760 offline FEs kullanır. Gecikme sentetik görevlerde de 0,5 s; diğer model ve hedef parametreleri çeşitlendirilir. Öğrenilmiş model ridge regresyonla CMA-ES başlangıç merkezi tahmin eder, tam bir öğrenilmiş optimizatör değildir.

## Arayüz sekmeleri
1. **Simülasyon:** PID ve model parametrelerini değiştir; debi, ölçüm, sürücü frekansı ve metrikleri izle.
2. **Optimizasyon:** DE ve NSGA-II canlı ilerleme, Pareto grafiği ve operatör ayarları. NumPy çekirdeği veya SciPy/pymoo referansını seç.
3. **Sonuçlar:** Kayıtlı klasörden grafikler ve PID tablosu; Pareto adayları; seçili katsayıları ilgili senaryo ile simülasyona aktar.
4. **Karşılaştırmalı deneyler:** Beş yöntem, ortak FEs, tekrar sayısı, canlı ilerleme ve özet istatistik. Durdurulan koşunun eksik dosyaları nihai sonuç değildir.

## Tekrar üretme
`--out` klasörleri yeni olmalıdır (veya komutta farklı ad ver).
```powershell
.\.venv\Scripts\python.exe experiment.py --budget 120 --population 10 --seed 42 --out results_check_de
.\.venv\Scripts\python.exe experiment.py --budget 120 --population 20 --de-engine scipy --multi nsga2 --out results_reference
.\.venv\Scripts\python.exe benchmark.py --runs 1 --budget 120 --seed 42 --learned results_example/learned.json --out results_check
.\.venv\Scripts\python.exe benchmark.py --runs 30 --budget 120 --seed 42 --out results_my_120
.\.venv\Scripts\python.exe generalization.py --learned results_my_120/learned.json --out results_my_generalization
```
İsteğe bağlı olarak 300 FEs ile bütçe duyarlılığı çalışılabilir. 120 FEs sınırlı bütçeli örnek deneydir; büyük bütçeli bir benchmark yerine geçmez. Eski gecikme modelinden kaydedilen öğrenilmiş katsayılar kullanılamaz.

## Dosya yapısı
- `main.py`, `ui/`: PySide6 masaüstü arayüzü.
- `model.py`: Pompa dinamiği, PID, değerlendirme ölçütleri.
- `algorithms/`: DE, NSGA-II, CMA-ES, BO, öğrenilmiş başlangıç ve FEs bağlantıları.
- `experiment.py`: DE/NSGA-II tek koşu deneyi.
- `benchmark.py`: Beş yöntemli karşılaştırma, istatistik ve grafikler.
- `generalization.py`: Altı ayrı sentetik görevde warm/cold CMA-ES.
- `tests/`: Birim testleri.
- `results_example/`, `results_generalization/`: Son sürümden gerçek simülasyon çıktıları.
- `SONUC_OZETI.md`, `TEST_SONUCLARI.txt`: Deney özeti ve doğrulama.
- `tools/`: Portable Windows başlatıcısının C kaynak kodu ve derleme bilgisi.

## Sonuç dosyalarını okuma
- `all_runs.csv`: her seed, yöntem ve senaryo için PID/metrikler.
- `summary.csv`: ortalama, örnek standart sapma, medyan, min, max.
- `metrics.csv`: ilk koşu (seed 42) ve başlangıç PID.
- `pareto.csv`: ilk koşu nihai baskın olmayan cephe ve seçili çözüm.
- `mean_convergence.csv/png`: FEs başına en iyi görülen J'nin ortalaması, popülasyon std.; NSGA-II'de görülen en iyi J, nihai cepheden seçilen adayla farklı olabilir.
- `wilcoxon.csv`: aynı tohumlar eşleştirilerek iki taraflı Wilcoxon testi, DE karşısında dört test için senaryo bazlı Holm düzeltmesi; L2O/CMA-ES ayrı hipotez. Negatif etki veya fark karşılaştırılan yöntem lehine. Doğrulamada süre sütunu eğitim optimizasyonunun süresidir.
- `settings.json`, `learned.json`: deney parametreleri, offline maliyet ve eğitim kayıtları.
- `results_generalization/`: ayrı sentetik görevlerde 5 farklı seed için warm/cold sonuçları.

Sonuçlar yalnızca bu simülasyon, seçilen PID yapısı, amaç ağırlıkları ve bütçe altında geçerlidir. Nominal modelde düşük J doğrulamada aynı derecede iyi izleme garantisi vermez. Saha kontrol sistemine doğrudan aktarılmadan önce bağımsız mühendislik doğrulaması gerekir.
