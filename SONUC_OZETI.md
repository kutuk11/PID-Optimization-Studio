# Sonuç özeti (V2.2)

Simülasyon: Δt=0,5 s, ölçüm gecikmesi=0,5 s; 30 tekrar, 120 FEs/yöntem ve seed 42–71. L2O eğitim maliyeti ayrıca 5760 FEs. Düşük J daha iyidir.

| Yöntem | Nominal J (ort.) | Nominal MAE (m³/h, ort.) | Doğrulama J (ort.) | Doğrulama MAE (m³/h, ort.) |
|---|---:|---:|---:|---:|
| Başlangıç PID (sabit) | 0,52992 | 52,177 | 0,29824 | 28,152 |
| DE | 0,04061 | 2,831 | 0,19255 | 17,614 |
| NSGA-II | 0,04101 | 2,853 | 0,24836 | 23,245 |
| CMA-ES | 0,04035 | 2,794 | 0,23085 | 21,450 |
| Bayesçi | 0,04101 | 2,878 | 0,12842 | 11,215 |
| L2O + CMA-ES | 0,04021 | 2,782 | 0,29189 | 27,646 |

Başlangıç PID her senaryoda deterministik olduğundan tek ölçüm olarak verilmiştir; yöntemler 30 koşu ortalamasıdır.

- Nominal senaryoda tüm yöntemler J ve MAE açısından başlangıç PID'yi önemli ölçüde iyileştirdi. En düşük ortalama J, L2O + CMA-ES ile elde edildi; yöntemlerin birbirine çok yakın sonuçları vardır.
- Doğrulama senaryosunda Bayesçi yöntem en düşük ortalama J'ye ulaştı, fakat DE karşısındaki Wilcoxon p-değeri Holm düzeltmesinden sonra 0,1347 olduğundan istatistiksel üstünlük iddia edilmez. L2O + CMA-ES, doğrulamada nominaldeki avantajını korumadı.
- L2O ayrı genelleme deneyinde altı yeni sentetik görevin altısında **görev başına beş koşunun ortalamasında** cold-start CMA-ES'ten daha düşük J elde etti. Toplam 30 eşleştirmenin 19'unda warm-start daha iyi sonuç verdi (etki küçüktür; genel üstünlük kanıtı değildir).
- Başlangıç PID'den daha düşük nominal hata, bütün yöntemlerde TV'nin düşmesi anlamına gelmez. Amaç ağırlıklarının ve doğrulama davranışının birlikte incelenmesi gerekir.

Ekler: `results_example/summary.csv` (tam özet), `all_runs.csv` (ham değerler), `wilcoxon.csv` (istatistiksel testler), `metrics.csv` (ilk koşu), `pareto.csv`, grafikler ve `results_generalization/`.

Bu sayılar fiziksel pompa üzerinde ölçülmüş sonuçlar değil, güncellenmiş simülasyonun çıktılarıdır.
