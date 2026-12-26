<div align="center">

# 🧠 Çok Başlı CNN (Multi-Head CNN) — MNIST Rakam ve EMNIST Harf Tanıma Sistemi

**Hiçbir harici yapay zekâ veya görüntü işleme kütüphanesi kullanmadan saf C++17 / C++/CLI (WinForms) ile sıfırdan geliştirilmiş 2 katmanlı Çok Başlı Evrişimli Sinir Ağı (CNN).**

[🇬🇧 English](README.md) | 🇹🇷 **Türkçe**

[![Platform](https://img.shields.io/badge/Platform-Windows%20x64-0078D6?style=flat-square)](build.bat)
[![Dil](https://img.shields.io/badge/Dil-C%2B%2B17%20%2F%20C%2B%2B%2FCLI-00599C?style=flat-square)](src/Network.h)
[![Altyapı](https://img.shields.io/badge/.NET%20Framework-4.8%20WinForms-512BD4?style=flat-square)](src/Form1.h)
[![Lisans](https://img.shields.io/badge/Lisans-MIT-10B981?style=flat-square)](LICENSE)

</div>

---

## 📌 Proje Özeti

Bu masaüstü uygulaması, **PyTorch, TensorFlow veya OpenCV gibi dış kütüphaneler kullanmadan** saf C++ (`std::vector`) ile sıfırdan yazılmış **2 Katmanlı Çok Başlı CNN** mimarisini modern koyu temalı **WinForms (`PictureBox`)** arayüzüyle sunar. Fare ile çizilen **el yazısı rakamları (`0–9`, 10 sınıf)** ve **büyük harfleri (`A–Z`, 26 sınıf)** tanır, resmi IDX veri setleriyle eğitim yapar, canlı **Eğitim (Train) & Doğrulama (Validation) kayıp grafiği** çizer ve tüm ara katmanların **Öznitelik Haritalarını (Feature Maps)** görselleştirir.

### ✨ Öne Çıkan Özellikler
- **Sıfırdan C++ Derin Öğrenme Motoru (`src/Network.h`):** İleri besleme (Forward Pass), tam geriye yayılım (Conv2D, MaxPool2x2 argmax yönlendirme, Flatten, Dense, Softmax + Cross-Entropy), He/Xavier ağırlık başlatma, Mini-Batch SGD (`B = 32`) ve Gradient Clipping (`[-5, +5]`).
- **2 Katmanlı Ortak CNN + Çok Başlı Sınıflandırıcı:** Ortak `Conv1 → Pool1 → Conv2 → Pool2 → Flatten → Dense` öznitelik çıkarıcı bloğunun ardından bağımsız **Rakam Başlığı (10 Softmax)** ve **Harf Başlığı (26 Softmax)**.
- **Katmanlı Validasyon Ayrımı ve En İyi Model Seçimi:** Eğitim verisi sınıf dengeli (stratified) olarak **%90 Eğitim / %10 Validasyon** şeklinde bölünür; resmi test setine eğitim boyunca hiç dokunulmaz. En yüksek validasyon doğruluğunu veren epoch'un ağırlıkları (`WeightSnapshot`) otomatik seçilir ve test değerlendirmesi arayüzü dondurmadan arka plan iş parçacığında yapılır.
- **Özel IDX Veri Okuyucu (`src/DatasetReader.h`):** MNIST/EMNIST ikili (`idx3-ubyte` / `idx1-ubyte`) dosyalarını doğrudan okur; EMNIST için otomatik transpoz, sınıf başına tam örnek kotası ve dosya bulunamadığında dahili sentetik veri üreteci sunar.
- **Etkileşimli Çizim Tuvali ve Öznitelik Haritası İnceleyici (`src/Form1.h`, `src/FeatureMapForm.h`, `src/Process.cpp`):** Alan ortalamalı `28×28` ölçekleme, sınıf olasılık histogramı, canlı Train/Val kayıp eğrisi, dairesel doğruluk göstergesi ve 2 sekmeli Öznitelik Haritası penceresi (`Conv1/Pool1` & `Conv2/Pool2`).
- **Eğitilmiş Hazır Modeller (`models/`):** Özel sürümlü ikili kayıt formatı (`v3`, `v1`/`v2` ile geriye dönük uyumlu) sayesinde ağırlıklarla birlikte test doğruluğu, en iyi validasyon epoch'u ve Train+Val kayıp grafikleri de saklanır; açılışta ve mod değişiminde otomatik yüklenir.

---

## 🏗️ Ağ Mimarisi

```mermaid
flowchart LR
    IN["Giriş<br/>28×28×1"] --> C1["Conv2D_1 (3×3, pad=1)<br/>+ LeakyReLU (α=0.01)<br/>28×28×F1"]
    C1 --> P1["MaxPool_1 (2×2, s=2)<br/>14×14×F1"]
    P1 --> C2["Conv2D_2 (3×3, pad=1)<br/>+ LeakyReLU (α=0.01)<br/>14×14×F2"]
    C2 --> P2["MaxPool_2 (2×2, s=2)<br/>7×7×F2"]
    P2 --> FL["Flatten<br/>49 × F2"]
    FL --> DN["Ortak Dense (FCN)<br/>+ LeakyReLU<br/>128 Nöron"]
    DN --> DH["Rakam Başlığı (Softmax)<br/>10 Sınıf (0–9)"]
    DN --> LH["Harf Başlığı (Softmax)<br/>26 Sınıf (A–Z)"]
```

### Varsayılan Yapılandırma (`F1 = 16`, `F2 = 32`, `Dense = 128`)

| Katman | Giriş Boyutu | Çıkış Boyutu | Parametre Sayısı |
| :--- | :--- | :--- | ---: |
| `Conv2D_1` (`3×3`, pad=1, LeakyReLU) | `28 × 28 × 1` | `28 × 28 × 16` | `160` |
| `MaxPool_1` (`2×2`, stride=2) | `28 × 28 × 16` | `14 × 14 × 16` | `0` |
| `Conv2D_2` (`3×3`, pad=1, LeakyReLU) | `14 × 14 × 16` | `14 × 14 × 32` | `4.640` |
| `MaxPool_2` (`2×2`, stride=2) | `14 × 14 × 32` | `7 × 7 × 32` | `0` |
| `Flatten` → `Ortak Dense` (LeakyReLU) | `1.568` | `128` | `200.832` |
| `Rakam Başlığı` (Softmax) | `128` | `10` | `1.290` |
| `Harf Başlığı` (Softmax) | `128` | `26` | `3.354` |
| **Toplam** | — | — | **`210.276` (~841 KB)** |

### Dahil Edilen Eğitilmiş Modeller (`models/`)

| Model Dosyası | Görev | Mimari | Epoch | En İyi Validasyon | Test Doğruluğu |
| :--- | :--- | :--- | :---: | :---: | :---: |
| `models/rakam_model.bin` | MNIST Rakam (`0–9`) | `16 → 32`, Dense `128` | 12 | `%98.67` (Ep 11) | **`%98.91`** |
| `models/harf_model.bin` | EMNIST Harf (`A–Z`) | `16 → 32`, Dense `128` | 15 | `%93.26` (Ep 15) | **`%93.00`** |

---

## 📂 Klasör Yapısı

```text
MultiHeadCNN_Project/
├── src/
│   ├── Main.cpp             # WinForms [STAThread] uygulama giriş noktası
│   ├── Form1.h              # Koyu tema arayüz, çizim tuvali, eğitim iş parçacığı, canlı grafikler
│   ├── FeatureMapForm.h     # 2 katmanlı Conv2D & MaxPooling öznitelik haritası penceresi
│   ├── Network.h            # Saf C++ Çok Başlı CNN (İleri/Geri Yayılım, Mini-Batch SGD, v3 Kayıt/Yükle)
│   ├── DatasetReader.h      # İkili MNIST/EMNIST IDX okuyucu (otomatik transpoz ve sınıf başı kota)
│   ├── Process.h            # Tuval ön işleme ve bitmap yardımcı bildirimleri
│   ├── Process.cpp          # Alan ortalamalı 28×28 tuval normalizasyonu
│   └── pch.h                # Ortak standart ve Windows başlık dosyaları
├── models/
│   ├── harf_model.bin       # Eğitilmiş EMNIST Harf modeli (%93.00 test doğruluğu)
│   └── rakam_model.bin      # Eğitilmiş MNIST Rakam modeli (%98.91 test doğruluğu)
├── data_set/
│   └── README.md            # Yerel IDX veri seti dosyalarının kurulum açıklaması
├── build.bat                # Tek tıkla MSVC x64 derleme betiği
├── .gitignore
├── LICENSE
├── README.md                # İngilizce dokümantasyon
└── README.tr.md             # Türkçe dokümantasyon
```

---

## 🛠️ Gereksinimler ve Derleme

### Gereksinimler
- **İşletim Sistemi:** Windows 10 / 11 (x64)
- **Derleyici:** Visual Studio 2022 (veya 2019) ve şu bileşenler:
  - *C++ ile masaüstü geliştirme*
  - *v143 derleme araçları için C++/CLI desteği*
  - *.NET Framework 4.8 hedefleme paketi*

### Derleme ve Çalıştırma
1. Depoyu klonlayın:
   ```bash
   git clone https://github.com/kusdileren/MultiHeadCNN_Project.git
   cd MultiHeadCNN_Project
   ```
2. Derleme betiğini çalıştırın (`vswhere.exe` ile Visual Studio yolunu otomatik bulur):
   ```cmd
   build.bat
   ```
3. Oluşan uygulamayı başlatın:
   ```cmd
   MultiHeadCNN_App.exe
   ```

> **Elle derleme komutu (`x64 Native Tools Command Prompt for VS 2022` içinden):**
> ```cmd
> mkdir build
> cl.exe /O2 /clr /EHa /MD /std:c++17 /utf-8 /Isrc src\Process.cpp src\Main.cpp /Fo:build\ /Fe:MultiHeadCNN_App.exe /link /ENTRY:main /SUBSYSTEM:WINDOWS
> ```

---

## 🚀 Kullanım

### 1. Hazır Modellerle Anında Tanıma
- Uygulama açıldığında `models/harf_model.bin` (Harf) otomatik yüklenir. Mod kutusunu **MNIST Rakam** seçtiğinizde `models/rakam_model.bin` (Rakam) otomatik yüklenir.
- Beyaz tuvale fareyle bir harf veya rakam çizip **Tanı** butonuna basın.
- **Öznitelik Haritaları (Feature Maps)** butonuna tıklayarak son tahminin `Conv1 (28×28)`, `Pool1 (14×14)`, `Conv2 (14×14)` ve `Pool2 (7×7)` aktivasyon haritalarını inceleyebilirsiniz.
- **Histogramı Göster** butonuyla tüm sınıflara ait Softmax olasılık dağılımını görebilirsiniz.

### 2. Sıfırdan Model Eğitimi
1. Resmi **EMNIST** ikili IDX dosyalarını indirip [data_set/README.md](data_set/README.md) içindeki listeye göre `data_set/` klasörüne yerleştirin.
2. Modu (**EMNIST Harf** veya **MNIST Rakam**) ve sınıf başına örnek sayılarını (`Train`, `Test`) belirleyip **Veri Setini Yükle** butonuna basın.
3. Filtre sayısını (`8→16`, `16→32`, `32→32`), Dense nöron sayısını (`64`, `128`, `256`), epoch sayısını ve öğrenme hızını (`eta`, varsayılan `0.0500`) seçip **Eğitimi Başlat** butonuna tıklayın.
4. Sağ üst grafikten **Train Loss** (kırmızı) ve **Validation Loss** (turkuaz) eğrilerini canlı izleyin. Eğitim bittiğinde en iyi validasyon epoch'u seçilir, test seti arka planda ölçülür ve model otomatik olarak `models/` altına kaydedilir.

---

## 📄 Lisans

Bu proje [MIT Lisansı](LICENSE) ile lisanslanmıştır.
