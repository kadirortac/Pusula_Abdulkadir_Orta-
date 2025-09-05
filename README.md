## **Fiziksel Tıp ve Rehabilitasyon Veri Analizi Projesi**

Ad Soyad: Abdulkadir Ortaç  
E-posta: kadirortacdev@gmail.com

### **1\. Genel Bakış**

Bu proje, Fiziksel Tıp ve Rehabilitasyon alanında toplanmış olan bir veri setini keşifsel veri analizi (EDA) ve kapsamlı ön işleme adımlarından geçirerek makine öğrenmesi modelleri için hazır hale getirmeyi amaçlamaktadır. Proje, özellikle "TedaviSuresi" hedef değişkenini anlamaya ve veri kalitesini artırmaya odaklanmaktadır.

Proje kapsamında gerçekleştirilen temel adımlar:

* **Keşifsel Veri Analizi (EDA):** Veri setinin yapısını, eksik değerlerini, aykırı değerlerini ve değişkenler arasındaki ilişkileri anlamak için kapsamlı bir analiz yapılmıştır. Bu analiz, eda.ipynb dosyasında belgelenmiştir.  
* **Veri Ön İşleme Pipeline'ı:** Veri temizleme, dönüştürme ve özellik mühendisliği adımlarını otomatikleştirmek için bir scikit-learn pipeline'ı oluşturulmuştur. Bu pipeline, main.py dosyası içinde çağrılmaktadır.

### **2\. Proje Yapısı**

.  
├── data/  
│   ├── data.xlsx         \# Orijinal veri seti  
│   └── tanilar.json      \# Tanı gruplarının kodlanması için JSON dosyası  
├── src/  
│   └── data\_preprocessing.py   \# Veri ön işleme sınıflarını içeren Python modülü  
├── main.py                     \# Pipeline'ı çalıştıran ana betik  
├── eda.ipynb                   \# Keşifsel Veri Analizi (EDA) için Jupyter Notebook  
└── README.md                   \# Proje hakkında bilgiler

### **3\. Kurulum**

Proje bağımlılıklarını kurmak için aşağıdaki adımları takip edin:

1. **Depoyu klonlayın:**  
   git clone \<depo\_adresiniz\>  
   cd \<proje\_klasörü\>

2. **Sanal ortam oluşturun ve etkinleştirin:**  
   python \-m venv venv  
   \# Windows  
   venv\\Scripts\\activate  
   \# macOS/Linux  
   source venv/bin/activate

3. **Gerekli kütüphaneleri yükleyin:**  
   pip install pandas numpy scikit-learn matplotlib seaborn jupyter unidecode openpyxl

   (Not: Openpyxl, Excel dosyasını okumak için gereklidir.)

### **4\. Kullanım**

Projenin ana işlevi, main.py dosyasını çalıştırarak veri işleme pipeline'ını çalıştırmaktır.

* **Veri ön işleme pipeline'ını çalıştırmak için:**  
  python main.py

  Bu komut, data/data.xlsx dosyasını okur, data\_preprocessing.py içinde tanımlanan adımları uygular ve işlenmiş veriyi terminale yazdırır.  
* Keşifsel Veri Analizi (EDA) yapmak için:  
  eda.ipynb dosyasını Jupyter Notebook veya JupyterLab ile açabilirsiniz.  
  jupyter notebook

  Bu komut, tarayıcınızda bir Jupyter oturumu başlatır ve eda.ipynb dosyasını inceleyebilir ve çalıştırabilirsiniz.

### **5\. Veri Ön İşleme Adımları**

src/data\_preprocessing.py dosyasında, projenin veri temizleme ve dönüştürme adımlarını otomatikleştiren özel scikit-learn transformatörleri bulunmaktadır. Bu adımlar sırasıyla şunlardır:

* **IDDropper:** 'HastaNo' gibi kimlik sütunlarını kaldırır.  
* **NumericConverter:** 'TedaviSuresi' ve 'UygulamaSuresi' gibi sayısal olması gereken, ancak metin içeren sütunları temizleyerek sayısal formata dönüştürür.  
* **DuplicateDropper:** Veri setindeki birebir aynı olan tekrarlayan satırları siler.  
* **MultiLabelCleaner:** 'KronikHastalik', 'Alerji' gibi çoklu etiket içeren sütunları temizleyip, one-hot encoding için hazırlar.  
* **DiagnosisEncoder:** 'tanilar.json' dosyasını kullanarak 'Tanilar' sütununu kategorik gruplara kodlar.  
* **TreatmentProcessor:** 'TedaviAdi' sütununu en sık görülen tedavilere göre one-hot encoded sütunlara dönüştürür.  
* **MissingValueImputer:** Eksik değerleri ilgili sütunlara göre (örneğin, kategorik için 'Bilinmiyor', sayısal için ortalama/medyan) doldurur.  
* **NumericalScaler:** 'Yas', 'TedaviSuresi', 'UygulamaSuresi' gibi sayısal sütunları standart bir ölçeğe (StandardScaler) getirir.