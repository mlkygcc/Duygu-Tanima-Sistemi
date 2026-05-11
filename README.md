# Gerçek Zamanlı Yüz İfadesi ve Duygu Tanıma Sistemi

Bu proje, kameradan alınan anlık görüntülerdeki insan yüzlerini tespit edip, derin öğrenme algoritmaları kullanarak kişinin duygu durumunu (Mutlu, Üzgün, Kızgın vb.) gerçek zamanlı olarak sınıflandıran Full-Stack bir web uygulamasıdır.

## Özellikler
* **Gerçek Zamanlı Analiz:** Tarayıcı üzerinden kameraya erişim ve saniyede bir kare işleme kapasitesi.
* **Yapay Zeka Destekli:** FER2013 veri seti ile eğitilmiş, Convolutional Neural Network (CNN) mimarisi.
* **Asenkron İletişim:** FastAPI ile milisaniyeler içinde tahmin üreten güçlü arka uç yapısı.
* **Kullanıcı Dostu Arayüz:** React ile geliştirilmiş, anlık skor ve duygu gösterimi sunan modern tasarım.

## Kullanılan Teknolojiler
* **Yapay Zeka ve Görüntü İşleme:** TensorFlow, Keras, OpenCV, NumPy
* **Backend:** Python, FastAPI, Uvicorn
* **Frontend:** React, Vite, Node.js

## Proje Yapısı
* `modelEgitimi.py` - CNN modelinin sıfırdan eğitildiği ve test edildiği ana çalışma ortamı.
* `backend/` - Modelin dışa açıldığı REST API sunucusu.
* `frontend/` - Kullanıcı arayüzü ve kamera entegrasyonu kaynak kodları.

## Kurulum ve Çalıştırma

Projeyi yerel bilgisayarınızda çalıştırmak için aşağıdaki adımları izleyebilirsiniz.

### 1. Backend 
```bash
cd backend
python -m venv env
# Windows için ortamı aktif etme: env\Scripts\activate
# Mac/Linux için: source env/bin/activate

pip install -r requirements.txt
python -m uvicorn main:app --reload
```
### Frontend
```bash
cd frontend
npm install
npm run dev
```
Terminalde beliren linke (örn: http://localhost:5173) tıklayarak arayüze erişebilir ve kameranızı açarak sistemi test edebilirsiniz.

## Model Dosyası
Eğitilmiş modelin ağırlık dosyası (fer2013_model.h5) boyutu nedeniyle dışarıda barındırılmaktadır. 
Modeli bilgisayarınızda çalıştırmak için [Buraya Tıklayarak https://drive.google.com/file/d/15jmY6ZUwOx9YMxqSGyDt4HeegdZiQ0lU/view?usp=sharing] modeli indirin ve `backend` klasörünün içine yerleştirin.

### Veri Seti

Veri seti asagidaki linkten temin edilebilir.
https://www.kaggle.com/datasets/deadskull7/fer2013

---

**Geliştirici:** Meleksu YAĞCI