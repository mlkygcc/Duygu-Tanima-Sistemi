import React, { useRef, useState, useEffect } from 'react';
import './App.css';

function App() {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const [emotion, setEmotion] = useState("Bekleniyor...");
  const [confidence, setConfidence] = useState(0);
  const [isCameraActive, setIsCameraActive] = useState(false);

  const startCamera = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: true });
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        setIsCameraActive(true);
      }
    } catch (err) {
      console.error("Kameraya erişilemedi:", err);
      setEmotion("Kamera Hatası!");
    }
  };

  const captureAndPredict = async () => {
    if (!videoRef.current || !canvasRef.current) return;

    const video = videoRef.current;
    const canvas = canvasRef.current;
    const context = canvas.getContext('2d');

    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;

    context.drawImage(video, 0, 0, canvas.width, canvas.height);

    canvas.toBlob(async (blob) => {
      if (!blob) return;

      const formData = new FormData();
      formData.append('file', blob, 'capture.jpg');

      try {
        const response = await fetch('http://localhost:8000/predict', {
          method: 'POST',
          body: formData,
        });

        const data = await response.json();

        if (data.error) {
          setEmotion(data.error);
          setConfidence(0);
        } else {
          setEmotion(data.emotion);
          setConfidence(data.confidence);
        }
      } catch (error) {
        console.error("API Hatası:", error);
      }
    }, 'image/jpeg');
  };

  useEffect(() => {
    let intervalId;
    if (isCameraActive) {
      intervalId = setInterval(() => {
        captureAndPredict();
      }, 1000); 
    }
    return () => clearInterval(intervalId); 
  }, [isCameraActive]);

  return (
    <div style={{ textAlign: 'center', marginTop: '50px', fontFamily: 'sans-serif' }}>
      <h1>Yapay Zeka Yüz İfadesi Tanıma</h1>
      
      <div style={{ marginBottom: '20px' }}>
        <video 
          ref={videoRef} 
          autoPlay 
          playsInline 
          muted 
          style={{ width: '600px', height: '400px', backgroundColor: '#333', borderRadius: '10px' }} 
        />
        <canvas ref={canvasRef} style={{ display: 'none' }} />
      </div>

      {!isCameraActive && (
        <button 
          onClick={startCamera} 
          style={{ padding: '10px 20px', fontSize: '18px', cursor: 'pointer', backgroundColor: '#fcb1d7', border: 'none', borderRadius: '5px' }}
        >
          Kamerayı Başlat
        </button>
      )}

      {isCameraActive && (
        <div style={{ marginTop: '20px', fontSize: '24px' }}>
          <p>Duygu: <strong>{emotion}</strong></p>
          {confidence > 0 && <p>Güven Skoru: <strong>%{(confidence * 100).toFixed(2)}</strong></p>}
        </div>
      )}
    </div>
  );
}

export default App;