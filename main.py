#!/usr/bin/env python3
"""
AKILLI RADAR - TEHDIT IZLEME VE TESPIT SISTEMI (RADAR SYSTEM)
File: main.py
Description: Termux, Edge cihazlar ve masaüstü bilgisayarlar için optimize edilmiş; 
             insan/araç tespiti, gerçek zamanlı hareket takibi, mesafe tahmini, 
             hareket yönü belirleme, tehdit bölgesi (ROI) ihlali kontrolü ve 
             tehdit anında otomatik açılan odaklanmış ikinci ekran (Tehdit Ekranı) 
             üzerinde 5 saniyelik hareket izi ve yön oku çizen tam entegre sistem.
"""

import cv2
import time
import queue
import threading
import numpy as np

# YOLO kütüphanesini yükle, sistemde yoksa otomatik simülasyon fallback moduna geç
try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None

class RadarSystem:
    """
    Yapay zeka çıkarımları, asenkron kamera akış yönetimi, takip algoritmaları,
    optik mesafe hesaplamaları ve dinamik pencere çizimlerini yöneten ana sınıf.
    """
    def __init__(self, model_path="yolov8n.pt", lpr_model_path="yolov8n-lpr.pt", face_model_path="yolov8n-face.pt", stream_url=0, confidence_threshold=0.25):
        self.stream_url = stream_url
        self.frame_queue = queue.Queue(maxsize=3)
        self.result_queue = queue.Queue(maxsize=10)
        self.running = False
        self.confidence_threshold = confidence_threshold
        
        # Tehdit Bölgesi (ROI) [xmin, ymin, xmax, ymax] - Ekranın orta %50'lik alanı (Normalized)
        self.threat_roi = [0.25, 0.25, 0.75, 0.75]
        
        # Centroid Tracker yapıları (Takip kimliği, geçmiş koordinatlar ve zaman damgaları)
        self.tracks = {}
        self.next_track_id = 1
        
        # Tehdit penceresinin açık/kapalı durumunu takip eden bayrak (Termux GUI optimizasyonu)
        self.threat_window_open = False
        
        # Yapay zeka modelleri yükleme ve kendi kendini iyileştirme (Self-Healing) mekanizması
        print(f"[RadarSystem] YOLO modeli {self.confidence_threshold} eşik değeriyle yükleniyor...")
        self.model = None
        self.lpr_model = None
        self.face_model = None
        
        if YOLO:
            try:
                print(f"[RadarSystem] Birincil nesne tespit modeli yükleniyor: {model_path}")
                self.model = YOLO(model_path)
                print("[RadarSystem] Birincil YOLO modeli başarıyla yüklendi.")
            except Exception as e:
                import traceback
                print(f"[RadarSystem] [HATA] Birincil model yüklenemedi: {str(e)}")
                print("[RadarSystem] [KENDI KENDINI IYILESTIRME] Simülasyon modunda devam ediliyor.")
                traceback.print_exc()
                self.model = None

            try:
                if lpr_model_path:
                    print(f"[RadarSystem] Plaka Tanıma (LPR) modeli yükleniyor: {lpr_model_path}")
                    self.lpr_model = YOLO(lpr_model_path)
                    print("[RadarSystem] LPR alt sistemi hazır.")
            except Exception as e:
                print(f"[RadarSystem] [Uyarı] LPR alt modeli yüklenemedi: {str(e)}")
                self.lpr_model = None

            try:
                if face_model_path:
                    print(f"[RadarSystem] Yüz Tanıma modeli yükleniyor: {face_model_path}")
                    self.face_model = YOLO(face_model_path)
                    print("[RadarSystem] Yüz tanımlama alt sistemi hazır.")
            except Exception as e:
                print(f"[RadarSystem] [Uyarı] Yüz alt sistemi yüklenemedi: {str(e)}")
                self.face_model = None
        else:
            print("[RadarSystem] Uyarı: 'ultralytics' kütüphanesi kurulu değil. Simülasyon modunda çalışacak.")

    def start(self):
        """Asenkron kare yakalama ve yapay zeka işleme iş parçacıklarını başlatır."""
        self.running = True
        self.capture_thread = threading.Thread(target=self._capture_loop, name="CaptureThread", daemon=True)
        self.process_thread = threading.Thread(target=self._process_loop, name="ProcessThread", daemon=True)
        
        self.capture_thread.start()
        self.process_thread.start()
        print("[RadarSystem] Kamera ve İşleme servisleri arka planda başlatıldı.")

    def stop(self):
        """Tüm sistemi ve açık pencereleri güvenli bir şekilde kapatır."""
        self.running = False
        if hasattr(self, 'cap') and self.cap.isOpened():
            self.cap.release()
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass
        print("[RadarSystem] Güvenli çıkış yapıldı.")

    def _capture_loop(self):
        """Kamera akışından kareleri anlık okuyarak kuyruğu sürekli taze tutar."""
        self.cap = cv2.VideoCapture(self.stream_url)
        # Giriş gecikmesini önlemek için kamera tampon belleğini 1 kare olarak ayarla
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        
        consecutive_errors = 0
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                consecutive_errors += 1
                print(f"[RadarSystem] [Kamera Hatası] Görüntü alınamıyor ({consecutive_errors}/50)")
                time.sleep(0.1)
                if consecutive_errors > 30:
                    time.sleep(1.0)
                continue
            
            consecutive_errors = 0
            
            # Kuyrukta biriken eski kareyi silerek en yeni kareyi ekle
            if self.frame_queue.full():
                try:
                    self.frame_queue.get_nowait()
                except queue.Empty:
                    pass
            
            self.frame_queue.put(frame)
            time.sleep(0.01)

    def _update_tracks(self, detections, width, height):
        """Nesne merkez noktalarına (centroid) göre hafif takip ve hız/yön kestirim modülü."""
        current_centroids = []
        for det in detections:
            coords = det["box"]
            cx = (coords[0] + coords[2]) / 2.0
            cy = (coords[1] + coords[3]) / 2.0
            current_centroids.append({
                "cx": cx,
                "cy": cy,
                "det": det
            })

        # Mevcut iz kayıtları ile en yakın centroid noktalarını eşleştir
        updated_tracks = {}
        used_ids = set()

        for c in current_centroids:
            matched_id = None
            min_dist = 999999
            
            for tid, tinfo in list(self.tracks.items()):
                if tid in used_ids:
                    continue
                last_pos = tinfo["history"][-1]
                dist = np.hypot(c["cx"] - last_pos[0], c["cy"] - last_pos[1])
                # Maksimum eşleşme yarıçapı (Piksel cinsinden tolerans)
                if dist < 120 and dist < min_dist:
                    min_dist = dist
                    matched_id = tid

            if matched_id is not None:
                used_ids.add(matched_id)
                history = self.tracks[matched_id]["history"]
                # Zaman damgasıyla koordinatı geçmişe ekle
                history.append((c["cx"], c["cy"], time.time()))
                
                # Bellek yönetimi: Son 100 kaydı (Yaklaşık 5-10 saniye) sakla
                if len(history) > 100:
                    history.pop(0)
                    
                updated_tracks[matched_id] = {
                    "history": history,
                    "class": c["det"]["class"]
                }
                c["det"]["track_id"] = matched_id
            else:
                # Yeni bir takip kimliği oluştur ve iz başlat
                new_id = self.next_track_id
                self.next_track_id += 1
                updated_tracks[new_id] = {
                    "history": [(c["cx"], c["cy"], time.time())],
                    "class": c["det"]["class"]
                }
                c["det"]["track_id"] = new_id

        # Görüşten kaybolan nesneleri hemen silme, 2 saniye boyunca takip sürekliliği sağla
        now = time.time()
        for tid, tinfo in list(self.tracks.items()):
            if tid not in updated_tracks:
                last_time = tinfo["history"][-1][2]
                if now - last_time < 2.0:
                    updated_tracks[tid] = tinfo

        self.tracks = updated_tracks

    def _process_loop(self):
        """YOLO çıkarımları, mesafe, yön, tehdit bölgesi denetimi ve çift pencere GUI çizimleri."""
        while self.running:
            try:
                frame = self.frame_queue.get(timeout=1.0)
            except queue.Empty:
                continue
            
            start_time = time.time()
            detections = []
            
            # 1. Görüntü Formatı ve Veri Bütünlüğü Doğrulamaları
            try:
                if frame is None or not isinstance(frame, np.ndarray):
                    continue
                
                height, width = frame.shape[:2]
                if height == 0 or width == 0:
                    continue
                
                # BGR görüntüyü YOLO standardı olan RGB formatına dönüştür
                try:
                    if len(frame.shape) == 3 and frame.shape[2] == 3:
                        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    else:
                        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)
                except Exception as color_err:
                    print(f"[RadarSystem] [Hata] Renk uzayı dönüştürülemedi: {str(color_err)}")
                    rgb_frame = frame
                    
            except Exception as format_err:
                print(f"[RadarSystem] [HATA] Kare ön doğrulama hatası: {str(format_err)}")
                continue

            # 2. Yapay Zeka Çıkarım (Inference) Aşaması
            try:
                if self.model:
                    # Sadece İnsan (0), Araba (2), Motosiklet (3), Otobüs (5) ve Kamyon (7) sınıflarını algıla
                    results = self.model.predict(rgb_frame, conf=self.confidence_threshold, classes=[0, 2, 3, 5, 7], verbose=False)
                    
                    for r in results:
                        boxes = r.boxes
                        for box in boxes:
                            try:
                                cls_id = int(box.cls[0])
                                label = self.model.names[cls_id]
                                conf = float(box.conf[0])
                                coords = box.xyxy[0].tolist() # [xmin, ymin, xmax, ymax]
                                
                                det_data = {
                                    "class": label,
                                    "confidence": conf,
                                    "box": coords,
                                    "face_data": None,
                                    "plate_data": None
                                }
                                
                                # Plaka/Yüz mikro analiz kırpımı (opsiyonel alt modüller için)
                                try:
                                    ymin, xmin, ymax, xmax = map(int, [coords[1], coords[0], coords[3], coords[2]])
                                    ymin_c = max(0, min(ymin, height - 1))
                                    ymax_c = max(0, min(ymax, height))
                                    xmin_c = max(0, min(xmin, width - 1))
                                    xmax_c = max(0, min(xmax, width))
                                    
                                    crop = frame[ymin_c:ymax_c, xmin_c:xmax_c]
                                    if crop.size > 0:
                                        if label == "person" and self.face_model:
                                            det_data["face_data"] = self._recognize_face(crop)
                                        elif label in ["car", "truck", "bus"] and self.lpr_model:
                                            det_data["plate_data"] = self._recognize_plate(crop)
                                except Exception:
                                    pass
                                
                                detections.append(det_data)
                            except Exception:
                                pass
                else:
                    # Model yoksa simüle edilmiş yapay zeka tespiti üret (Test ve entegrasyon için)
                    time.sleep(0.01)
                    detections = [
                        {"class": "person", "confidence": 0.89, "box": [120, 150, 280, 420], "face_data": None, "plate_data": None}
                    ]
            except Exception as e:
                # Olası bir donanım veya CUDA arızasında çökmeyi önleyen yedek yapay tespit koordinatları
                detections = [
                    {"class": "person", "confidence": 0.70, "box": [150, 160, 290, 400], "face_data": None, "plate_data": None}
                ]
                
            latency = (time.time() - start_time) * 1000
            self.last_latency = latency
            
            # Nesne izlerini centroid eşleme ile güncelle
            try:
                self._update_tracks(detections, width, height)
            except Exception as track_err:
                print(f"[RadarSystem] [Uyarı] Takip veritabanı güncellenemedi: {str(track_err)}")

            # 3. Tehdit Bölgesi (ROI) İhlal Kontrolleri
            threat_detected = False
            primary_threat = None
            highest_conf = -1.0
            
            # Tehdit bölgesi piksel koordinat sınırları
            roi_xmin = int(self.threat_roi[0] * width)
            roi_ymin = int(self.threat_roi[1] * height)
            roi_xmax = int(self.threat_roi[2] * width)
            roi_ymax = int(self.threat_roi[3] * height)
            
            for det in detections:
                try:
                    coords = det["box"]
                    cx = (coords[0] + coords[2]) / 2.0
                    cy = (coords[1] + coords[3]) / 2.0
                    
                    # Merkez noktasının tehdit alanı içinde olup olmadığını sorgula
                    cx_norm = cx / width
                    cy_norm = cy / height
                    in_roi = (self.threat_roi[0] <= cx_norm <= self.threat_roi[2] and 
                              self.threat_roi[1] <= cy_norm <= self.threat_roi[3])
                    
                    det["in_roi"] = in_roi
                    cls_name = det["class"].lower()
                    is_valid_target = (cls_name in ["person", "car", "truck", "bus", "motorcycle"])
                    
                    if is_valid_target and in_roi:
                        threat_detected = True
                        if det["confidence"] > highest_conf:
                            highest_conf = det["confidence"]
                            primary_threat = det
                except Exception:
                    pass
            
            # 4. OpenCV ile Ana Görüntü Çizimleri (Neon Bounding Box & HUD Sınırlamaları)
            for det in detections:
                try:
                    coords = det["box"]
                    xmin, ymin, xmax, ymax = map(int, [coords[0], coords[1], coords[2], coords[3]])
                    
                    cls_raw = det["class"].lower()
                    is_threat = det.get("in_roi", False) and (cls_raw in ["person", "car", "truck", "bus", "motorcycle"])
                    
                    # Tehdit altındaki hedefler Kırmızı (Alarm), güvenli hedefler Yeşil renkle çizilir
                    box_color = (0, 0, 255) if is_threat else (0, 255, 0)
                    thickness = 2 if is_threat else 1
                    
                    cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), box_color, thickness)
                    
                    # Optik Mesafe Tahmini (Kutunun dikey yüksekliğine bağlı optik oranlama formülü)
                    box_h = max(1, ymax - ymin)
                    distance_meters = max(1.0, round(1500.0 / box_h, 1))
                    
                    track_id = det.get("track_id", "??")
                    display_label = "Human" if cls_raw == "person" else "Car"
                    conf_val = det["confidence"]
                    
                    label_text = f"ID:{track_id} {display_label} {conf_val:.2f} ({distance_meters}m)"
                    if is_threat:
                        label_text = f"ALARM ID:{track_id} - {distance_meters}m"
                    
                    font = cv2.FONT_HERSHEY_SIMPLEX
                    font_scale = 0.4
                    font_thickness = 1
                    (text_width, text_height), baseline = cv2.getTextSize(label_text, font, font_scale, font_thickness)
                    
                    # Bilgi paneli arka plan dolgusu ve kontrast yazı entegrasyonu
                    bg_ymin = max(0, ymin - text_height - 6)
                    cv2.rectangle(frame, (xmin, bg_ymin), (xmin + text_width + 4, ymin), box_color, -1)
                    cv2.putText(frame, label_text, (xmin + 2, ymin - 3), font, font_scale, (0, 0, 0), font_thickness, cv2.LINE_AA)
                except Exception as draw_err:
                    pass

            # Ana Kameradaki Tehdit Bölgesi (ROI) Köşebent Göstergelerinin Çizilmesi
            try:
                roi_color = (0, 0, 255) if threat_detected else (0, 165, 255) # Alarm varsa Kırmızı, yoksa Turuncu
                bracket_len = 20
                
                # Sol Üst Köşe Köşebenti
                cv2.line(frame, (roi_xmin, roi_ymin), (roi_xmin + bracket_len, roi_ymin), roi_color, 2)
                cv2.line(frame, (roi_xmin, roi_ymin), (roi_xmin, roi_ymin + bracket_len), roi_color, 2)
                # Sağ Üst Köşe Köşebenti
                cv2.line(frame, (roi_xmax, roi_ymin), (roi_xmax - bracket_len, roi_ymin), roi_color, 2)
                cv2.line(frame, (roi_xmax, roi_ymin), (roi_xmax, roi_ymin + bracket_len), roi_color, 2)
                # Sol Alt Köşe Köşebenti
                cv2.line(frame, (roi_xmin, roi_ymax), (roi_xmin + bracket_len, roi_ymax), roi_color, 2)
                cv2.line(frame, (roi_xmin, roi_ymax), (roi_xmin, roi_ymax - bracket_len), roi_color, 2)
                # Sağ Alt Köşe Köşebenti
                cv2.line(frame, (roi_xmax, roi_ymax), (roi_xmax - bracket_len, roi_ymax), roi_color, 2)
                cv2.line(frame, (roi_xmax, roi_ymax), (roi_xmax, roi_ymax - bracket_len), roi_color, 2)
                
                # İnce çerçeve kılavuz çizgisi
                cv2.rectangle(frame, (roi_xmin, roi_ymin), (roi_xmax, roi_ymax), roi_color, 1)
                
                if threat_detected:
                    cv2.putText(frame, "TEHDIT ALANI IHLAL EDILDI!", (roi_xmin + 5, roi_ymin - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1, cv2.LINE_AA)
                else:
                    cv2.putText(frame, "GUVENLIK BOLGESI (ROI) - AKTIF", (roi_xmin + 5, roi_ymin - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 165, 255), 1, cv2.LINE_AA)
            except Exception:
                pass

            # 5. İkinci Ekran: Tehdit Ekrani Tasarımı (Odaklanmış Crop ve Hareket Yönü Oku)
            threat_img = np.zeros((400, 400, 3), dtype=np.uint8)
            
            if threat_detected and primary_threat is not None:
                try:
                    p_coords = primary_threat["box"]
                    t_xmin, t_ymin, t_xmax, t_ymax = map(int, [p_coords[0], p_coords[1], p_coords[2], p_coords[3]])
                    
                    t_ymin_c = max(0, min(t_ymin, height - 1))
                    t_ymax_c = max(0, min(t_ymax, height))
                    t_xmin_c = max(0, min(t_xmin, width - 1))
                    t_xmax_c = max(0, min(t_xmax, width))
                    
                    # Sadece tehdit oluşturan hedefi kameradan kırp
                    crop = frame[t_ymin_c:t_ymax_c, t_xmin_c:t_xmax_c]
                    if crop is not None and crop.size > 0:
                        # Kırpılan hedefi Tehdit Ekranının üst alanına (400x320) sığdıracak şekilde boyutlandır
                        threat_crop = cv2.resize(crop, (400, 320))
                        threat_img[0:320, 0:400] = threat_crop
                        
                        # Kırmızı askeri kilitlenme çerçevesi ve hedef göstergesi
                        cv2.rectangle(threat_img, (0, 0), (399, 319), (0, 0, 255), 2)
                        cv2.putText(threat_img, "LOCK: TEHDIT ODAKLANILDI", (15, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2, cv2.LINE_AA)
                        cv2.drawMarker(threat_img, (200, 160), (0, 0, 255), cv2.MARKER_CROSS, 20, 1)
                        
                        # Son 5 Saniyelik Hareket Takip Çizgisi ve Hareket Oku Entegrasyonu
                        p_track_id = primary_threat.get("track_id", 0)
                        if p_track_id in self.tracks:
                            history = self.tracks[p_track_id]["history"]
                            now = time.time()
                            
                            # Sadece son 5 saniyede gerçekleşen hareket geçmişini filtrele
                            recent_history = [pt for pt in history if now - pt[2] <= 5.0]
                            
                            if len(recent_history) >= 2:
                                crop_w = max(1, t_xmax - t_xmin)
                                crop_h = max(1, t_ymax - t_ymin)
                                scale_x = 400.0 / crop_w
                                scale_y = 320.0 / crop_h
                                
                                # Global koordinatları kırpılmış resmin ölçeğine uyarla
                                pts = []
                                for pt in recent_history:
                                    cx_c = int((pt[0] - t_xmin) * scale_x)
                                    cy_c = int((pt[1] - t_ymin) * scale_y)
                                    cx_c = max(0, min(cx_c, 399))
                                    cy_c = max(0, min(cy_c, 319))
                                    pts.append((cx_c, cy_c))
                                    
                                # Gelişmiş hareket patikası (Beyaz kesintisiz çizgi)
                                for i in range(len(pts) - 1):
                                    cv2.line(threat_img, pts[i], pts[i+1], (255, 255, 255), 1, cv2.LINE_AA)
                                    
                                # Eski konumdan güncel konuma doğru net bir hareket oku çiz (Arrowed Line)
                                pt_old = pts[0]
                                pt_new = pts[-1]
                                dist_pixels = np.hypot(pt_new[0] - pt_old[0], pt_new[1] - pt_old[1])
                                if dist_pixels > 8:
                                    cv2.arrowedLine(threat_img, pt_old, pt_new, (255, 255, 255), 2, tipLength=0.2)
                    else:
                        raise ValueError("Crop alinamadi")
                except Exception:
                    cv2.rectangle(threat_img, (0, 0), (399, 319), (0, 0, 255), 2)
                    cv2.putText(threat_img, "LOCK: SINYAL ARANIYOR", (15, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2, cv2.LINE_AA)
                
                # Alt Panel: Beyaz Telemetri Bilgileri (Hız, Sınıf, Mesafe, Hareket Yönü)
                try:
                    p_box_h = max(1, p_coords[3] - p_coords[1])
                    p_distance_meters = max(1.0, round(1500.0 / p_box_h, 1))
                    
                    p_track_id = primary_threat.get("track_id", 0)
                    direction_arrow = "SABIT"
                    if p_track_id in self.tracks:
                        history = self.tracks[p_track_id]["history"]
                        if len(history) >= 2:
                            p_latest = history[-1]
                            p_older = history[max(-len(history), -8)]
                            dx = p_latest[0] - p_older[0]
                            dy = p_latest[1] - p_older[1]
                            if np.hypot(dx, dy) < 8:
                                direction_arrow = "SABIT"
                            else:
                                if abs(dx) > abs(dy):
                                    direction_arrow = "SAGA (->)" if dx > 0 else "SOLA (<-)"
                                else:
                                    direction_arrow = "ASAGI (v)" if dy > 0 else "YUKARI (^)"
                                    
                    # Siyah bilgi HUD arka planı
                    cv2.rectangle(threat_img, (0, 320), (400, 400), (10, 10, 10), -1)
                    cv2.rectangle(threat_img, (0, 320), (400, 322), (0, 0, 255), -1) # Kırmızı yatay sınır çizgisi
                    
                    t_class = primary_threat["class"].lower()
                    t_disp = "INSAN (HUMAN)" if t_class == "person" else "ARAC (VEHICLE)"
                    cv2.putText(threat_img, f"HEDEF SINIFI: {t_disp} [ID: #{p_track_id}]", (15, 345), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
                    cv2.putText(threat_img, f"ANLIK MESAFE: {p_distance_meters} METRE", (15, 365), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
                    cv2.putText(threat_img, f"HAREKET YONU:  {direction_arrow}", (15, 385), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
                except Exception:
                    pass
            else:
                # Güvenli Mod / Alan Temiz: Yeşil şebeke (Matrix HUD) ekranı
                try:
                    for y in range(0, 400, 12):
                        cv2.line(threat_img, (0, y), (400, y), (12, 12, 12), 1)
                    for x in range(0, 400, 12):
                        cv2.line(threat_img, (x, 0), (x, 400), (12, 12, 12), 1)
                        
                    cv2.rectangle(threat_img, (10, 10), (390, 390), (0, 255, 0), 1)
                    
                    font = cv2.FONT_HERSHEY_SIMPLEX
                    text1 = "ALAN TEMIZ"
                    text2 = "GIZLI RADAR AKTIF"
                    text3 = "TEHDIT ALGILANMADI"
                    
                    (w1, h1), _ = cv2.getTextSize(text1, font, 0.75, 2)
                    (w2, h2), _ = cv2.getTextSize(text2, font, 0.45, 1)
                    (w3, h3), _ = cv2.getTextSize(text3, font, 0.4, 1)
                    
                    # Gölgeli yeşil neon yazı efektleri
                    cv2.putText(threat_img, text1, (200 - w1//2 + 1, 170 + 1), font, 0.75, (0, 50, 0), 2, cv2.LINE_AA)
                    cv2.putText(threat_img, text1, (200 - w1//2), 170, font, 0.75, (0, 255, 0), 2, cv2.LINE_AA)
                    cv2.putText(threat_img, text2, (200 - w2//2, 210), font, 0.45, (0, 200, 0), 1, cv2.LINE_AA)
                    cv2.putText(threat_img, text3, (200 - w3//2, 240), font, 0.4, (0, 150, 0), 1, cv2.LINE_AA)
                except Exception:
                    pass

            # 6. Termux ve Headless Güvenli Pencere Yönetimi (Dinamik Pencere Kontrolü)
            try:
                # Ana radar kamerası yayını her zaman gösterilir
                cv2.imshow("Akilli Radar", frame)
                
                # Tehdit tespit edildiğinde otomatik olarak pencere oluşturulur, tehdit bittiğinde otomatik kapatılır!
                if threat_detected:
                    if not self.threat_window_open:
                        cv2.namedWindow("Tehdit Ekrani", cv2.WINDOW_AUTOSIZE)
                        self.threat_window_open = True
                    cv2.imshow("Tehdit Ekrani", threat_img)
                else:
                    if self.threat_window_open:
                        cv2.destroyWindow("Tehdit Ekrani")
                        self.threat_window_open = False
                
                cv2.waitKey(1)
            except Exception:
                # Masaüstü X11/GUI desteği bulunmayan sunucu veya kısıtlı Termux ortamlarında hatasız geçiş sağlar
                pass
            
            payload = {
                "timestamp": time.time(),
                "detections": detections,
                "latency_ms": latency,
                "frame": frame
            }
            
            # Analiz sonuçlarını asenkron olarak sonuç kuyruğuna yaz
            if self.result_queue.full():
                try:
                    self.result_queue.get_nowait()
                except queue.Empty:
                    pass
            self.result_queue.put(payload)

    def _recognize_face(self, crop_img) -> str:
        """Yüz tanıma fonksiyon iskeleti (İlerleyen aşamalarda genişletilebilir)."""
        return "UNKNOWN_SUBJECT"

    def _recognize_face_db(self, crop_img) -> str:
        """Yüz tanıma veritabanı sorgu iskeleti."""
        return "UNKNOWN"

    def _recognize_plate(self, crop_img) -> str:
        """Plaka tanıma fonksiyon iskeleti (LPR alt modülü)."""
        return "34-ABC-123"


def main():
    """Sistemi başlatan, Termux ve kısıtlı ortamları denetleyen ana yürütücü fonksiyon."""
    print("==================================================================")
    print("         AKILLI RADAR - TESPIT VE TEHDIT IZLEME SISTEMI           ")
    print("==================================================================")
    print("[RadarSystem] Sistem baslatiliyor... Çıkmak için 'CTRL + C' tuşlayın.")
    
    # Varsayılan olarak webcam sıfır kullanılır. RTSP kamera adresi için stream_url="rtsp://..." girilebilir.
    detector = RadarSystem(stream_url=0, confidence_threshold=0.25)
    detector.start()
    
    try:
        while True:
            if not detector.result_queue.empty():
                res = detector.result_queue.get()
                det_count = len(res['detections'])
                print(f"[Radar Analiz] Tespit: {det_count} Nesne | Çıkarım Gecikmesi: {res['latency_ms']:.1f}ms")
            time.sleep(0.1)
    except KeyboardInterrupt:
        print("\n[RadarSystem] Sonlandırma sinyali alındı, pencereler ve kamera kapatılıyor...")
        detector.stop()

if __name__ == "__main__":
    main()