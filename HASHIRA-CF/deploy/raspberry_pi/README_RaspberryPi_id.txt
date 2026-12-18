HASHIRA-CF di Raspberry Pi 4 — Fase 2
=====================================

Isi folder (taruh semua di /home/pi/hashira):
  CRF_MQTT_Humidity_Forecasting.py   program (Fase 2, tanpa fitur kalender, 2 core)
  20261209_telemetry_training.csv    data latih Fase 2 (17 Jul–2 Sep + 4–9 Des 08.50)
  history_seed.csv                   riwayat sensor 4 Des–9 Des 23.19 (hanya untuk buffer)
  hashira.service                    service systemd (opsional, jalan otomatis)

1) Cek OS 64-bit
   uname -m          -> harus "aarch64"

2) Buat virtualenv dan pasang paket (sekali saja)
   sudo apt update && sudo apt install -y python3-venv python3-dev build-essential
   cd /home/pi/hashira
   python3 -m venv venv
   ./venv/bin/pip install --upgrade pip
   ./venv/bin/pip install pandas numpy scikit-learn econml requests statsmodels torch
   (econml bisa 10–30 menit bila harus di-compile.)

3) Bila RAM Pi 4 GB, tambah swap 2 GB
   sudo dphys-swapfile swapoff
   sudo sed -i 's/^CONF_SWAPSIZE=.*/CONF_SWAPSIZE=2048/' /etc/dphys-swapfile
   sudo dphys-swapfile setup && sudo dphys-swapfile swapon

4) HENTIKAN program di laptop dulu (jangan dua program jalan bersamaan).

5) Jalankan
   Uji manual:   ./venv/bin/python CRF_MQTT_Humidity_Forecasting.py --profile 1h
   Atau sebagai service (jalan otomatis saat Pi menyala):
     sudo cp hashira.service /etc/systemd/system/
     sudo systemctl daemon-reload
     sudo systemctl enable --now hashira
     journalctl -u hashira -f          (lihat log)

   Pelatihan di Pi sekitar 5–10 menit. Setelah itu prediksi pertama langsung
   keluar (buffer sudah terisi dari history_seed.csv).

6) Log prediksi: hum_pred_1h_log_fase2.csv (di folder yang sama).
   Gabungkan dengan file log Fase 2 dari laptop saat analisis.

Catatan
- Jika user Pi bukan "pi" atau foldernya lain, sesuaikan User= dan path di hashira.service.
- Bila ThingsBoard di Pi yang sama, TB_BASE_URL bisa diganti "http://localhost:8080".
- File .py berisi kredensial ThingsBoard: jangan diunggah ke GitHub sebelum disanitasi.
