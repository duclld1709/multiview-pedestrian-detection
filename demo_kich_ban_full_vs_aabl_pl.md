# Kịch bản demo: Full supervision và AABL + PL (MVDet-Lite, WaveTrack)

**Thông điệp chính:** chỉ giữ 40% nhãn người khi train, AABL + PL đạt gần bằng model có đủ nhãn, với cùng kiến trúc và cùng tốc độ suy luận.

Thời lượng: khoảng 5 phút, cộng thêm 1 phút nếu chạy model đối chứng.

---

## 1. Checkpoint dùng trong demo

| Vai trò | File trong `checkpoints/` | Train | Nhãn train | MODA trên 174 frame test |
|---|---|---|---|---:|
| Full supervision | `mvdet_wave_full_2.pt` → **đổi tên thành `mvdet_wave_full_e10.pt`** | 80/20, 10 epoch, seed 0 | 100% | 96,6 (P 99,3 · R 97,3 · sai số 8,2 cm) |
| AABL + PL | `mvdet_wave_drop60_aabl_pl.pt` | 80/20, 10 epoch, seed 0 | 40% (bỏ 60%, seed 1) | 95,5 (P 98,9 · R 96,6 · sai số 9,2 cm) |
| Đối chứng (tùy chọn) | `mvdet_wave_drop60.pt` | 80/20, 10 epoch, seed 0 | 40%, cùng bộ nhãn | 52,1 (P 99,8 · R 52,3) |

Cả ba model có cùng kiến trúc MVDet-Lite (5,57 triệu tham số), cùng ngưỡng 0,4 và cùng 174 frame test.

**Không dùng `mvdet_wave_full.pt`.** File này được train 100/0 trong 40 epoch, nên đã thấy cả các frame test. So sánh nó với AABL + PL trên đoạn test là không công bằng, và hội đồng có thể hỏi đúng điểm này.

**Phải đổi tên `mvdet_wave_full_2.pt`.** Demo nhận diện checkpoint WaveTrack theo tên file (`realtime_demo/datasets.py`, hàm `checkpoint_dataset`). Tên `full_2` không khớp mẫu, nên demo coi đây là checkpoint của dataset khác. Khi đó demo dựng lưới BEV ô 4 × ROI thay vì ô 5 cm đã dùng khi train, và model full sẽ chạy sai lưới.

```powershell
Rename-Item checkpoints\mvdet_wave_full_2.pt mvdet_wave_full_e10.pt
```

Sau khi đổi tên, chọn checkpoint này trong demo. Thông báo phải là `Model loaded.`, không được là `Using ... with wavetrack calibration.`

---

## 2. Chuẩn bị trước buổi bảo vệ

1. Đổi tên checkpoint như mục 1.
2. Mở demo, nạp dataset WaveTrack. Video chạy 30 FPS, 26.096 frame. Frame nhãn `k` ứng với giây `k/30`.
3. **Tạo scenario "Test set"** trong menu Scenario, từ **696 s đến 869 s** (11:36 → 14:29). Đây là 174 frame test (frame 20880 → 26070), chưa từng dùng để train cả ba model. Chỉ demo trong đoạn này.
4. Trong Settings chọn **Playback mode → Sequential**, để hai model xử lý đúng cùng các frame. Chế độ Realtime có thể bỏ frame khác nhau.
5. Giữ một backend cho cả hai model, nên dùng **PyTorch (default)**. Nếu dùng TensorRT, build engine cho cả hai checkpoint từ trước buổi.
6. Tạo **FP16 cache** cho đoạn test để video không bị giật khi trình chiếu.
7. **Chọn trước 2–3 thời điểm đông người** trong đoạn test để pause khi demo. Ghi lại giây (ví dụ 7xx s): ___ s, ___ s, ___ s.
8. **Quay video dự phòng** màn hình cả hai lượt chạy, phòng khi GPU hoặc laptop gặp sự cố.
9. Display: bật **Cylinders** và **People overlays**. Màu và kích thước giữ nguyên cho cả hai model.

---

## 3. Kịch bản từng bước

### Bước 1. Đặt vấn đề (30 s)
**Màn hình:** demo dừng ở đầu scenario "Test set".

> "Gán nhãn đa camera rất tốn công: mỗi người phải được đánh dấu trên 5 camera, ở từng frame. Thực tế nhãn thường bị thiếu. Để mô phỏng, nhóm em xóa ngẫu nhiên 60% số người trong nhãn train, chỉ giữ 40%. Hai model sắp chạy có cùng kiến trúc, chỉ khác nhãn và hàm loss khi train. Đoạn video này là tập test, model chưa từng thấy khi train."

### Bước 2. Model full supervision (60 s)
**Thao tác:** Settings → Checkpoint → `mvdet_wave_full_e10.pt` → Load → Play khoảng 20 giây → Pause tại thời điểm đông người đã chọn.

> "Đây là cận trên: model được train với 100% nhãn. Trên 174 frame test, MODA đạt 96,6%."

**Thao tác:** click vào một view, nhấn **Tab** để chọn lần lượt từng người, chỉ cho hội đồng thấy cùng một người được định vị khớp trên BEV và trên các camera.

### Bước 3. Model AABL + PL, chỉ 40% nhãn (75 s)
**Thao tác:** Pause → chọn `mvdet_wave_drop60_aabl_pl.pt` → Load. Video tự quay về đầu scenario. Play đến **cùng thời điểm** vừa pause → Pause.

> "Model này chỉ được train với 40% nhãn. AABL không phạt những vùng mà model tin là có người nhưng chưa được gán nhãn. Pseudo label từ YOLO bổ sung bằng chứng ở những vị trí đó. Kết quả: MODA đạt 95,5%, chỉ kém model đủ nhãn 1,1 điểm."

**Thao tác:** Tab qua từng người tại cùng frame. Nếu có người bị bỏ sót hoặc phát hiện sai, chỉ thẳng vào đó. Hội đồng đánh giá cao việc chủ động nói ra.

### Bước 4 (tùy chọn). Đối chứng: cùng 40% nhãn, dùng loss gốc (45 s)
**Thao tác:** chọn `mvdet_wave_drop60.pt` → Load → Play đến cùng thời điểm → Pause.

> "Cùng 40% nhãn nhưng dùng loss gốc: những người chưa được gán nhãn bị coi là nền, nên model học cách bỏ qua người. MODA chỉ còn 52%: precision gần 100% nhưng recall khoảng 52%. Model không phát hiện sai, nó chỉ bỏ sót người."

### Bước 5. Chi phí triển khai (30 s)
**Thao tác:** Settings → Benchmark với checkpoint AABL + PL.

> "AABL và PL chỉ thay đổi cách train, không thay đổi model. Cả hai checkpoint có cùng 5,57 triệu tham số và cùng thời gian suy luận. Lợi ích nằm ở chi phí gán nhãn: giữ được khoảng 99% MODA của model đủ nhãn mà chỉ cần 40% số nhãn."

### Bước 6. Chốt bằng số liệu (30 s)
**Màn hình:** slide bảng ở mục 4.

---

## 4. Bảng số liệu để chiếu

| Model | Nhãn train | MODA | Precision | Recall | Sai số vị trí |
|---|---:|---:|---:|---:|---:|
| Full supervision | 100% | 96,6 | 99,3 | 97,3 | 8,2 cm |
| **AABL + PL** | **40%** | **95,5** | 98,9 | 96,6 | 9,2 cm |
| Loss gốc | 40% | 52,1 | 99,8 | 52,3 | 8,7 cm |

Độ ổn định, từ 3 seed nhãn lồng nhau (`D:\wavetrack_robustness\runs\wavetrack_robust`): AABL + PL đạt 96,2 ± 0,1 (bỏ 20%), 96,0 ± 0,3 (bỏ 45%) và 95,3 ± 0,5 (bỏ 60%).

---

## 5. Câu hỏi hội đồng dễ hỏi

| Câu hỏi | Trả lời |
|---|---|
| Model full có thấy frame test không? | Không. Cả hai model train trên 696 frame đầu (80%); demo chạy trên 174 frame cuối. Bản 100/0 không dùng cho phần so sánh này. |
| Số liệu có phải chọn epoch tốt nhất trên test không? | Không. Lấy epoch cuối (epoch 10), ngưỡng cố định 0,4 cho cả ba model. |
| Một seed có đủ không? | Bảng chính là một seed. Ba seed với nhãn lồng nhau cho 95,3 ± 0,5 ở mức bỏ 60%, nhất quán với 95,5. |
| Loss gốc thấp vì ngưỡng 0,4 không hợp? | Một phần. Ở ngưỡng 0,3, loss gốc đạt khoảng 78% (trung bình 3 seed), AABL + PL vẫn khoảng 95,5%. Khoảng cách vẫn khoảng 17 điểm. Đây cũng là lý do không lấy con số chênh 43 điểm làm luận điểm chính. |
| Nếu nhãn bị thiếu không ngẫu nhiên? | Bỏ theo nhóm người: AABL + PL vẫn đạt 95,6. Bỏ người bị che khuất hoặc chỉ thấy ở ít camera: run AABL + PL bị sập khi train, đang kiểm tra lại. Đây là giới hạn hiện tại, không đưa vào demo. |
| Pseudo label từ YOLO có lấy từ tập test không? | Pseudo label chỉ dùng trên 696 frame train, theo log train. |
| Tốc độ? | Kiến trúc và số tham số giống hệt nhau, nên tốc độ suy luận như nhau. Xem phần Benchmark trong demo. |

---

## 6. Phương án dự phòng

- Demo lỗi hoặc GPU chậm: phát video quay sẵn (mục 2, bước 8).
- Load checkpoint báo `Using ... with wavetrack calibration`: tên file chưa được đổi. Dừng lại, đổi tên rồi Scan lại.
- Không chạy được Benchmark: nói số params (5,57 triệu cho cả hai) và chuyển sang slide.
