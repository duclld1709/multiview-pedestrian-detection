# MVDet-Lite và MVDeTr-Lite trên WaveTrack (theo công thức BEVNet)

Thư mục này train lại MVDet và MVDeTr trên WaveTrack bằng pipeline của BEVNet (`D:\demo_org`,
`train_bev.py`), để ra hai checkpoint dùng thẳng trong realtime demo:
`checkpoints/mvdet_wave_full.pt` và `checkpoints/mvdetr_wave_full.pt`.

## Kiến trúc

Cả hai giữ đúng giao diện BEVNet (`backbone`, `reduce`, `ground_logits`), nên demo chạy được với cả ba
backend (PyTorch, channels-last, TensorRT). Phần dùng chung lấy từ BEVNet: ảnh rectified 960×544,
ResNet-18 dilated stride 8, chiếu feature từng camera xuống lưới BEV 5 cm bằng calibration
(`grid_sample`), kênh toạ độ BEV, heatmap logit 1 kênh.

| | MVDet-Lite | MVDeTr-Lite |
|---|---|---|
| Bottleneck | Conv1×1 → 32 kênh | Conv1×1 → 48 kênh |
| Fusion | ghép (concat) feature 5 camera theo thứ tự + coord map (MVDet) | 2 block shadow attention: deformable sampling trên BEV riêng của từng view (MVDeTr) |
| BEV head | 3 conv 3×3 dilation 1, 2, 4 (MVDet map_classifier), 128 kênh | conv 3×3 → 64 → conv dilated → 1 |
| Nhánh phụ từng view | head/foot heatmap ở ảnh/4 (MVDet img_classifier) | CenterNet foot heatmap + offset + wh ở stride 8 (MVDeTr) |
| Loss BEV gốc | Gaussian MSE, σ = √5·10 cm ≈ 22 cm | CenterNet focal, σ = 25 cm |
| AABL (`brl`) | BRLGaussianMSE (pos .1, confuse .3, β .1) trên BEV và head/foot | BRLFocalLoss (pos .1, confuse .4, β .05) trên BEV và heatmap view |
| PL | FramePseudoLoss `mse`, w 0.1, conf ≥ 0.5 | FramePseudoLoss `focal_logits`, w 0.1, conf ≥ 0.5 |

σ và loss theo đúng bản gốc của từng phương pháp (đổi từ ô 10 cm sang mét). Loss MSE so sánh
`sigmoid(logit)` với target vì demo luôn lấy sigmoid đầu ra.

### Pruning

Backbone được **structured pruning** (cắt cả filter, ra mạng dense nhỏ hơn chạy nhanh với cuDNN/TensorRT),
chọn kênh từ trọng số ImageNet trước khi train:
- kênh trong block: L1-norm filter của conv1 (Li et al., 2017);
- kênh đầu ra stage, dùng chung bởi các nhánh residual: tổng |γ| BatchNorm (Network Slimming, 2017).

Đo trên RTX 4050 Laptop, FP16, 1 frame = 5 camera 960×544, lưới BEV 141×177 (`training/benchmark_speed.py`):

| Model | Params (M) | GMAC | ms/frame | so với BEVNet |
|---|---:|---:|---:|---:|
| BEVNet (chuẩn) | 11.84 | 496.9 | 67.7 | 1.00× |
| MVDet-Lite, không prune | 11.53 | 488.5 | 65.0 | 1.04× |
| **MVDet-Lite, layer4 ×0.5** | 5.55 | 244.8 | 40.8 | **1.66×** |
| MVDeTr-Lite, không prune | 11.31 | 484.4 | 79.4 | 0.85× (chậm hơn) |
| **MVDeTr-Lite, layer4 ×0.5** | 5.33 | 240.6 | 55.3 | **1.22×** |
| MVDeTr-Lite, bỏ layer4 | 2.90 | 141.6 | 42.8 | 1.58× |

Layer4 dilated chiếm ~70% compute của backbone. Giữ 50% kênh layer4 là mức cắt nhỏ nhất để **cả hai**
model nhanh hơn BEVNet (MVDeTr-Lite chưa prune chậm hơn BEVNet), nên dùng chung mức này cho cả hai.

## Công bằng khi so sánh

Mọi model dùng chung: cùng ảnh cache (INTER_AREA 960×544), cùng lưới BEV, cùng augmentation (color jitter +
scale/translate từng view, áp đồng thời lên lưới chiếu), AdamW lr 3e-4 (backbone ×0.25, wd 1e-4),
OneCycle 10% warm-up, batch 2 frame, 40 epoch, AMP, seed 0, nhánh phụ weight 1, cùng cách giải mã
(ngưỡng 0.4, NMS 5×5, cách nhau ≥ 0.3 m) và cùng metric (ghép trong bán kính 0.5 m, MODA/MODP).

- **Split 80/20 theo thời gian**: 696 frame đầu train, 174 frame cuối test (870 frame nhãn).
- Kết quả báo cáo là **epoch cuối** trên test. Test giữa chừng (mỗi 5 epoch) chỉ để theo dõi, không dùng
  chọn checkpoint (không có tập val riêng nên chọn theo test là rò rỉ).
- **drop60**: bỏ 60% người trong mỗi frame **train** bằng đúng RNG của `simulate_dropped_annotations.py`
  (seed 1, instance mode) nên mọi model thấy cùng một bộ nhãn thiếu; nhãn test giữ đủ.
- **PL**: một pseudo cache YOLO (yolo26s, imgsz 1280, conf 0.2) dùng chung cho mọi model.
  Lưu ý: bbox WaveTrack sinh từ hình trụ r = 0.25 m nên điểm giữa cạnh dưới bbox chiếu xuống sàn lệch tâm
  người ~24 cm về phía camera (đo trên GT). Đây là đặc tính của PL gốc, giữ nguyên.
- BEVNet được train lại trên cùng split 80/20 làm mốc chuẩn.

## Chạy

Môi trường `mvpd` (conda). Pseudo cache cần `ultralytics` (env `vts`; torchvision bản CPU nên chạy `--device cpu`).

```powershell
$PY = "C:\Users\ADMIN\miniconda3\envs\mvpd\python.exe"
# pseudo cache YOLO (đã có sẵn trong repo: training/pseudo_cache/wavetrack_yolo26s.json; chỉ chạy lại khi cần)
C:\Users\ADMIN\miniconda3\envs\vts\python.exe training\generate_pseudo_cache.py --data_root F:\thesis_dataset\WaveTrack-003\WaveTrack --weights F:\thesis_dataset\model_weights\yolo26s.pt --output training\pseudo_cache\wavetrack_yolo26s.json --device cpu
# toàn bộ kế hoạch (bỏ qua run đã xong; 100/0 chỉ chạy khi MODA 80/20 >= 0.97)
& $PY -m training.run_plan
& $PY -m training.summarize
# một run lẻ
& $PY -m training.train_lite --arch mvdetr-lite --out runs\wavetrack\mvdetr_full.pt
# tốc độ inference của checkpoint đã train
& $PY -m training.benchmark_speed --ckpt checkpoints\bevnet_wave_s4test.pt checkpoints\mvdet_wave_full.pt checkpoints\mvdetr_wave_full.pt
```

Thiết lập cho laptop (RTX 4050 6 GB, 31 GB RAM): batch 2, AMP, activation checkpointing cho shadow
attention, BN backbone đóng băng; ảnh được cache sẵn một lần ở `data/cache/` (~6.8 GB, memmap, đọc
theo batch với double-buffer) nên mỗi epoch không decode PNG.

Kết quả từng run: `runs/wavetrack/<run>.log`, `.run.json` (lịch sử loss, test, sweep ngưỡng), `.split.json`.

## Kaggle

`training/train_wavetrack_lite.ipynb` (thực nghiệm AABL + PL) clone branch `lite-trainer` và train 10 run trên
WaveTrack, **10 epoch** (lịch AABL + PL gốc của MVDeTr), còn lại là công thức BEVNet, split 80/20. Với mỗi kiến trúc
`<arch>` = `mvdet` / `mvdetr` (đều Lite):

| Run | Thiết lập | Checkpoint |
|---|---|---|
| `<arch>_full_e10` | nhãn đầy đủ (trần) | `<arch>_wave_full_e10.pt` |
| `<arch>_drop60_e10` | bỏ 60% nhãn, loss gốc (sàn) | `<arch>_wave_drop60_e10.pt` |
| `<arch>_drop60_aabl_pl_e10` | + AABL + PL | `<arch>_wave_drop60_aabl_pl_e10.pt` |
| `<arch>_drop60_aabl_e10`, `<arch>_drop60_pl_e10` | chỉ AABL / chỉ PL | `<arch>_wave_drop60_aabl_e10.pt`, `..._pl_e10.pt` |
| `mvdet_meanmax_<như trên>_e10` | MVDet-Lite gộp view bằng mean/max như BEVNet (`--fusion meanmax`), tắt được camera trong demo; chỉ chạy khi nêu tên với `--only`. Đây là các model demo dùng | tên gọn `mvdet_wave_<như trên>.pt`, ví dụ `mvdet_wave_drop60_aabl_pl.pt` |
| `bevnet_<như trên>_e10` | BEVNet gốc (ResNet-18 đầy đủ, mean/max, loss focal; AABL = BRL focal) với cùng 5 thiết lập, 10 epoch; chỉ chạy khi nêu tên với `--only` | tên gọn `bevnet_wave_<như trên>.pt`, ví dụ `bevnet_wave_drop60_aabl_pl.pt` |

Mỗi checkpoint train xong được notebook xuất thêm `<tên>.onnx` cạnh `<tên>.pt` (toàn bộ mô hình, đầu vào của backend
TensorRT FP16 trong demo) và nén cả hai vào file zip. Checkpoint train ở local thì xuất bằng
`python -m realtime_demo.export_onnx <tên>.pt` sau khi chép vào `checkpoints/`.

MVDeTr-Lite có AABL hoặc PL giải mã ở ngưỡng 0.6 (như MVDeTr gốc), còn lại 0.4. Add dataset WaveTrack vào *Input*,
**GPU T4 ×2** + **Internet On**, *Save & Run All* (~2 giờ). Các run khác vẫn chạy được ở local bằng
`python -m training.run_plan [--only ...]` (`--preset wildtrack|multiviewx` cho hai benchmark). Code thay đổi thì
commit + push branch rồi chạy lại notebook.
