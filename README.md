# MVPD — Realtime demo

## Chạy trên Windows hoặc Linux

Giải nén `MVPD_Demo.zip`, cài `uv` và mở terminal trong thư mục vừa giải nén. Trong bước setup, `uv` tạo môi trường riêng `.venv-mvpd` với Python 3.11 và chọn bản PyTorch theo GPU, driver và hệ điều hành. Setup chạy thử các phép toán inference để xác nhận backend đã cài. Nếu backend GPU được chọn tự động chạy thử thất bại, setup chuyển sang bản CPU. [Cài uv](https://docs.astral.sh/uv/getting-started/installation/) · [Cách uv chọn backend PyTorch](https://docs.astral.sh/uv/guides/integration/pytorch/#automatic-backend-selection)

**1. Setup môi trường (Windows và Linux)**

Kiểm tra `uv` đã được cài chưa:

```sh
uv --version
```

Cài `uv` nếu lệnh trên chưa chạy được:

**Linux và macOS**

```sh
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**Windows (PowerShell)**

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

```sh
uv run --no-project --python 3.11 python setup_demo.py
```

Thêm `--backend cpu` vào cuối lệnh setup nếu muốn dùng CPU.

**2. Kích hoạt môi trường**

**Windows (PowerShell)**

```powershell
.\.venv-mvpd\Scripts\Activate.ps1
```

**Linux**

```sh
. .venv-mvpd/bin/activate
```

**3. Tải và chuẩn bị dataset (nếu máy chưa có)**

Chạy tại thư mục demo. Lệnh sau tự cài `gdown` trong môi trường tạm của `uv`, tải [thư mục dataset trên Google Drive](https://drive.google.com/drive/folders/1k4qLz_JNe6sHdKfp_rqpPhl8zgZ1ENSf?usp=sharing) và chuẩn bị `./Dataset/`:

```sh
uv run --no-project --python 3.11 --with "gdown>=5.2,<6" python setup_dataset.py
```

Để chọn nơi lưu, thêm `--dest` (thư mục cha của `Dataset/`, mặc định là thư mục hiện tại `.`):

```powershell
uv run --no-project --python 3.11 --with "gdown>=5.2,<6" python setup_dataset.py --dest "D:\Duc_Data\AIP491"
```

```sh
uv run --no-project --python 3.11 --with "gdown>=5.2,<6" python setup_dataset.py --dest "/home/user/data"
```

Nếu `gdown` tải từ Google Drive gặp lỗi, có thể chép dataset đã có trên máy lên server bằng `rsync` (chạy trong Git Bash/WSL hoặc môi trường có `rsync` và SSH):

```sh
rsync -avP /d/Duc_Data/AIP491/Dataset/ user@server_ip:/home/ezycloudx-admin/multiview-pedestrian-detection/Dataset/
```

Trên Git Bash, đường dẫn Windows `D:\Duc_Data\AIP491\Dataset` được viết thành `/d/Duc_Data/AIP491/Dataset/`. Trên WSL, dùng đường dẫn tương ứng, ví dụ `/mnt/d/Duc_Data/AIP491/Dataset/`. Thay `user` và `server_ip` bằng thông tin SSH của server. Dấu `/` cuối đường dẫn nguồn sẽ chép **nội dung** dataset vào thư mục `Dataset/` trên server.

Script dùng `gdown --folder --continue` để tải thư mục. Google Drive hiện chứa ba ZIP riêng (`WaveTrack.zip`, `Wildtrack.zip`, `MultiviewX.zip`), không cần tạo ZIP chung trên Drive. Script cũng hỗ trợ ZIP ngoài chứa các ZIP con: giải nén lần lượt các lớp và xóa từng ZIP **sau khi giải nén thành công**, rồi chuẩn hóa thành:

```text
<dest>/Dataset/
  WaveTrack/
  Wildtrack/
  MultiviewX/
```

Nếu cả ba dataset đã có calibration và dữ liệu camera, script bỏ qua tải. Dataset đã có được giữ nguyên; thư mục đích tồn tại nhưng chưa đầy đủ sẽ báo lỗi để tránh ghi đè. Nếu tải hoặc giải nén bị gián đoạn, chạy lại cùng lệnh; dữ liệu tải tạm nằm trong `<dest>/.mvpd-dataset-download/`. Cuối cùng script in đường dẫn tuyệt đối tới **Dataset** để nhập vào web. Ví dụ Windows phía trên cho kết quả `D:\Duc_Data\AIP491\Dataset`.

**4. Chạy server web**

```sh
python -m realtime_demo.server
```

Mở [http://127.0.0.1:8770](http://127.0.0.1:8770/) và nhập đường dẫn tuyệt đối tới thư mục **Dataset**, ví dụ `D:\Duc_Data\AIP491\Dataset` hoặc `/home/user/Dataset`. Web tự quét lại đường dẫn đã lưu mỗi khi mở trang. **Settings → Dataset → Scan** dùng để đổi thư mục hoặc quét lại. Menu mang tên dataset đang chạy trên thanh công cụ liệt kê các bộ đã phát hiện. Có thể đổi trong lúc inference đang chạy. Demo đợi lượt xử lý hiện tại hoàn tất, tải dataset mới và tiếp tục từ đầu dataset đó.

```text
Dataset/
  WaveTrack/
    calibrations/calibration.json
    cam1.mp4 … cam5.mp4
  Wildtrack/
    calibrations/intrinsic_zero/ · calibrations/extrinsic/
    Image_subsets/C1/ … Image_subsets/C7/
  MultiviewX/
    calibrations/intrinsic/ · calibrations/extrinsic/
    Image_subsets/C1/ … Image_subsets/C6/
```

Chỉ cần có một trong ba bộ. Với Wildtrack và MultiviewX, dùng **Direct images** để chạy bộ ảnh gốc. Để dùng **Direct MP4**, thêm đủ MP4 đã đồng bộ theo thứ tự camera với tên `cam1.mp4`, `cam2.mp4`, v.v. tại thư mục dataset hoặc `videos/`. Video dùng kích thước ảnh theo calibration và FPS bằng nhau. MP4 mặc định dùng hệ ảnh đã khử méo. Với WaveTrack raw, đặt đủ XML gốc trong `calibrations/intrinsic_original/` để demo khử méo tại chỗ. MP4 trong `videos_rectified/` luôn được đọc theo calibration đã khử méo. [Wildtrack](https://www.epfl.ch/labs/cvlab/data/data-wildtrack/) · [MultiviewX và MVDet](https://github.com/hou-yz/MVDet)

## Tương tác dashboard

- Double click vào một view để chỉ xem camera đó và BEV bên cạnh; double click lần nữa để trở về layout trước đó.
- Trong **Display**, chọn **Shape → Cylinders** để thay bbox bằng hình trụ cao **1,8 m**, bán kính **0,25 m**, đặt tại điểm BEV của mỗi người. Hình trụ dùng calibration của camera và màu của bbox. **People overlays** bật/tắt nhãn ở các view; **Occluded people** cho phép hiện cả người bị che khuất.
- Nhấn **Space** để Pause / Resume, giống nút ▶/⏸. Phím không có tác dụng khi con trỏ đang ở ô nhập, ô chọn, hoặc khi một menu đang mở.
- Khi đã **Pause** và frame đang xem có kết quả inference, click vào view rồi nhấn **Tab** để lần lượt chọn từng người; **Shift+Tab** chọn ngược lại. Người được chọn hiện xanh lá trên BEV và bbox/hình trụ ở các view. Chạy tiếp, đổi frame hoặc đổi dataset sẽ xóa lựa chọn. Xem và chọn người khi dừng không chạy inference mới.

## Checkpoint

Demo dùng các model **MVDet-Lite gộp view bằng mean/max** do `training/train_wavetrack_lite.ipynb` train trên WaveTrack
(split 80/20, 10 epoch). Mỗi model có hai file trong `checkpoints/`, cùng một bộ weight:

| Model | Thiết lập | File |
|---|---|---|
| `mvdet_wave_full` | nhãn đầy đủ (trần) | `.pt` + `.onnx` |
| `mvdet_wave_drop60` | bỏ 60% nhãn, loss gốc (sàn) | `.pt` + `.onnx` |
| `mvdet_wave_drop60_aabl_pl` | bỏ 60% nhãn + AABL + PL (mặc định) | `.pt` + `.onnx` |
| `mvdet_wave_drop60_aabl` | bỏ 60% nhãn + chỉ AABL | `.pt` + `.onnx` |
| `mvdet_wave_drop60_pl` | bỏ 60% nhãn + chỉ PL | `.pt` + `.onnx` |

**Settings → Checkpoint** liệt kê mỗi model một lần; **Model file** chọn đọc `.pt` hay `.onnx` của model đó
(mục dưới), rồi bấm **Load model**.
Gộp mean/max không phụ thuộc số lượng hay thứ tự camera, nên tắt/bật được camera khi dừng.

Thêm model mới: chép `<tên>.pt` từ file zip của notebook vào `checkpoints/` cùng `<tên>.onnx` (notebook đã xuất sẵn),
hoặc xuất lại bằng `python -m realtime_demo.export_onnx <tên>.pt`. Wildtrack và MultiviewX không có model riêng, nên demo
dùng model WaveTrack chiếu theo calibration của bộ đó (chỉ chọn được file `.pt`, vì lưới BEV khác lưới lúc train).
Các checkpoint đời cũ (BEVNet, MVDet-Lite concat, MVDeTr-Lite) không còn nằm trong `checkpoints/`.

## Model file và inference backend

Chọn trong **Settings → Model and source**, rồi bấm **Load model**. File được chọn quyết định cách xử lý:

**`.pt` (luồng gốc của demo).** Đọc checkpoint PyTorch; **Inference backend** chọn cách chạy, đổi được khi đã dừng và
được lưu cùng các thiết lập khác:

- **PyTorch (default)**: mixed precision trên GPU.
- **PyTorch channels-last + cuDNN**: tối ưu convolution trên NVIDIA CUDA.
- **TensorRT FP16**: demo xuất backbone ảnh của `.pt` sang ONNX ngay trong bộ nhớ và build engine TensorRT FP16;
  chiếu xuống mặt sàn, gộp view và head BEV vẫn chạy PyTorch. Không cần file `.onnx`. Nếu TensorRT không chạy được,
  demo báo lý do và dùng PyTorch.

**`.onnx` (lựa chọn riêng).** Đọc `<tên>.onnx`: đồ thị chứa toàn bộ model (backbone, chiếu xuống mặt sàn bằng
`grid_sample`, gộp view, head BEV) và chạy thành **một** engine TensorRT FP16. Thứ tự camera, lưới BEV, ngưỡng và kích
thước ảnh lấy từ metadata của chính file đó; weight trong `.pt` không được nạp, demo chỉ đối chiếu SHA-256 của `.pt`
(nếu có) để chắc hai file là cùng một model. Với `.onnx`, backend luôn là TensorRT FP16 (hai lựa chọn PyTorch bị khóa);
backend đã lưu cho `.pt` không đổi.

```powershell
python -m realtime_demo.export_onnx                 # mọi checkpoints/*.pt
python -m realtime_demo.export_onnx mvdet_wave_full.pt
```

Nếu thiếu `.onnx`, `.onnx` cũ hơn `.pt`, hoặc lưới BEV không khớp dataset, demo báo lý do khi nạp. Lần đầu dùng mỗi
model với một kích thước đầu vào, TensorRT build engine trong thư mục `tensorrt/` cạnh file cấu hình (có thể mất vài
phút); các lần sau dùng lại engine đã lưu. Hai luồng có engine riêng.

Trên Windows, cài hai gói sau vào môi trường demo để bật TensorRT, sau đó khởi động lại server. [Hướng dẫn cài TensorRT](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/installing-tensorrt/install-pip.html)

```powershell
uv pip install --python .\.venv-mvpd\Scripts\python.exe "tensorrt-cu12>=10,<11" onnx
```

## Phím 1–6: phát từ các cảnh dừng

Nhấn **1–6** (hàng số hoặc bàn phím số) để phát từ 6 cảnh dừng (các kịch bản ngắn dưới 1 s, theo thứ tự trong `realtime_demo/scenarios/<dataset>.json`; với WaveTrack: 1 = 625 s, 2 = 660 s, 3 = 723 s, 4 = 752 s, 5 = 773 s, 6 = 796 s). Demo dừng nếu đang chạy, thoát kịch bản đang chọn, tua tới thời điểm bắt đầu của cảnh rồi **phát tiếp liên tục** từ đó, thay vì chỉ hiện một frame. Phím không có tác dụng khi con trỏ đang ở ô nhập hoặc ô chọn.

## Causal tracking (hậu xử lý, luôn bật cho drop + AABL + PL)

- **Chỉ áp dụng cho model drop + AABL + PL** (tên checkpoint có `drop` và `aabl_pl`, ví dụ `mvdet_wave_drop60_aabl_pl`, cả `.pt` lẫn `.onnx`), và luôn bật. Các model khác luôn dùng decode gốc. Giao diện không có nút bật/tắt; muốn tắt để thử thì gọi `POST /api/tracking` với `{"enabled": false}`.
- **Hiển thị:** người do tracker thêm vào được vẽ như mọi người khác (nét liền, nhãn là giá trị heatmap).
- **Ngoài ROI:** demo không hiển thị detection nào nằm ngoài ROI, với mọi model và cả khi tắt tracking. Lưới BEV rộng hơn ROI 0,5 m mỗi phía nên model vẫn có thể bắt người ở đó; khi tính MODA, những detection này vẫn bị tính là FP.
- **Cách hoạt động** (`multiview_detector/utils/bev_tracker.py`, chỉ dùng các frame đã qua): mọi detection gốc (ngưỡng của checkpoint, thường là 0,4) được giữ nguyên. Tracker chỉ **thêm** người, và chỉ thêm người **bên trong ROI**. Tracker thêm hai loại:
  - đỉnh yếu (0,2–0,4) nối tiếp một track đã xác nhận;
  - người bị dính vào đốm của người bên cạnh: track được giữ ở vị trí dự đoán tối đa 5 s.
- **Khởi động lại:** tua hoặc nhảy quá 1,5 s thì tracker khởi động lại, nên muốn thấy tác dụng phải phát liên tục vài giây trước cảnh cần xem.
- **Đánh giá:** `outputs/demo_rehearsal/onnx_validation/track_eval.py`.

## Tạo cache toàn bộ dataset

Tạm dừng inference rồi vào **Settings → FP16 cache**. Nhập đường dẫn thư mục, chọn FPS và bấm **Generate**. Demo lấy mẫu từ đầu đến hết bản ghi đồng bộ ở FPS đã chọn, dựa trên nguồn và kích thước đầu vào đang dùng. FPS có thể là số thập phân từ trên 0 đến FPS của nguồn. Phần ước tính dung lượng hiển thị kích thước tensor FP16, cộng thêm dung lượng JPEG xem trước khi ghi cache.

Theo dõi tiến trình ngay trong menu. Nếu bấm **Cancel**, bấm **Generate** lại với cùng thư mục, nguồn và FPS để tiếp tục. Khi hoàn tất, chọn **FP16 cache** ở **Video source** để phát cache vừa tạo. Nếu đang phát từ một cache, demo dùng bản vừa tạo cho lượt inference tiếp theo.

**Advanced → Input source → Prefetch frames during inference** áp dụng cho cả **FP16 cache**, **Direct MP4** và **Direct images**, ở cả **Realtime** và **Sequential**. Prefetch mặc định bật, đọc trước tối đa một batch vào RAM trong lúc inference batch hiện tại. Tạm dừng để bật/tắt; lựa chọn được giữ khi đổi nguồn trong phiên chạy. Không cần tạo lại cache. FPS phát vẫn phụ thuộc FPS đã chọn khi tạo cache.

**Benchmark** dùng đúng trạng thái prefetch đang chọn: bật thì đọc batch tiếp theo song song với inference/hậu xử lý, tắt thì đọc và xử lý tuần tự. Mỗi batch size có một lượt warm-up và ba lượt đo, tính cả thời gian chờ dữ liệu và chuyển lên GPU, không chờ theo nhịp FPS phát. Median/P95 là thời gian mỗi chu kỳ xử lý trong pipeline; khi bật prefetch, chúng không phải độ trễ toàn trình từ lúc bắt đầu đọc một batch. Kết quả hiển thị nguồn và trạng thái prefetch đã dùng.

Dùng **Scan** nếu muốn tìm cache có sẵn trong một thư mục. Nếu có nhiều cache tương thích, demo ưu tiên cache của nguồn chính và FPS cao nhất. Có thể nhập thư mục chứa trực tiếp `manifest.json` để chọn một cache cụ thể. Các thiết lập mặc định nằm tại `%LOCALAPPDATA%\BEVLab\realtime.json` trên Windows và `~/.config/bev-lab/realtime.json` trên Linux.

## Điều khiển

- **Realtime** phát theo thời gian thực và lấy frame mới nhất. **Sequential** đi qua từng frame và cho phép chọn batch 1/2/4/8.
- **Benchmark** đo thông lượng và độ trễ theo nguồn và camera đang chọn. Khi tạm dừng có thể tua, bật/tắt camera, đổi nguồn và đổi chế độ phát.
- **Scenarios** lưu các khoảng phát theo dataset trong repo, ở `realtime_demo/scenarios/<dataset>.json` (ví dụ
  `wavetrack.json`), nên clone về là có sẵn. Chọn một khoảng để giới hạn tua và suy luận trong khoảng đó. Lưu hoặc
  xóa scenario trong demo sẽ sửa thẳng file này; commit file để chia sẻ. Nếu repo chưa có file cho một dataset, demo
  đọc file cũ `outputs/realtime_demo_scenarios.json` trong thư mục dataset (nếu có), và lần lưu đầu tiên tạo file trong repo.
- **Display** điều khiển bbox, ROI và lưới. Camera preview và bbox thuộc cùng frame inference. WaveTrack dùng sơ đồ và bố cục gốc, Wildtrack có bảy camera quanh bản đồ, MultiviewX có sáu camera bên cạnh bản đồ.

Để đọc bản ghi WaveTrack và cache cũ từ một checkout trước đây, dùng `python -m realtime_demo.server --session data/20261107 --prepare`.

## Đóng gói lại

Sau khi thêm model vào `checkpoints/`, chạy `python -m realtime_demo.package` để cập nhật `dist/MVPD_Demo.zip`. ZIP chứa mã ứng dụng, hướng dẫn, script setup bằng uv và mọi model trong `checkpoints/` (cả `.pt` lẫn `.onnx`). Dataset và cache được cung cấp bằng đường dẫn trên máy chạy.
