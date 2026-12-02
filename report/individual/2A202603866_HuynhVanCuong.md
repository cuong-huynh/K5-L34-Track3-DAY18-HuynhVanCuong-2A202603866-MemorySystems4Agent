# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- Họ và tên: Huỳnh Văn Cường
- MSSV: 2A202603866
- Link repo và commit code đã chạy: https://github.com/cuong-huynh/K5-L34-Track3-DAY18-HuynhVanCuong-2A202603866-MemorySystems4Agent · xem `main` HEAD sau push bonus
- Python, hệ điều hành, lệnh cài đặt và chạy: Python 3.12.10 · Windows 10 · PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r lab/config/requirements.txt
python lab/tools/check_frozen.py
python lab/tools/test_lab.py -q
python lab/src/benchmark.py
python lab/tools/run_bonus_demo.py
```

Live bonus (tuỳ chọn, môi trường riêng): `pip install -r lab/config/requirements-live.txt`, copy `lab/config/env.example` → `.env`, đặt key, bỏ `LAB_FORCE_OFFLINE`.

## Thiết kế CP1–CP3

Ba lớp nhớ tách biệt:

1. **Short-term / thread** — Baseline giữ `SessionState.messages` theo `thread_id` (RAM). Advanced dùng `CompactMemoryManager` cho recent messages + summary theo thread.
2. **Persistent `User.md`** — `UserProfileStore` ghi `state/profiles/<user>/User.md` dạng field (`name`, `location`, `profession`, …). Instance mới đọc lại từ disk.
3. **Compact** — khi vượt `threshold_tokens`, giữ `keep_messages` gần nhất, nén phần cũ vào summary và **kế thừa summary trước**.

Estimator dùng chung: `estimate_tokens` = `0` nếu rỗng, còn lại `len // 4`.

Extraction bỏ câu hỏi/nhiễu họp/câu đùa, áp correction. Response Advanced chỉ nêu fact **hiện tại**. Path user bị chặn `..`, `/`, `\`, `:`.

## Hai bảng benchmark CP4

Nguồn: [`lab/results/benchmark.txt`](../../lab/results/benchmark.txt). Chạy lại lần 2 trùng hướng kết quả (state tạm sạch).

### Standard

| Agent    | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|----------|-------------------:|------------------------:|---------------------:|-----------------:|----------------------:|------------:|
| Baseline | 2062 | 9586 | 0 | 0 | 0 | 0 |
| Advanced | 2139 | 18366 | 0.679 | 3.56 | 379 | 0 |

### Long-Context Stress

| Agent    | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|----------|-------------------:|------------------------:|---------------------:|-----------------:|----------------------:|------------:|
| Baseline | 2441 | 20822 | 0 | 0 | 0 | 0 |
| Advanced | 2513 | 10694 | 0.5 | 2.5 | 220 | 19 |

**Công thức đo**

- Recall: NFC + `casefold`; đủ expected → 1, một phần → 0.5, không/empty → 0.
- Quality: `5 * (hits / len(expected))`, clamp `[0, 5]`.
- Agent tokens / prompt / compact / memory growth theo `docs/contracts.md`.

## Phân tích và test CP5

- Advanced nhớ qua instance nhờ `User.md`; Baseline quên ở thread mới.
- Hội thoại ngắn: Advanced tốn prompt hơn vì cộng profile.
- Stress: compact giảm prompt (10694 vs 20822) với 19 lần nén.
- Giới hạn: heuristic chuỗi + extraction regex chưa cover mọi cách nói → recall Standard ~0.68.

Bốn test cốt lõi + ba test bonus trong `lab/tests/student/test_agents.py`. Log: `pytest-core.txt`, `pytest-student.txt`.

## Bonus và tự đánh giá

Đã làm B1–B3. Bằng chứng: [`lab/results/bonus.txt`](../../lab/results/bonus.txt), `python lab/tools/run_bonus_demo.py`.

### B1 Confidence threshold (+3)

- `score_fact_confidence()` trong `memory_store.py`; Advanced chỉ ghi fact khi ≥ `config.confidence_threshold` (mặc định 0.7).
- Đối chứng: *“Hình như … Hà Nội”* (0.40) **không** vào `User.md`; *“Mình đang sống ở Huế”* (0.95) được ghi và recall đúng.
- Test: `test_bonus_confidence_threshold_before_after`.

### B2 Memory decay (+3)

- Hồ sơ managed có `# clock` và `# touch=N;hits=M`. Khi `enable_decay=True`, fact có `clock - touch > decay_ttl_turns` bị xóa.
- Mặc định `enable_decay=False` để benchmark dài không quên fact; bật trong test/demo.
- Đối chứng TTL=3: học tên → 4 lượt idle → mất tên khỏi hồ sơ/recall.
- Rủi ro: decay có thể quên fact vẫn đúng nếu không được củng cố — cần TTL cao hoặc reinforce khi dùng.
- Test: `test_bonus_memory_decay_ttl`.

### B3 Live mode (+4)

- `_maybe_build_langchain_agent` dùng `build_chat_model(config.model)`; `reply` đi live khi `live_mode` và không `force_offline`.
- Core/grader luôn `force_offline=True` → không cần API key.
- So sánh offline vs live-fake trong `bonus.txt` (cùng fact Huế); live thật cần `.env` + `requirements-live.txt`.
- Chi phí/rủi ro: tốn token API, gửi profile lên provider, output không deterministic; fallback offline nếu invoke lỗi.
- Test: `test_bonus_live_wiring_force_offline`.

**Tự chấm:** bắt buộc ~90–95/100 · bonus **10/10** (B1+B2+B3; B3 chứng minh wiring + fake compare, không bắt buộc hóa đơn API).

## AI, tài liệu tham khảo và khó khăn

- Công cụ AI: Cursor Agent hỗ trợ CP1–CP5 và bonus B1–B3.
- Nguồn: `docs/RULES.md`, `CHECKPOINTS.md`, `contracts.md`, `RUBRIC.md`, scaffold.
- Tự kiểm: `check_frozen`, `test_lab.py -q` (54 passed), `benchmark.py`, `run_bonus_demo.py`.
- Khó khăn: không để decay/clock ghi đè profile opaque dùng trong test prompt; tách confidence thấp khỏi fact chắc.
