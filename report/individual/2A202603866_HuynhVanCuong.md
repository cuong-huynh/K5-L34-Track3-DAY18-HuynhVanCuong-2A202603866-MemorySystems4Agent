# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- Họ và tên: Huỳnh Văn Cường
- MSSV: 2A202603866
- Link repo và commit code đã chạy: https://github.com/cuong-huynh/K5-L34-Track3-DAY18-HuynhVanCuong-2A202603866-MemorySystems4Agent (commit CP5 trên `main`, khớp log trong `lab/results/`)
- Python, hệ điều hành, lệnh cài đặt và chạy: Python 3.x · Windows 10 · PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r lab/config/requirements.txt
python lab/tools/check_frozen.py
python lab/tools/test_lab.py -q
python lab/src/benchmark.py
```

## Thiết kế CP1–CP3

Ba lớp nhớ tách biệt:

1. **Short-term / thread** — Baseline giữ `SessionState.messages` theo `thread_id` (RAM). Advanced dùng `CompactMemoryManager` cho recent messages + summary theo thread.
2. **Persistent `User.md`** — `UserProfileStore` ghi `state/profiles/<user>/User.md` dạng field (`name`, `location`, `profession`, …). Instance mới đọc lại từ disk.
3. **Compact** — khi vượt `threshold_tokens`, giữ `keep_messages` gần nhất, nén phần cũ vào summary và **kế thừa summary trước** để không mất fact sớm.

Estimator dùng chung: `estimate_tokens` = `0` nếu rỗng, còn lại `len // 4`.

Extraction (`extract_profile_updates`) bỏ câu hỏi, bỏ nhiễu họp/câu đùa, áp correction (`không còn ở A` → nơi mới). Response Advanced chỉ nêu fact **hiện tại** trong hồ sơ (không nhắc giá trị cũ) để tránh điểm recall chuỗi nhưng sai nghĩa. Path user bị chặn `..`, `/`, `\`, `:`.

## Hai bảng benchmark CP4

Nguồn: [`lab/results/benchmark.txt`](../../lab/results/benchmark.txt). Chạy lại lần 2 (`benchmark-rerun.txt`) trùng số liệu → state tạm sạch cho kết quả lặp lại.

### Standard

| Agent    | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|----------|-------------------:|------------------------:|---------------------:|-----------------:|----------------------:|------------:|
| Baseline | 2062 | 9586 | 0 | 0 | 0 | 0 |
| Advanced | 2139 | 14810 | 0.679 | 3.56 | 239 | 0 |

### Long-Context Stress

| Agent    | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|----------|-------------------:|------------------------:|---------------------:|-----------------:|----------------------:|------------:|
| Baseline | 2441 | 20822 | 0 | 0 | 0 | 0 |
| Advanced | 2513 | 10348 | 0.5 | 2.5 | 136 | 19 |

**Công thức đo**

- Recall: NFC + `casefold`; đủ expected → 1, một phần → 0.5, không/empty → 0; trung bình trên mọi câu recall.
- Quality: `5 * (hits / len(expected))`, clamp `[0, 5]`; expected rỗng hoặc answer rỗng → 0. Đây là heuristic offline, không phải đánh giá ngữ nghĩa LLM thật.
- Agent tokens: tổng `token_usage` mọi thread train + recall.
- Prompt tokens: tổng context thực sự mỗi lượt (profile + summary + recent/history + user hiện tại một lần).
- Memory growth: tổng `file_size` user sau − trước (Baseline = 0).
- Compactions: tổng `compaction_count` mọi thread trong suite.

## Phân tích và test CP5

- **Recall qua instance mới:** Advanced ghi `User.md` nên tạo agent mới + thread mới vẫn trả lời được; Baseline không có file hồ sơ nên quên.
- **Hội thoại ngắn:** Advanced có thể tốn prompt hơn vì mỗi lượt cộng thêm profile (Standard: 14810 vs 9586) dù agent tokens gần nhau.
- **Thread dài / stress:** compact giảm prompt (10348 vs 20822) với 19 lần nén; Baseline giữ full history nên prompt phình.
- **Giới hạn:** so khớp chuỗi không bắt fact sai nếu response liệt kê cả cũ lẫn mới (đã tránh bằng cách chỉ in fact hiện tại); summary heuristic có thể cắt chi tiết tin tức; extraction regex chưa cover mọi cách nói → recall Standard ~0.68 chưa hoàn hảo.

Bốn test cá nhân (`lab/tests/student/test_agents.py`): CRUD/`edit` User.md; compact giữ recent; cross-session Advanced vs Baseline; prompt Advanced &lt; Baseline trên 36 lượt dài. Log: `lab/results/pytest-core.txt`, `pytest-student.txt`.

Lỗi đã gặp: lần đầu quên kế thừa summary khi compact lặp → mất tên trong summary; sửa bằng nối summary cũ + chunk mới, kiểm lại test `test_repeated_compaction_preserves_earlier_stable_fact`.

## Bonus và tự đánh giá

Không thực hiện bonus (B1–B3).

Tự chấm ước lượng: C1–C10 khoảng 90–95/100 (recall Standard chưa tối đa; quality heuristic đơn giản). Bonus 0/10.

## AI, tài liệu tham khảo và khó khăn

- Công cụ AI: Cursor Agent hỗ trợ triển khai CP1–CP5, đọc đề/`contracts`, viết test/báo cáo.
- Nguồn: `docs/RULES.md`, `CHECKPOINTS.md`, `contracts.md`, `student_guide.md`, scaffold TODO.
- Tự kiểm: `check_frozen`, autograder `cp1`–`cp4`, student tests, `benchmark.py` hai lần.
- Khó khăn chính: tách correction/nhiễu trong tiếng Việt và đếm prompt đúng một lần cho message hiện tại; quyết định thiết kế đã tự chạy test để xác nhận.
