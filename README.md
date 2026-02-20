📌 Drowsiness Detection System

Mô tả dự án:
Phát triển hệ thống phát hiện buồn ngủ dựa trên dữ liệu tín hiệu chớp mắt đã được gán nhãn. Hệ thống sử dụng mô hình AI để phân loại trạng thái tỉnh táo và buồn ngủ, hướng tới khả năng triển khai trên hệ thống nhúng thời gian thực.

Dự án bao gồm các bước: tiền xử lý dữ liệu, tạo cửa sổ tín hiệu (windowing), huấn luyện mô hình AI và triển khai suy luận (inference) bằng C để tối ưu cho môi trường tài nguyên hạn chế.

📂 Mô tả các file

Folder main
Folder chưa code nhúng cho ESP 32 phục vụ đo tín hiệu EOG và phát hiện bằng Egle-AI

AI.py
Script huấn luyện mô hình AI bằng Python. Bao gồm xử lý dữ liệu, training, evaluation và xuất trọng số mô hình.

AI_test.c
Chương trình C dùng để triển khai suy luận (inference) mô hình đã huấn luyện. Phục vụ kiểm tra khả năng chạy trên hệ thống nhúng.

windowed_labeled_blink.csv
Dataset đã được xử lý theo từng cửa sổ tín hiệu (windowed data) và gán nhãn trạng thái (tỉnh táo/buồn ngủ). Dùng để huấn luyện và kiểm thử mô hình.
