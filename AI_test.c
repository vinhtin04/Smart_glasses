/* cnn1d_forward.c
   Auto-generated forward inference for your CNN1D model using exported CSV weights.
   - Input: window length = 200, channels = 2 (raw + diff)
   - Model:
       Conv1D(8, kernel=5, padding='same') -> BatchNorm -> ReLU -> MaxPool(2)
       Conv1D(8, kernel=5, padding='same') -> BatchNorm -> ReLU -> MaxPool(2)
       Flatten -> Dense(16, relu) -> Dense(3, softmax)
   - Weights are embedded as const float arrays (rounded to 3 decimals).
   - Adaptive threshold logic at the end: if max_prob < 0.6, use diff_mean vs threshold to decide.
*/

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <string.h>
#include "lib_AI.h"

#define LABEL_FLAT 0
#define LABEL_FALLING 1
#define LABEL_RISING 2
#define NUM_CLASSES 3

/* =================== WEIGHT ARRAYS (generated & rounded to 3 decimals) ===================
   conv1_kernel[KERNEL_SIZE][INPUT_CH][CONV1_OUT]
   conv1_bias[CONV1_OUT]
   bn1_gamma, bn1_beta, bn1_mean, bn1_var  (len = CONV1_OUT)
   conv2_kernel[KERNEL_SIZE][CONV1_OUT][CONV2_OUT]
   conv2_bias[CONV2_OUT]
   bn2_gamma, bn2_beta, bn2_mean, bn2_var  (len = CONV2_OUT)
   dense1_weight[DENSE1_UNITS][FLATTEN_SIZE]
   dense1_bias[DENSE1_UNITS]
   dense2_weight[OUTPUT_UNITS][DENSE1_UNITS]
   dense2_bias[OUTPUT_UNITS]
   ======================================================================================= */

/* ===========================================================================================
   IMPLEMENTATION: conv1d, batchnorm, relu, maxpool1d, dense, softmax, adaptive threshold
   =========================================================================================== */

void print_classification_report(const int confusion_matrix[NUM_CLASSES][NUM_CLASSES], int total_samples) {
    printf("\n\n=== 🧠 KẾT QUẢ PHÂN LOẠI (Tính toán trong C) ===\n");
    printf("              precision    recall  f1-score   support\n\n");

    const char *labels[] = {"flat", "falling", "rising"};
    
    // Khởi tạo các biến tổng (dùng cho Macro Avg)
    float sum_precision = 0.0f;
    float sum_recall = 0.0f;
    float sum_f1 = 0.0f;

    // Tính Tổng Support (tổng số mẫu)
    int total_support = 0;
    for (int i = 0; i < NUM_CLASSES; i++) {
        for (int j = 0; j < NUM_CLASSES; j++) {
            total_support += confusion_matrix[i][j];
        }
    }
    
    // Tính toán cho từng lớp và tính tổng cho Weighted Avg
    float weighted_precision_sum = 0.0f;
    float weighted_recall_sum = 0.0f;
    float weighted_f1_sum = 0.0f;
    float correct_predictions = 0.0f;

    for (int i = 0; i < NUM_CLASSES; i++) {
        float TP = (float)confusion_matrix[i][i]; // True Positive
        correct_predictions += TP; // Cộng vào tổng dự đoán đúng

        float FN = 0.0f; // False Negative (Lỗi loại I - cột)
        float FP = 0.0f; // False Positive (Lỗi loại II - hàng)
        int support = 0;

        // Tính FN (dự đoán sai thành lớp khác) và Support
        for (int j = 0; j < NUM_CLASSES; j++) {
            support += confusion_matrix[i][j]; // Tổng số mẫu thực tế của lớp i
            if (i != j) {
                FN += confusion_matrix[i][j];
            }
        }

        // Tính FP (lớp khác bị dự đoán sai thành lớp i)
        for (int j = 0; j < NUM_CLASSES; j++) {
            if (i != j) {
                FP += confusion_matrix[j][i];
            }
        }
        
        // Tránh chia cho 0
        float precision = (TP + FP) > 0.0f ? TP / (TP + FP) : 0.0f;
        float recall = (TP + FN) > 0.0f ? TP / (TP + FN) : 0.0f;
        float f1_score = (precision + recall) > 0.0f ? 2 * (precision * recall) / (precision + recall) : 0.0f;

        printf("%10s %10.2f %10.2f %10.2f %10d\n", labels[i], precision, recall, f1_score, support);
        
        // Cập nhật tổng cho Macro Avg
        sum_precision += precision;
        sum_recall += recall;
        sum_f1 += f1_score;
        
        // Cập nhật tổng cho Weighted Avg
        float weight = (float)support / total_support;
        weighted_precision_sum += precision * weight;
        weighted_recall_sum += recall * weight;
        weighted_f1_sum += f1_score * weight;
    }
    
    // 1. Tính Accuracy
    float accuracy = total_support > 0 ? correct_predictions / total_support : 0.0f;

    // 2. Tính Macro Avg
    float macro_precision = sum_precision / NUM_CLASSES;
    float macro_recall = sum_recall / NUM_CLASSES;
    float macro_f1 = sum_f1 / NUM_CLASSES;

    // 3. Tính Weighted Avg (Đã tính trong vòng lặp)
    
    printf("\n");
    printf("%10s %10s %10s %10.2f %10d\n", "accuracy", "", "", accuracy, total_support);
    printf("%10s %10.2f %10.2f %10.2f %10d\n", "macro avg", macro_precision, macro_recall, macro_f1, total_support);
    printf("%10s %10.2f %10.2f %10.2f %10d\n", "weighted avg", weighted_precision_sum, weighted_recall_sum, weighted_f1_sum, total_support);
}

// void forward(float arr[INPUT_LEN], int pred) {
//     float input[INPUT_LEN][INPUT_CH];
//     float filtered[INPUT_LEN];
//     int label; // Label vẫn là số nguyên (0, 1, hoặc 2)
//     sosfiltfilt(arr, filtered, INPUT_LEN);
//     preprocess_signal(arr, input, INPUT_LEN);
//     float probs[OUTPUT_UNITS];
//     model_forward(input, probs);

//     /* compute diff_mean for window (mean of channel 1) */
//     float diff_mean = 0.0f;
//     for (int i=0;i<INPUT_LEN;i++) diff_mean += input[i][1];
//     diff_mean /= INPUT_LEN;

//     /* adaptive threshold check */
//     static AdaptiveState ast;
//     adaptive_init(&ast); /* in real streaming scenario, keep ast persistent across windows */
//     float th_pos, th_neg;
//     adaptive_update(&ast, diff_mean, &th_pos, &th_neg);

//     /* decide final label with threshold override */
//     float maxp = probs[0];
//     pred = 0;
//     for (int i=1;i<OUTPUT_UNITS;i++) {
//         if (probs[i] > maxp) { maxp = probs[i]; pred = i; }
//     }

//     float threshold_prob = 0.6f;
//     if (maxp < threshold_prob) {
//         if (diff_mean > th_pos) pred = 2;  /* rising */
//         else if (diff_mean < th_neg) pred = 1; /* falling */
//         else pred = 0;
//     }
// }

/* Example usage: simulate a window, compute diff_mean, pass through model, apply adaptive rule */
int main() {
    /* Example input window: you should replace this with actual windowed data (length 200, 2 channels) */
    FILE *fp = fopen("windowed_labeled_blink.csv", "r");
    if (!fp) {
        printf("Không thể mở file windowed_labeled_blink.csv\n");
        return -1;
    }

    char line[4096];
    int total = 0, correct = 0;
    int confusion_matrix[NUM_CLASSES][NUM_CLASSES] = {{0}};
    // Bỏ qua dòng tiêu đề nếu có
    // fgets(line, sizeof(line), fp); 

    while (fgets(line, sizeof(line), fp)) {
        float arr[INPUT_LEN];
        int label; // Label vẫn là số nguyên (0, 1, hoặc 2)
        char *label_str; // Biến tạm để giữ chuỗi label

        // Xóa ký tự xuống dòng
        line[strcspn(line, "\r\n")] = 0;

        char *token = strtok(line, ",");
        int count = 0;

        // ---- 1. Đọc 200 cột đầu làm input (kênh 0: raw) và tính kênh 1 (diff) ----
        while (token != NULL && count < INPUT_LEN) {
            arr[count] = strtof(token, NULL);
            
            token = strtok(NULL, ",");
            count++;
        }

        if (count != INPUT_LEN) {
             printf("⚠️ Không đủ 200 cột input ở hàng %d. Chỉ đọc được %d cột.\n", total + 1, count);
             continue;
        }

        // ---- 2. Đọc cột cuối là label (chuỗi) ----
        if (token != NULL) {
            label_str = token; // Lưu chuỗi label vào biến tạm
            
            // ---- 3. Ánh xạ chuỗi label sang số nguyên ----
            if (strcmp(label_str, "flat") == 0) {
                label = 0;
            } else if (strcmp(label_str, "falling") == 0) {
                label = 1;
            } else if (strcmp(label_str, "rising") == 0) {
                label = 2;
            } else {
                printf("⚠️ Nhãn không hợp lệ '%s' ở hàng %d\n", label_str, total + 1);
                continue;
            }
        } else {
            printf("⚠️ Thiếu cột label ở hàng %d\n", total + 1);
            continue;
        }
        
        clock_t start = clock();
        /* Forward */
        int pred = 0;
        pred = forward(arr);

        if (total < 3212) { // Chỉ cập nhật nếu mẫu hợp lệ
             confusion_matrix[label][pred]++;
        }

        if (pred == label) correct++;
        total++;
        printf("Sample %d: True label=%d, Predicted=%d\n", total, label, pred);
        clock_t end = clock();
        double elapsed = (double)(end - start) / CLOCKS_PER_SEC;
        printf("Elapsed time: %.6f seconds\n", elapsed);
    }
    printf("Processed %d samples\n", total);
    printf("Accuracy: %.2f%%\n", 100.0 * correct / total);
    print_classification_report(confusion_matrix, total);   
    fclose(fp);
    return 0;
}