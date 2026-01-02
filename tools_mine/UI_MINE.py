import os
import pandas as pd
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import threading
from pathlib import Path
import shutil
from tools_mine.ImageClassifier import ImageClassifier


class ImageClassifierGUI:
    def __init__(self, root, classifier, label_csv):
        self.root = root
        self.classifier = classifier
        self.label_csv = label_csv

        self.root.title("图像分类器")
        self.root.geometry("800x500")

        # 创建选择图片目录的按钮
        self.select_folder_button = tk.Button(self.root, text="选择待分类图片文件夹", command=self.select_folder)
        self.select_folder_button.pack(pady=10)

        # 显示选择的文件夹路径
        self.folder_label = tk.Label(self.root, text="未选择文件夹")
        self.folder_label.pack(pady=5)

        # 创建选择输出目录的按钮
        self.select_output_button = tk.Button(self.root, text="选择输出文件夹", command=self.select_output_folder)
        self.select_output_button.pack(pady=10)

        # 显示选择的输出文件夹路径
        self.output_folder_label = tk.Label(self.root, text="未选择输出文件夹")
        self.output_folder_label.pack(pady=5)

        # 相似度阈值滑动条
        self.threshold_label = tk.Label(self.root, text="相似度阈值:")
        self.threshold_label.pack(pady=5)
        self.threshold_slider = tk.Scale(self.root, from_=0.0, to=1.0, resolution=0.01, orient=tk.HORIZONTAL)
        self.threshold_slider.set(0.70)  # 默认值为0.65
        self.threshold_slider.pack(pady=5)

        # 创建进度条
        self.progress = ttk.Progressbar(self.root, orient="horizontal", length=300, mode="determinate")
        self.progress.pack(pady=10)
        self.progress_label = tk.Label(self.root, text="分类进度: 0%")
        self.progress_label.pack(pady=5)

        # 创建开始分类的按钮
        self.classify_button = tk.Button(self.root, text="开始分类", command=self.start_classification)
        self.classify_button.pack(pady=10)

        self.folder_path = None
        self.output_folder_path = None
        self.total_images = 0
        self.processed_images = 0
        self.predictions = []  # 用来保存分类的结果

    def select_folder(self):
        """选择待分类图片的文件夹"""
        folder = filedialog.askdirectory()
        if folder:
            self.folder_path = Path(folder)
            self.folder_label.config(text=f"待分类文件夹: {self.folder_path}")
        else:
            self.folder_label.config(text="未选择文件夹")

    def select_output_folder(self):
        """选择分类后的输出文件夹"""
        folder = filedialog.askdirectory()
        if folder:
            self.output_folder_path = Path(folder)
            self.output_folder_label.config(text=f"输出文件夹: {self.output_folder_path}")
        else:
            self.output_folder_label.config(text="未选择输出文件夹")

    def start_classification(self):
        """开始分类图片，使用线程防止UI卡住"""
        if not self.folder_path or not self.output_folder_path:
            messagebox.showerror("错误", "请先选择图片文件夹和输出文件夹")
            return

        # 获取相似度阈值
        self.similarity_threshold = self.threshold_slider.get()

        # 计算文件夹中所有图片的总数（包括子文件夹中的图片）
        supported_formats = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')
        self.total_images = len([p for p in self.folder_path.rglob('*') if p.suffix.lower() in supported_formats])

        if self.total_images == 0:
            messagebox.showerror("错误", "文件夹中没有找到图片")
            return

        # 创建线程执行分类任务
        classify_thread = threading.Thread(target=self.classify_images)
        classify_thread.daemon = True  # 设置为后台线程，程序关闭时自动结束
        classify_thread.start()

    def classify_images(self):
        """分类图片的逻辑，调用之前的 ImageClassifier，更新进度条"""
        try:
            # 支持的图片格式
            supported_formats = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')

            # 遍历所有子文件夹中的图片
            for img_path in self.folder_path.rglob('*'):
                if img_path.is_file() and img_path.suffix.lower() in supported_formats:
                    best_class, similarity = self.classifier.classify_image(str(img_path))

                    # 检查相似度是否满足阈值
                    if similarity >= self.similarity_threshold:
                        class_output_dir = self.output_folder_path / best_class
                    else:
                        class_output_dir = self.output_folder_path / "unclassified"

                    class_output_dir.mkdir(parents=True, exist_ok=True)
                    output_image_path = class_output_dir / img_path.name
                    shutil.copy(img_path, output_image_path)

                    # 保存分类结果
                    self.predictions.append({"Image_Path": str(img_path), "Predicted_Label": best_class})

                    # 更新进度条
                    self.processed_images += 1
                    self.update_progress()

            self.calculate_accuracy()  # 分类完成后计算准确率
            messagebox.showinfo("完成", "图片分类完成！")

        except Exception as e:
            messagebox.showerror("错误", f"分类过程中出现错误: {e}")

    def update_progress(self):
        """更新进度条"""
        progress_percentage = (self.processed_images / self.total_images) * 100
        self.progress["value"] = progress_percentage
        self.progress_label.config(text=f"分类进度: {int(progress_percentage)}%")

        # 只在特定时间点刷新UI，减少频繁刷新
        if self.processed_images % 10 == 0:
            self.root.update_idletasks()

    def calculate_accuracy(self):
        """计算分类准确率并输出结果到Excel表格"""
        try:
            # 读取真实标签数据
            true_labels_df = pd.read_csv(self.label_csv)

            # 转换为DataFrame
            predictions_df = pd.DataFrame(self.predictions)

            # 合并真实标签和预测标签，按图片路径进行匹配
            result_df = pd.merge(true_labels_df, predictions_df, on="Image_Path")

            # 确保两列都为字符串类型，以进行正确的比较
            result_df['True_Label'] = result_df['True_Label'].astype(str)
            result_df['Predicted_Label'] = result_df['Predicted_Label'].astype(str)

            # 计算总体准确率
            overall_accuracy = (result_df['True_Label'] == result_df['Predicted_Label']).mean()

            # 统计每个类别的正确分类和错误分类
            categories = result_df['True_Label'].unique()
            summary_data = []

            for category in categories:
                # 计算该类别的总数量（即原始标签为该类别的图片总数）
                total_count = len(result_df[result_df['True_Label'] == category])
                # 计算正确分类的数量
                correct_count = len(result_df[(result_df['True_Label'] == category) &
                                              (result_df['Predicted_Label'] == category)])
                # 计算分类正确率
                correct_rate = correct_count / total_count if total_count > 0 else 0

                # 计算分类错误率
                wrong_classified_count = total_count - correct_count
                error_rate = wrong_classified_count / total_count if total_count > 0 else 0

                # 计算从其他类别错误分配到当前类别的数量
                from_other_categories_count = len(result_df[(result_df['True_Label'] != category) &
                                                            (result_df['Predicted_Label'] == category)])
                # 获取错误分到此类的图片原始类别并统计数量
                wrong_images = result_df[(result_df['True_Label'] != category) &
                                         (result_df['Predicted_Label'] == category)]
                original_categories_counts = wrong_images['True_Label'].value_counts()

                # 计算未被正确分配到当前类别的图片数量（属于该类别但未被正确分类）
                not_correctly_assigned_count = len(result_df[(result_df['True_Label'] == category) &
                                                             (result_df['Predicted_Label'] != category)])

                # 生成 "类别 × 数量" 的形式
                original_categories = ", ".join(
                    [f"{cat} × {count}" for cat, count in original_categories_counts.items()])

                # 计算总错误分配数量
                total_wrongly_assigned = from_other_categories_count + not_correctly_assigned_count
                wrongly_assigned_rate = total_wrongly_assigned / total_count if total_count > 0 else 0

                summary_data.append({
                    "Category": category,
                    "Total_Count": total_count,
                    "Correctly_Classified": correct_count,
                    "Classification_Accuracy": correct_rate,
                    "Classification_Error_Rate": error_rate,
                    "Not_Correctly_Assigned_Count": not_correctly_assigned_count,
                    "From_Other_Categories_Count": from_other_categories_count,
                    "Wrongly_Assigned_Count": total_wrongly_assigned,
                    "Wrongly_Assigned_Rate": wrongly_assigned_rate,
                    "Original_Categories": original_categories  # 合并为字符串以显示
                })

            # 转换为DataFrame
            summary_df = pd.DataFrame(summary_data)

            # 确保文件路径正确和唯一
            output_excel = os.path.abspath("classification_summary.xlsx")
            with pd.ExcelWriter(output_excel) as writer:
                result_df.to_excel(writer, sheet_name="Detailed_Results", index=False)
                summary_df.to_excel(writer, sheet_name="Summary", index=False)

            messagebox.showinfo("分类结果", f"总体分类准确率: {overall_accuracy:.2%}\n结果已保存到 {output_excel}")

        except PermissionError as e:
            messagebox.showerror("错误", f"文件写入时发生权限错误: {e}\n请检查目标文件是否已打开或路径权限。")
            print(f"文件写入时发生权限错误: {e}")
        except Exception as e:
            messagebox.showerror("错误", f"计算准确率时出错: {e}")
            print(f"计算准确率时出错: {e}")


# 主程序入口
if __name__ == "__main__":
    # 假设你已经定义好了 ImageClassifier 类
    class_dir = Path(r"E:\images_test\DHW")  # 分类样例图片目录
    classifier = ImageClassifier(str(class_dir))  # 初始化分类器

    # 选择CSV文件路径
    label_csv = r"C:\Users\Administrator\Desktop\anomalib-1.1.1\anomalib-1.1.1\tools_mine\image_labels.csv"

    # 创建 Tkinter 主窗口
    root = tk.Tk() 
    app = ImageClassifierGUI(root, classifier, label_csv)

    # 进入 Tkinter 主循环
    root.mainloop()
