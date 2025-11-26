# extract_cooking_data.py
import csv
import os
import sys

# --- CẤU HÌNH ---
# Đổi tên file CSV của bạn nếu cần
CSV_INPUT_FILE = "13k-recipes.csv"
# Đường dẫn file TXT đầu ra theo cấu trúc dự án của bạn
TXT_OUTPUT_FILE = "data/raw/cooking.txt"

# Kích thước mục tiêu: 8 MB (nằm trong phạm vi 5-10 MB)
TARGET_SIZE_MB = 8
TARGET_SIZE_BYTES = TARGET_SIZE_MB * 1024 * 1024 

# Tên các cột cần trích xuất (Dựa trên ảnh RecipeNLG)
# CHÚ Ý: Đảm bảo tên cột khớp chính xác với tiêu đề trong file CSV của bạn!
COLUMN_NAMES = ['Title', 'Ingredients', 'Instructions']


def extract_and_format_recipes():
    """Đọc file CSV, trích xuất text, định dạng và giới hạn kích thước."""
    
    if not os.path.exists(CSV_INPUT_FILE):
        print(f"LỖI: Không tìm thấy file CSV tại {CSV_INPUT_FILE}")
        print("Vui lòng đảm bảo bạn đã đặt file CSV trong thư mục gốc.")
        return

    # 1. Mở file đầu vào và đầu ra
    try:
        with open(CSV_INPUT_FILE, 'r', encoding='utf-8') as csvfile, \
             open(TXT_OUTPUT_FILE, 'w', encoding='utf-8') as outfile:
            
            reader = csv.reader(csvfile)
            
            # Lấy dòng tiêu đề (Header)
            header = next(reader) 
            
            # 2. Tìm chỉ mục các cột
            try:
                col_indices = [header.index(name) for name in COLUMN_NAMES]
            except ValueError as e:
                print(f"LỖI: Không tìm thấy cột {e} trong file CSV. Hãy kiểm tra lại tên cột.")
                print(f"Các cột có sẵn: {header}")
                return

            recipe_count = 0
            
            # 3. Duyệt qua từng dòng và xử lý
            print(f"Bắt đầu trích xuất... Giới hạn kích thước: {TARGET_SIZE_MB} MB")
            for row in reader:
                
                # Trích xuất dữ liệu từ các chỉ mục đã tìm
                data_points = [row[i].strip() for i in col_indices if i < len(row)]
                
                # Định dạng khối text cho một công thức
                formatted_recipe = (
                    f"TIÊU ĐỀ: {data_points[0]}\n"
                    f"THÀNH PHẦN: {data_points[1]}\n"
                    f"HƯỚNG DẪN: {data_points[2]}\n"
                    f"===\n" # Dải phân cách công thức
                )
                
                outfile.write(formatted_recipe)
                recipe_count += 1
                
                # 4. Kiểm tra giới hạn kích thước
                current_size = outfile.tell()
                if current_size >= TARGET_SIZE_BYTES:
                    print(f"\nĐẠT GIỚI HẠN! Đã xử lý {recipe_count:,} công thức.")
                    print(f"File {TXT_OUTPUT_FILE} đã đạt kích thước {current_size / (1024*1024):.2f} MB.")
                    break
                
                if recipe_count % 5000 == 0:
                    sys.stdout.write(f"\rĐang xử lý: {recipe_count:,} công thức | Kích thước: {current_size / (1024*1024):.2f} MB")
                    sys.stdout.flush()
            
            print("\n--- Hoàn tất trích xuất dữ liệu! ---")
            
    except Exception as e:
        print(f"\nĐã xảy ra lỗi không mong muốn: {e}")

if __name__ == "__main__":
    extract_and_format_recipes()