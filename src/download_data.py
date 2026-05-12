import os
import zipfile
import urllib.request

def download_and_extract():
    # Lấy đường dẫn gốc của project dựa trên vị trí file hiện tại
    # File này dự kiến nằm trong thư mục src/ nên ta lùi lại 1 cấp
    current_dir = os.path.dirname(os.path.abspath(__file__))
    base_dir = os.path.dirname(current_dir)
    
    raw_dir = os.path.join(base_dir, 'data', 'raw')
    os.makedirs(raw_dir, exist_ok=True)
    
    url = "https://archive.ics.uci.edu/static/public/204/pems+sf.zip"
    zip_path = os.path.join(raw_dir, "pems_sf.zip")
    
    print(f"Bắt đầu tải PEMS-SF dataset từ: {url}")
    print(f"Lưu tạm tại: {zip_path}")
    
    # Hàm hiển thị tiến trình tải (progress bar đơn giản)
    def show_progress(block_num, block_size, total_size):
        downloaded = block_num * block_size
        if total_size > 0:
            percent = downloaded * 100 / total_size
            print(f"\rTiến độ tải: {percent:.1f}%", end="")
            
    try:
        urllib.request.urlretrieve(url, zip_path, reporthook=show_progress)
        print("\n✅ Tải file thành công!")
    except Exception as e:
        print(f"\n❌ Lỗi khi tải file: {e}")
        return
        
    print(f"Đang giải nén vào thư mục: {raw_dir} ...")
    try:
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(raw_dir)
        print("✅ Giải nén thành công!")
    except Exception as e:
        print(f"❌ Lỗi khi giải nén: {e}")
        return
        
    # Xóa file zip để tiết kiệm dung lượng
    try:
        os.remove(zip_path)
        print("🗑️ Đã xóa file zip tạm thời.")
    except Exception as e:
        pass

    print("\n🎉 Hoàn thành! Danh sách các file trong thư mục raw:")
    for file in os.listdir(raw_dir):
        print(f" - {file}")

if __name__ == "__main__":
    download_and_extract()
