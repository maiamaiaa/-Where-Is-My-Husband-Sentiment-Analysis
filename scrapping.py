import pandas as pd
from youtube_comment_downloader import YoutubeCommentDownloader
import os


VIDEO_URLS = [
    'https://www.youtube.com/watch?v=jmzAf54Re8A' # gracie abrams
    'https://www.youtube.com/watch?v=DropwjmHtoo', # niki
    'https://www.youtube.com/watch?v=CcS1fsuT10M'  # cup of joe
    'https://youtu.be/E2Rj2gQAyPA?si=-uCWJhJ78TxgAZbP',
    'https://youtu.be/tGv7CUutzqU?si=FtkOHTlewNDEkkyG',
    'https://youtu.be/tt2k8PGm-TI?si=Z8ZgNEGckq_nRItA'
]
LIMIT_PER_VIDEO = 3500  # Target 3500 komen per video
TOTAL_LIMIT = 13000
DATASET_FILENAME = "dataset_youtube_comments.csv"

downloader = YoutubeCommentDownloader()
all_comments_data = []

print("Memulai scraping komentar YouTube...")

for url in VIDEO_URLS:
    print(f"Mengambil komentar dari: {url}")
    try:
        
        comments_generator = downloader.get_comments_from_url(url, sort_by=1)
        
        count = 0
        for comment in comments_generator:
            if comment and 'text' in comment and comment['text']:
                all_comments_data.append(comment['text'])
                count += 1
            
            if count >= LIMIT_PER_VIDEO:
                print(f"Mencapai limit {LIMIT_PER_VIDEO} untuk video ini.")
                break
            
            if len(all_comments_data) >= TOTAL_LIMIT:
                break
        
        print(f"Terkumpul {count} komentar dari video ini.")
        
        if len(all_comments_data) >= TOTAL_LIMIT:
            print(f"Total target {TOTAL_LIMIT} data telah tercapai.")
            break
    
    except Exception as e:
        print(f"Gagal mengambil dari {url}. Error: {e}")

print(f"\nTotal data terkumpul: {len(all_comments_data)}")

df = pd.DataFrame(all_comments_data, columns=['Text'])
df = df.drop_duplicates()

print(f"Data setelah hapus duplikat: {len(df)}")

if os.path.exists(DATASET_FILENAME):
    os.remove(DATASET_FILENAME)
    
df.to_csv(DATASET_FILENAME, index=False, encoding='utf-8')
print(f"Data berhasil disimpan ke: {DATASET_FILENAME}")
print("Scraping Selesai.")