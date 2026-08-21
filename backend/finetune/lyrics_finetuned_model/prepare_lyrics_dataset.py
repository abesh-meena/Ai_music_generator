import json
import os
import sys
import subprocess
import urllib.request

# Fix Windows console encoding for Unicode/emoji characters
if sys.stdout and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
if sys.stderr and hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

# Automatically install missing dependencies if running locally
def install_dependencies():
    required_packages = ["pandas", "kagglehub"]
    for package in required_packages:
        try:
            __import__(package)
        except ImportError:
            print(f"Installing missing dependency: {package}...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", package])

# Make sure dependencies are installed
install_dependencies()

import pandas as pd
import kagglehub

MAX_SONGS_PER_DATASET = 5000

def generate_full_song_dataset():
    out_dir = os.path.dirname(os.path.abspath(__file__))
    json_path = os.path.join(out_dir, "lyrics_dataset.json")
    
    merged_dataset = []
    print("🚀 Starting local real lyrics dataset downloader & merging pipeline...")
    
    # 1. neisse/scrapped-lyrics-from-6-genres
    try:
        print("[1/5] Downloading neisse/scrapped-lyrics-from-6-genres...")
        path = kagglehub.dataset_download("neisse/scrapped-lyrics-from-6-genres")
        artists_file = os.path.join(path, "artists-data.csv")
        lyrics_file = os.path.join(path, "lyrics-data.csv")
        if os.path.exists(artists_file) and os.path.exists(lyrics_file):
            print("   -> Processing scrapped-lyrics-from-6-genres...")
            artists_df = pd.read_csv(artists_file)
            songs_count = 0
            for chunk in pd.read_csv(lyrics_file, chunksize=5000, on_bad_lines='skip'):
                if 'language' in chunk.columns:
                    chunk = chunk[chunk['language'].astype(str).str.lower() == 'english']
                merged = pd.merge(chunk, artists_df, left_on='ALink', right_on='Link', how='inner')
                for _, row in merged.iterrows():
                    lyrics = str(row.get('Lyric', '')).strip()
                    title = str(row.get('SName', 'Song'))
                    genre = str(row.get('Genre', 'Pop'))
                    if len(lyrics) > 100:
                        merged_dataset.append({
                            "messages": [
                                {"role": "system", "content": f"You are a professional {genre} songwriter. Write a structured song including [Verse 1], [Chorus], [Verse 2], [Chorus], and [Outro]."},
                                {"role": "user", "content": f"Theme: {title} (Genre: {genre}, Language: English)"},
                                {"role": "assistant", "content": lyrics}
                            ]
                        })
                        songs_count += 1
                        if songs_count >= MAX_SONGS_PER_DATASET:
                            break
                if songs_count >= MAX_SONGS_PER_DATASET:
                    break
            print(f"   -> SUCCESS: Loaded {songs_count} songs from scrapped-lyrics-from-6-genres!")
    except Exception as e:
        print(f"   -> Warning loading scrapped-lyrics-from-6-genres: {e}")

    # 2. serkantysz/550k-spotify-songs-audio-lyrics-and-genres
    try:
        print("[2/5] Downloading serkantysz/550k-spotify-songs-audio-lyrics-and-genres...")
        path = kagglehub.dataset_download("serkantysz/550k-spotify-songs-audio-lyrics-and-genres")
        csv_files = [f for f in os.listdir(path) if f.endswith('.csv')]
        if csv_files:
            csv_path = os.path.join(path, csv_files[0])
            print(f"   -> Processing {csv_path}...")
            songs_count = 0
            for chunk in pd.read_csv(csv_path, chunksize=5000, on_bad_lines='skip'):
                chunk = chunk.dropna(subset=['lyrics'])
                for _, row in chunk.iterrows():
                    lyrics = str(row.get('lyrics', '')).strip()
                    title = str(row.get('name', 'Spotify Song'))
                    genre = str(row.get('genre', 'Pop'))
                    if len(lyrics) > 100:
                        merged_dataset.append({
                            "messages": [
                                {"role": "system", "content": f"You are a professional {genre} songwriter. Write a structured song including [Verse 1], [Chorus], [Verse 2], [Chorus], and [Outro]."},
                                {"role": "user", "content": f"Theme: {title} (Genre: {genre}, Language: English)"},
                                {"role": "assistant", "content": lyrics}
                            ]
                        })
                        songs_count += 1
                        if songs_count >= MAX_SONGS_PER_DATASET:
                            break
                if songs_count >= MAX_SONGS_PER_DATASET:
                    break
            print(f"   -> SUCCESS: Loaded {songs_count} songs from 550k-spotify-songs!")
    except Exception as e:
        print(f"   -> Warning loading 550k-spotify-songs: {e}")

    # 3. carlosgdcj/genius-song-lyrics-with-language-information
    try:
        print("[3/5] Downloading carlosgdcj/genius-song-lyrics-with-language-information...")
        path = kagglehub.dataset_download("carlosgdcj/genius-song-lyrics-with-language-information")
        csv_files = [f for f in os.listdir(path) if f.endswith('.csv')]
        if csv_files:
            csv_path = os.path.join(path, csv_files[0])
            print(f"   -> Processing {csv_path} in memory-safe chunks...")
            songs_count = 0
            for chunk in pd.read_csv(csv_path, chunksize=5000, on_bad_lines='skip'):
                if 'language' in chunk.columns:
                    chunk = chunk[chunk['language'].astype(str).str.lower() == 'en']
                chunk = chunk.dropna(subset=['lyrics'])
                for _, row in chunk.iterrows():
                    lyrics = str(row.get('lyrics', '')).strip()
                    title = str(row.get('title', 'Genius Song'))
                    genre = str(row.get('tag', 'Pop'))
                    if len(lyrics) > 100:
                        merged_dataset.append({
                            "messages": [
                                {"role": "system", "content": f"You are a professional {genre} songwriter. Write a structured song including [Verse 1], [Chorus], [Verse 2], [Chorus], and [Outro]."},
                                {"role": "user", "content": f"Theme: {title} (Genre: {genre}, Language: English)"},
                                {"role": "assistant", "content": lyrics}
                            ]
                        })
                        songs_count += 1
                        if songs_count >= MAX_SONGS_PER_DATASET:
                            break
                if songs_count >= MAX_SONGS_PER_DATASET:
                    break
            print(f"   -> SUCCESS: Loaded {songs_count} songs from genius-song-lyrics!")
    except Exception as e:
        print(f"   -> Warning loading genius-song-lyrics: {e}")

    # 4. saurabhshahane/music-dataset-1950-to-2019
    try:
        print("[4/5] Downloading saurabhshahane/music-dataset-1950-to-2019...")
        path = kagglehub.dataset_download("saurabhshahane/music-dataset-1950-to-2019")
        csv_files = [f for f in os.listdir(path) if f.endswith('.csv')]
        if csv_files:
            csv_path = os.path.join(path, csv_files[0])
            print(f"   -> Processing {csv_path}...")
            songs_count = 0
            for chunk in pd.read_csv(csv_path, chunksize=5000, on_bad_lines='skip'):
                chunk = chunk.dropna(subset=['lyrics'])
                for _, row in chunk.iterrows():
                    lyrics = str(row.get('lyrics', '')).strip()
                    title = str(row.get('track_name', 'Classic Song'))
                    genre = str(row.get('genre', 'Pop'))
                    if len(lyrics) > 100:
                        merged_dataset.append({
                            "messages": [
                                {"role": "system", "content": f"You are a professional {genre} songwriter. Write a structured song including [Verse 1], [Chorus], [Verse 2], [Chorus], and [Outro]."},
                                {"role": "user", "content": f"Theme: {title} (Genre: {genre}, Language: English)"},
                                {"role": "assistant", "content": lyrics}
                            ]
                        })
                        songs_count += 1
                        if songs_count >= MAX_SONGS_PER_DATASET:
                            break
                if songs_count >= MAX_SONGS_PER_DATASET:
                    break
            print(f"   -> SUCCESS: Loaded {songs_count} songs from music-dataset-1950-to-2019!")
    except Exception as e:
        print(f"   -> Warning loading music-dataset-1950-to-2019: {e}")

    # 5. devdope/900k-spotify
    try:
        print("[5/5] Downloading devdope/900k-spotify...")
        path = kagglehub.dataset_download("devdope/900k-spotify")
        csv_files = [f for f in os.listdir(path) if f.endswith('.csv')]
        if csv_files:
            csv_path = os.path.join(path, csv_files[0])
            print(f"   -> Processing {csv_path}...")
            songs_count = 0
            for chunk in pd.read_csv(csv_path, chunksize=5000, on_bad_lines='skip'):
                chunk = chunk.dropna(subset=['text'])
                for _, row in chunk.iterrows():
                    lyrics = str(row.get('text', '')).strip()
                    title = str(row.get('song', 'Spotify Track'))
                    genre = str(row.get('Genre', 'Pop'))
                    if len(lyrics) > 100:
                        merged_dataset.append({
                            "messages": [
                                {"role": "system", "content": f"You are a professional {genre} songwriter. Write a structured song including [Verse 1], [Chorus], [Verse 2], [Chorus], and [Outro]."},
                                {"role": "user", "content": f"Theme: {title} (Genre: {genre}, Language: English)"},
                                {"role": "assistant", "content": lyrics}
                            ]
                        })
                        songs_count += 1
                        if songs_count >= MAX_SONGS_PER_DATASET:
                            break
                if songs_count >= MAX_SONGS_PER_DATASET:
                    break
            print(f"   -> SUCCESS: Loaded {songs_count} songs from 900k-spotify!")
    except Exception as e:
        print(f"   -> Warning loading 900k-spotify: {e}")

    # 6. BOLLYWOOD ROMANIZED HINDI (HINGLISH) SONGS (To preserve Hinglish capability)
    try:
        print("[Fallback] Downloading Bollywood Hinglish Songs Archive...")
        hindi_url = "https://raw.githubusercontent.com/hbdeshmukh/bollywood-lyrics/master/lyrics.csv"
        urllib.request.urlretrieve(hindi_url, "bollywood_lyrics.csv")
        bdf = pd.read_csv("bollywood_lyrics.csv", on_bad_lines='skip')
        bcount = 0
        for _, row in bdf.iterrows():
            title = str(row.get('Title', 'Bollywood Song')).strip()
            lyrics = str(row.get('Lyrics', '')).strip()
            
            # Clean and format romanized lyrics
            if len(lyrics) > 100:
                merged_dataset.append({
                    "messages": [
                        {"role": "system", "content": "You are a professional Bollywood songwriter. Write structured song lyrics in Romanized Hindi (Hinglish) including [Verse 1], [Chorus], [Verse 2], [Chorus], and [Outro]."},
                        {"role": "user", "content": f"Theme: {title} (Genre: Bollywood Pop, Language: Hinglish)"},
                        {"role": "assistant", "content": lyrics}
                    ]
                })
                bcount += 1
        print(f"   -> SUCCESS: Loaded {bcount} Bollywood Romanized Hinglish Songs!")
        
        # Clean up temporary file
        if os.path.exists("bollywood_lyrics.csv"):
            os.remove("bollywood_lyrics.csv")
    except Exception as e:
        print(f"   -> Bollywood Dataset warning: {e}")

    # 7. NanoGPT Bollywood Lyrics JSON (GitHub: indian-nlp/bollywood-lyrics-generator-nanoGPT)
    try:
        print("[7/8] Downloading NanoGPT Bollywood Lyrics JSON from GitHub...")
        nanogpt_url = "https://raw.githubusercontent.com/indian-nlp/bollywood-lyrics-generator-nanoGPT/master/data/bollywood/lyrics.json"
        import urllib.request, io
        with urllib.request.urlopen(nanogpt_url, timeout=30) as resp:
            raw_json = json.loads(resp.read().decode('utf-8'))
        # Format is {song_id: "Lyrics of SongName...\n\n<lyrics>", ...}
        ng_count = 0
        for song_id, text in raw_json.items():
            text = str(text).strip()
            # Skip URL attribution lines and strip them
            lines = [l for l in text.split('\n') if 'lyricsmaza.com' not in l.lower() and not l.strip().startswith('[') and not l.strip().endswith('lyrics ]')]
            lyrics = '\n'.join(lines).strip()
            # Extract title from first line if it starts with 'Lyrics of'
            title_line = lines[0].strip() if lines else 'Bollywood Song'
            if title_line.lower().startswith('lyrics of'):
                title = title_line.replace('Lyrics of', '').replace('Song', '').replace('song', '').strip()
                lyrics = '\n'.join(lines[1:]).strip()
            else:
                title = f'Bollywood Song {song_id}'
            if len(lyrics) > 100:
                merged_dataset.append({
                    "messages": [
                        {"role": "system", "content": "You are a professional Bollywood songwriter. Write structured song lyrics in Romanized Hindi (Hinglish) including [Verse 1], [Chorus], [Verse 2], [Chorus], and [Outro]."},
                        {"role": "user", "content": f"Theme: {title} (Genre: Bollywood Pop, Language: Hinglish)"},
                        {"role": "assistant", "content": lyrics}
                    ]
                })
                ng_count += 1
        print(f"   -> SUCCESS: Loaded {ng_count} songs from NanoGPT Bollywood JSON!")
    except Exception as e:
        print(f"   -> Warning loading NanoGPT Bollywood JSON: {e}")

    # 8. Bollywood Songs Dataset 2017-2023 CSV (GitHub: devensinghbhagtani)
    try:
        print("[8/8] Downloading Bollywood Songs Dataset 2017-23 CSV from GitHub...")
        csv_url = "https://raw.githubusercontent.com/devensinghbhagtani/Bollywood-Songs-Dataset/main/Bollywood-Songs-Dataset(2017-23).csv"
        import io
        with urllib.request.urlopen(csv_url, timeout=30) as resp:
            csv_content = resp.read().decode('utf-8')
        bdf2 = pd.read_csv(io.StringIO(csv_content), on_bad_lines='skip')
        bcount2 = 0
        for _, row in bdf2.iterrows():
            title = str(row.get('music_name', 'Bollywood Song')).strip()
            singer = str(row.get('singer', '')).strip()
            lyrics = str(row.get('lyrics', '')).strip()
            if len(lyrics) > 100:
                user_prompt = f"Theme: {title} (Genre: Bollywood Pop, Language: Hinglish)"
                if singer and singer != 'nan':
                    user_prompt = f"Theme: {title} by {singer} (Genre: Bollywood Pop, Language: Hinglish)"
                merged_dataset.append({
                    "messages": [
                        {"role": "system", "content": "You are a professional Bollywood songwriter. Write structured song lyrics in Romanized Hindi (Hinglish) including [Verse 1], [Chorus], [Verse 2], [Chorus], and [Outro]."},
                        {"role": "user", "content": user_prompt},
                        {"role": "assistant", "content": lyrics}
                    ]
                })
                bcount2 += 1
        print(f"   -> SUCCESS: Loaded {bcount2} songs from Bollywood 2017-23 CSV!")
    except Exception as e:
        print(f"   -> Warning loading Bollywood 2017-23 CSV: {e}")

    # Write merged dataset to output path
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(merged_dataset, f, ensure_ascii=False, indent=2)
        
    print(f"🔥 GRAND MASTER SUCCESS! Local dataset compiled and saved to: {json_path}")
    print(f"Total Songs Merged: {len(merged_dataset)}")

if __name__ == "__main__":
    generate_full_song_dataset()
