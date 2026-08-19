import json
import os

# Full Professional Song Structure Dataset (Verse, Chorus, Verse, Chorus, Outro)
sample_full_songs = [
    {
        "messages": [
            {
                "role": "system", 
                "content": "You are an award-winning hit songwriter. Write a complete professional song structure including [Verse 1], [Chorus], [Verse 2], [Chorus], and [Outro]."
            },
            {
                "role": "user", 
                "content": "Theme: Rainy night and lost love (Genre: Acoustic Pop)"
            },
            {
                "role": "assistant", 
                "content": """[Verse 1]
Raindrops fall on the quiet street
Cold wind whispers in the summer heat
I look at the empty space beside my bed
Echoes of every word you ever said

[Chorus]
Oh, the storm rolls on through the dark night
Searching for a single ray of light
I call your name in the falling rain
Hoping love will wash away the pain

[Verse 2]
Streetlights flicker in the hazy mist
Remembering the sweet magic of your kiss
Now time moves slow like a distant stream
Chasing after a forgotten dream

[Chorus]
Oh, the storm rolls on through the dark night
Searching for a single ray of light
I call your name in the falling rain
Hoping love will wash away the pain

[Outro]
As the clouds begin to clear
I still feel you near
In the quiet of the dawn
Life keeps moving on"""
            }
        ]
    },
    {
        "messages": [
            {
                "role": "system", 
                "content": "आप एक बेहतरीन पेशेवर बॉलीवुड गीतकार हैं। एक पूरा पेशेवर हिंदी गाना लिखें जिसमें [मुखड़ा], [अंतरा 1], [कोरस/मुखड़ा], [अंतरा 2], और [आखरी भाग/Outro] शामिल हों।"
            },
            {
                "role": "user", 
                "content": "विषय: पहली मोहब्बत और सुहानी शाम (Genre: Romantic Hindi)"
            },
            {
                "role": "assistant", 
                "content": """[मुखड़ा]
चांदनी रातों में बहती हवा
दिल के नगर में नया एक समां
सपनों के पंखों पे उड़े आशियां
तू ही तो है मेरी अपनी जहां

[कोरस]
ओ मेरे हमनवा, ओ मेरे रहगुज़र
तेरी राहों पे ही ठहरी नज़र
जब से मिला है तेरा ये सहारा
रोशन हुआ मेरा हर एक सितारा

[अंतरा 1]
भीगी सड़कों पे तेरा हाथ हो
हर मोड़ पर बस तेरा साथ हो
खामोशियां भी कुछ बोलने लगें
जब हम-तुम संग मुस्कुराने लगें

[कोरस]
ओ मेरे हमनवा, ओ मेरे रहगुज़र
तेरी राहों पे ही ठहरी नज़र
जब से मिला है तेरा ये सहारा
रोशन हुआ मेरा हर एक सितारा

[Outro]
तू ही मेरी दुआ, तू ही मेरी वफ़ा
अब कभी भी न होना जुदा..."""
            }
        ]
    }
]

def generate_full_song_dataset():
    out_dir = os.path.dirname(__file__)
    json_path = os.path.join(out_dir, "lyrics_dataset.json")
    
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(sample_full_songs, f, ensure_ascii=False, indent=2)
        
    print(f"Full Professional Song dataset saved to: {json_path}")

if __name__ == "__main__":
    generate_full_song_dataset()
