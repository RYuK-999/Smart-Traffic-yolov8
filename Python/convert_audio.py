from pydub import AudioSegment

# Load your MP3
mp3_path = "siren.mp3"          # replace with your actual filename
wav_path = "siren_ref.wav"      # output name

print(f"Converting {mp3_path} to {wav_path} ...")
sound = AudioSegment.from_mp3(mp3_path)
sound = sound.set_channels(1)    # mono
sound = sound.set_frame_rate(22050)  # match detector sample rate
sound.export(wav_path, format="wav")
print("Conversion done ✅")
