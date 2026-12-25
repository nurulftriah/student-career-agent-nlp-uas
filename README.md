# Student Career Guidance Agent

Agent NLP yang membantu mahasiswa IT menentukan arah karier di bidang IT. Mahasiswa cukup memilih skill yang dikuasai dan menceritakan pengalamannya, lalu agent akan memberikan tiga rekomendasi karier yang paling sesuai beserta penjelasan dan saran skill yang perlu dipelajari.

Model: TF-IDF + SVM dengan Gemini untuk membaca cerita dan menjelaskan hasil.

## Dataset

[lang-uk/recruitment-dataset-candidate-profiles-english](https://huggingface.co/datasets/lang-uk/recruitment-dataset-candidate-profiles-english)

Gemini API key disimpan di `.streamlit/secrets.toml` sebagai `GEMINI_API_KEY`.
