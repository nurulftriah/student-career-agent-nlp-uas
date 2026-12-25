"""Student Career Guidance Agent - jalankan dengan: streamlit run app.py"""
import html
import os
import time
from pathlib import Path

import joblib
import numpy as np
import streamlit as st

from preproc import process

MODEL_PATH = Path(__file__).parent / "models" / "tfidf_svm.joblib"
MODEL_GEMINI = "gemini-3.8-flash"

# Teks skill dalam bahasa Inggris karena model dilatih dengan data bahasa Inggris
SKILLS = {
    "Pemrograman": ["Python", "Java", "C++", "C#", "PHP", "Golang", "Ruby"],
    "Web": ["HTML", "CSS", "JavaScript", "React", "Vue", "Node.js", "Laravel"],
    "Mobile": ["Android", "iOS", "Kotlin", "Swift", "Flutter", "React Native"],
    "Data & AI": ["SQL", "Excel", "Power BI", "Tableau", "Pandas", "Machine Learning",
                  "Deep Learning", "Statistics", "ETL", "Spark"],
    "DevOps & Jaringan": ["Linux", "Docker", "Kubernetes", "AWS", "CI/CD", "Networking"],
    "Desain": ["Figma", "Wireframing", "Prototyping", "User Research", "Photoshop"],
    "QA & Analisis": ["Manual Testing", "Selenium", "Test Cases", "Bug Reporting",
                      "Requirements Gathering", "UML", "Jira"],
    "Keamanan": ["Penetration Testing", "Network Security", "Vulnerability Assessment", "SIEM"],
}

GAYA = """
<style>
.block-container {max-width: 960px; padding-top: 3rem;}
.hero {background: linear-gradient(135deg, #05060B 20%, #101E5C 70%, #2038B8);
       border: 1px solid #2F47C9; box-shadow: 0 0 32px rgba(79,107,255,.28);
       padding: 2.5rem; border-radius: 18px; margin-bottom: 1.5rem;}
.hero h1 {color: #FFFFFF; font-size: 2.2rem; margin: 0 0 .5rem; padding: 0;}
.hero p {color: #C9D2FF; margin: 0; max-width: 38rem;}
.utama {background: linear-gradient(135deg, #1D2FA8, #4F6BFF); padding: 1.75rem 2rem;
        border-radius: 18px; box-shadow: 0 8px 30px rgba(79,107,255,.35); margin-bottom: 1rem;}
.utama h2 {color: #FFFFFF; font-size: 2rem; margin: .25rem 0 .75rem; padding: 0;}
.utama p {color: #E3E8FF; margin: 0;}
.label {display: inline-block; padding: .2rem .75rem; margin: 0 .35rem .35rem 0; border-radius: 999px;
        border: 1px solid #5F78E8; background: #17214A; color: #E8ECF8; font-size: .85rem;}
/* latar gradasi dengan cahaya diagonal */
[data-testid="stApp"] {
  background:
    linear-gradient(115deg, transparent 8%, rgba(46,76,190,.28) 24%, transparent 40%,
                    rgba(56,100,220,.20) 58%, transparent 74%),
    linear-gradient(160deg, #04051A 0%, #0A1150 48%, #060833 100%);
  background-attachment: fixed;
}
[data-testid="stHeader"] {background: transparent;}
.hero {text-align: center; padding: 3rem 2rem;
       background: linear-gradient(120deg, rgba(10,17,80,.85), rgba(35,62,165,.65), rgba(10,17,80,.85));
       border-color: rgba(120,150,255,.35);}
.hero h1 {font-size: 2.6rem;}
.hero p {margin: 0 auto;}
[data-testid="stForm"], [data-testid="stExpander"] details {
  background: rgba(10,16,62,.62); border: 1px solid rgba(120,150,255,.25); border-radius: 18px;
}
.utama {background: linear-gradient(120deg, #1B2C99, #3D63F0 60%, #00A6D6);}
[data-testid="stBaseButton-primaryFormSubmit"] {
  background: linear-gradient(90deg, #00A6D6, #2F49E0); border: none; color: #FFFFFF;
  padding: .75rem; box-shadow: 0 6px 24px rgba(0,166,214,.35);
}
[data-testid="stBaseButton-primaryFormSubmit"]:hover {filter: brightness(1.15);}
[data-testid="stBaseButton-pillsActive"] {
  background: linear-gradient(90deg, #2F49E0, #0090C8); color: #FFFFFF; border-color: #6FA8FF;
  box-shadow: 0 0 12px rgba(79,140,255,.55);
}
/* pemisah: latar gelap, kotak abu solid */
[data-testid="stApp"] {
  background:
    linear-gradient(115deg, transparent 15%, rgba(47,73,224,.14) 30%, transparent 48%),
    linear-gradient(180deg, #070A24 0%, #05060F 55%);
  background-attachment: fixed;
}
[data-testid="stForm"], [data-testid="stExpander"] details {
  background: #151925; border: 1px solid #343C55; border-radius: 18px;
  box-shadow: 0 16px 40px rgba(0,0,0,.55);
}
[data-testid="stForm"] {padding: 2rem;}
[data-testid="stForm"] textarea {background: #0B0E17;}
[data-testid="stBaseButton-pills"] {background: #20263A; border: 1px solid #3A4360;}
/* dua kotak terpisah */
[data-testid="stForm"] {background: transparent; border: none; box-shadow: none; padding: 0;}
.st-key-kotak_skill, .st-key-kotak_cerita {
  background: #151925; border: 1px solid #343C55; border-radius: 18px; padding: 1.75rem;
  box-shadow: 0 16px 40px rgba(0,0,0,.55); margin-bottom: .75rem;
}
/* banner dan tombol lebih gelap */
.hero {background: linear-gradient(120deg, #060A26, #132263 50%, #060A26);
       border-color: #283566; box-shadow: 0 0 24px rgba(47,73,224,.18);}
[data-testid="stBaseButton-primaryFormSubmit"] {
  background: linear-gradient(90deg, #0A5578, #1C2B8C); box-shadow: 0 6px 18px rgba(0,0,0,.45);
}
/* warna bagian hasil */
.utama {background: linear-gradient(120deg, #14205C, #1F338A); border: 1px solid #6F8CFF; box-shadow: none;}
.st-key-pilihan_0, .st-key-pilihan_1 {
  background: #151925; border: 1px solid #4F6BFF;
  box-shadow: 0 0 12px rgba(79,107,255,.28);
}
.st-key-kotak_saran {
  background: #101320; border: 1px solid #343C55; border-top: 4px solid #4F6BFF;
  padding: 1.5rem; box-shadow: 0 10px 24px rgba(0,0,0,.45);
}
</style>
"""


def label(kata):
    if not kata:
        return '<span class="label">tidak ada</span>'
    return "".join(f'<span class="label">{html.escape(k)}</span>' for k in kata)


@st.cache_resource
def muat_model():
    model = joblib.load(MODEL_PATH)
    return model[0], model[-1]


def rekomendasikan(teks, vec, svm, batas, min_kata=3):
    """Sama dengan fungsi recommend() di notebook."""
    names = vec.get_feature_names_out()
    X = vec.transform([" ".join(process(teks))])
    x = X.toarray()[0]
    dikenal = [names[j] for j in x.nonzero()[0] if " " not in names[j]]
    if len(dikenal) < min_kata:
        return dikenal, []
    s = svm.decision_function(X)[0]
    if s.max() < batas:
        return dikenal, []
    hasil = []
    for i in np.argsort(s)[::-1][:3]:
        kontribusi = x * svm.coef_[i]
        alasan = [str(names[j]) for j in np.argsort(kontribusi)[::-1][:5] if kontribusi[j] > 0]
        hasil.append((str(svm.classes_[i]), float(s[i]), alasan))
    return dikenal, hasil


def ambil_api_key():
    try:
        return st.secrets["GEMINI_API_KEY"]
    except Exception:
        return os.getenv("GEMINI_API_KEY", "")


def tanya_gemini(key, prompt, coba=3):
    """Mengembalikan None jika Gemini gagal, supaya aplikasi tetap jalan."""
    if not key:
        return None
    try:
        from google import genai
        client = genai.Client(api_key=key)
    except Exception as e:
        print(f"Gemini tidak bisa dipakai: {e}")
        return None
    for n in range(coba):
        try:
            return (client.models.generate_content(model=MODEL_GEMINI, contents=prompt).text or "").strip() or None
        except Exception as e:
            if n < coba - 1 and ("503" in str(e) or "429" in str(e)):
                time.sleep(5 * (n + 1))
                continue
            print(f"Gemini tidak bisa dipakai: {e}")  # detail hanya tampil di terminal
            return None


def jalankan_agent(dipilih, cerita, key, vec, svm):
    out = {"hasil": [], "catatan": []}
    dari_cerita, gemini_ok = "", False
    with st.spinner("Sedang menganalisis profilmu..."):
        if cerita:
            ekstrak = tanya_gemini(key, (
                "Extract the IT skills, tools and experience stated in the text below and write them in English, "
                "comma separated. Do not add anything that is not stated. Output only the list. "
                "If the text states no IT skill, tool or IT-related activity, output only NONE.\n\n" + cerita))
            if ekstrak is None:
                dari_cerita = cerita
                out["catatan"].append("Layanan AI sedang tidak tersedia, jadi ceritamu belum terbaca penuh. "
                                      "Coba lagi sebentar lagi.")
            elif ekstrak.strip(" .").upper() == "NONE":
                out["catatan"].append("Tidak ada skill IT yang terbaca dari ceritamu.")
            else:
                dari_cerita, gemini_ok = ekstrak, True

        gabungan = ", ".join(dipilih + ([dari_cerita] if dari_cerita else []))
        if not gabungan:
            return out

        # Tanpa skill tercentang atau hasil ekstraksi, batas skor 0 menyaring teks non-IT
        batas = -np.inf if (dipilih or gemini_ok) else 0.0
        out["dikenal"], out["hasil"] = rekomendasikan(gabungan, vec, svm, batas)

        if out["hasil"]:
            ringkas = "\n".join(f"{i}. {c} (kata pendukung: {', '.join(a) or 'tidak ada'})"
                                for i, (c, _, a) in enumerate(out["hasil"], 1))
            out["penjelasan"] = tanya_gemini(key, (
                "Kamu penasihat karier mahasiswa IT. Jawab dalam bahasa Indonesia, singkat. "
                "Urutan karier sudah ditentukan model, jangan diubah. Jelaskan alasan berdasarkan skill mahasiswa, "
                "skill yang perlu dipelajari, dan jujur jika suatu karier tidak punya kata pendukung.\n\n"
                f"Skill mahasiswa: {gabungan}\nHasil model:\n{ringkas}"))
    return out


def tampilkan(out):
    for c in out["catatan"]:
        st.info(c)
    if not out["hasil"]:
        st.warning("Belum cukup informasi. Pilih minimal 3 skill atau ceritakan proyek IT-mu dengan lebih rinci.")
        return

    st.subheader("Rekomendasi untukmu")
    hasil = out["hasil"]
    if hasil[0][1] < 0 or hasil[0][1] - hasil[1][1] < 0.15:
        st.info("Ini saran awal. Profilmu masih bisa mengarah ke beberapa bidang.")

    karier, _, alasan = hasil[0]
    st.markdown(
        f'<div class="utama"><p>Paling sesuai</p><h2>{karier}</h2>'
        f'<p>Kata pendukung</p>{label(alasan)}</div>',
        unsafe_allow_html=True)

    st.write("Pilihan lain yang bisa kamu pertimbangkan")
    for n, (kolom, (karier, _, alasan)) in enumerate(zip(st.columns(2), hasil[1:])):
        with kolom.container(border=True, key=f"pilihan_{n}"):
            st.markdown(f"**{karier}**")
            st.markdown(label(alasan), unsafe_allow_html=True)

    if out.get("penjelasan"):
        st.subheader("Saran dan langkah belajar")
        with st.container(border=True, key="kotak_saran"):
            st.markdown(out["penjelasan"])
    else:
        st.caption("Penjelasan AI belum tersedia. Coba lagi beberapa saat lagi.")

    with st.expander("Bagaimana rekomendasi ini dibuat?"):
        st.markdown(
            "1. Skill yang kamu pilih digabung dengan ceritamu.\n"
            "2. TF-IDF memberi bobot pada kata-kata yang khas.\n"
            "3. Model SVM mencocokkannya dengan pola tiap karier dan memilih 3 teratas.\n"
            "4. Jika tersedia, Gemini membaca ceritamu dan menjelaskan hasilnya.")
        st.write("**Kata yang dikenali:**", ", ".join(out["dikenal"]))


def main():
    st.set_page_config(page_title="Career Guidance Agent", page_icon="🎓")
    st.markdown(GAYA, unsafe_allow_html=True)
    st.markdown(
        '<div class="hero"><h1>Temukan arah karier IT-mu</h1>'
        '<p>Pilih skill yang kamu kuasai dan ceritakan pengalamanmu. '
        'Kamu akan mendapat tiga pilihan karier untuk dipertimbangkan.</p></div>',
        unsafe_allow_html=True)

    if not MODEL_PATH.exists():
        st.error("File model belum ada. Letakkan tfidf_svm.joblib di folder models/.")
        st.stop()
    vec, svm = muat_model()

    key = ambil_api_key()
    if not key:
        key = st.sidebar.text_input("Gemini API key", type="password")

    with st.form("profil"):
        with st.container(key="kotak_skill"):
            st.subheader("1. Pilih skill")
            dipilih = []
            for grup, daftar in SKILLS.items():
                dipilih += st.pills(grup, daftar, selection_mode="multi")
        with st.container(key="kotak_cerita"):
            st.subheader("2. Ceritakan pengalamanmu")
            cerita = st.text_area(
                "Proyek, tugas kuliah, organisasi, atau hal yang kamu sukai", height=150,
                placeholder="Contoh: Saya pernah membuat website toko online untuk paman saya "
                            "dan paling lama mengatur tampilannya di HP.")
        kirim = st.form_submit_button("Dapatkan rekomendasi", type="primary", use_container_width=True)

    if kirim:
        st.session_state.pop("out", None)
        if not dipilih and not cerita.strip():
            st.warning("Pilih skill atau isi cerita terlebih dahulu.")
        else:
            st.session_state["out"] = jalankan_agent(dipilih, cerita.strip(), key, vec, svm)
    if "out" in st.session_state:
        tampilkan(st.session_state["out"])


main()