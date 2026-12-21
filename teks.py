import re
import numpy as np
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

stemmer = StemmerFactory().create_stemmer()
stopwords = set(StopWordRemoverFactory().get_stop_words())

def bersihkan(teks):
    teks = re.sub(r"http\S+|[@#]\w+|[^a-z\s]", " ", teks.lower())
    return stemmer.stem(" ".join(k for k in teks.split() if k not in stopwords))

# Urutan sama dengan KELAS. 2 benda terakhir khusus untuk test
BENDA = [
 "kardus paket,kotak sepatu,kardus mi instan,karton bergelombang,kotak pizza,dus air mineral,kardus televisi,dus sepatu",
 "sisa nasi,kulit pisang,tulang ayam,cangkang telur,roti basi,ampas kopi,sisa sayur matang,kulit jeruk",
 "botol kaca,toples selai,gelas pecah,botol sirup,botol parfum kaca,pecahan cermin,botol kecap kaca,stoples kaca",
 "kaleng minuman,kaleng sarden,paku berkarat,aluminium foil,tutup botol besi,sendok besi,kaleng susu,kawat tembaga",
 "puntung rokok,popok bekas,masker sekali pakai,sikat gigi,pecahan keramik,baterai mati,spons cuci,pembalut bekas",
 "koran bekas,majalah lama,kertas HVS,buku tulis,amplop surat,brosur iklan,struk belanja,kalender kertas",
 "botol plastik,kantong kresek,sedotan plastik,gelas plastik,bungkus deterjen,ember pecah,galon sekali pakai,wadah margarin",
 "baju robek,celana jeans,kaus kaki,handuk lama,kain perca,sarung usang,gorden bekas,seragam lama",
 "daun kering,ranting pohon,rumput potong,bunga layu,batang tanaman,akar pohon,pelepah daun,dahan patah",
]
POLA = ["saya membuang {}", "ada {} di tempat sampah", "{} ini sudah tidak dipakai",
        "tolong buang {} itu", "kami menemukan {} di jalan", "{} menumpuk di halaman"]

def data(potong):
    pasangan = [(p.format(b), i) for i, s in enumerate(BENDA)
                for b in s.split(",")[potong] for p in POLA]
    return [bersihkan(t) for t, _ in pasangan], np.array([y for _, y in pasangan])