"""Logika inti aplikasi (salinan dari notebook): fitur, encoding, mesin forward chaining + CF.

Jangan mengubah fungsi di sini tanpa mengubah notebook, karena keduanya harus identik
agar hasil aplikasi sama dengan hasil penelitian.
"""
import json
import os

import joblib
import numpy as np
import pandas as pd


def muat_artefak(folder="model"):
    with open(os.path.join(folder, "konfigurasi.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    with open(os.path.join(folder, "aturan.json"), encoding="utf-8") as f:
        aturan = json.load(f)
    nb = joblib.load(os.path.join(folder, "model_nb.pkl"))
    rf = joblib.load(os.path.join(folder, "model_rf.pkl"))
    return cfg, aturan, nb, rf


def overlap_menit(ps, pe, us, ue):
    """Irisan (menit) pemadaman [ps,pe] dan jam sibuk [us,ue] pada jam 24 jam melingkar."""
    if pe <= ps:
        pe += 1440
    if ue <= us:
        ue += 1440
    best = 0.0
    for k in (-1440, 0, 1440):
        best = max(best, min(pe, ue + k) - max(ps, us + k))
    return max(best, 0.0)


def kat_durasi(d):
    return "kurang_2" if d < 2 else "2_3" if d < 3 else "3_4" if d < 4 else "4_atau_lebih"


def kat_jam(menit):
    h = (menit // 60) % 24
    return "dini_hari" if h < 5 else "pagi" if h < 11 else "siang" if h < 15 else "sore" if h < 18 else "malam"


def encode(frame, cfg):
    kolom = []
    for f in cfg["fitur"]:
        peta = {v: i for i, v in enumerate(cfg["kategori"][f])}
        kolom.append(frame[f].map(peta).to_numpy())
    X = np.column_stack(kolom)
    if np.isnan(X.astype(float)).any():
        raise ValueError("Ada nilai kategori tak dikenal.")
    return X.astype(int)


def proba_penuh(model, X):
    p = model.predict_proba(X)
    out = np.zeros((len(X), 3))
    for j, c in enumerate(model.classes_):
        out[:, int(c)] = p[:, j]
    return out


def gabung_cf(a, b):
    """Gabungan dua CF positif yang mendukung kesimpulan yang sama."""
    return a + b * (1 - a)


class MesinAturan:
    """Forward chaining sampai titik tetap. aturan: list of (id, premis, kesimpulan, cf)."""

    def __init__(self, aturan, ambang):
        self.aturan, self.ambang = aturan, ambang

    def inferensi(self, fakta_awal, maks_iter=20):
        fakta = dict(fakta_awal)
        jejak = []
        for _ in range(maks_iter):
            kontribusi, jejak_baru = {}, []
            for rid, premis, maka, cf_a in self.aturan:
                if all(fakta.get(p, 0.0) >= self.ambang for p in premis):
                    cf_p = min(fakta[p] for p in premis)
                    cf_h = cf_a * cf_p
                    kontribusi.setdefault(maka, []).append(cf_h)
                    jejak_baru.append((rid, premis, maka, round(cf_a, 3), round(cf_p, 3), round(cf_h, 3)))
            turunan = {}
            for maka, daftar in kontribusi.items():
                cf = daftar[0]
                for c in daftar[1:]:
                    cf = gabung_cf(cf, c)
                turunan[maka] = cf
            baru = dict(fakta_awal)
            baru.update(turunan)
            jejak = jejak_baru
            if baru.keys() == fakta.keys() and all(abs(baru[k] - fakta[k]) < 1e-9 for k in baru):
                break
            fakta = baru
        rek = sorted(((k, v) for k, v in fakta.items() if k.startswith("rek:")), key=lambda t: -t[1])
        return {"fakta": fakta, "rekomendasi": rek, "jejak": jejak}


def fakta_dari(fitur, proba, cfg):
    f = {f"{k}={fitur[k]}": 1.0 for k in cfg["fitur"]}
    for i, c in enumerate(cfg["label"]):
        if proba[i] >= cfg["ambang_cf"]:
            f[f"prioritas={c}"] = float(proba[i])
    return f
