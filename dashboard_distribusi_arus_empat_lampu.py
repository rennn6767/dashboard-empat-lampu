import streamlit as st
import numpy as np
import pandas as pd

st.set_page_config(page_title="Dashboard Distribusi Arus Empat Lampu", layout="wide")

st.title("Dashboard Distribusi Arus dan Daya pada Empat Lampu")
st.caption("Model ideal: empat lampu 1 Ω tersusun membentuk rangkaian tertutup A–B–C–D–A.")

A = np.array([
    [ 2., -1.,  0., -1.],
    [-1.,  2., -1.,  0.],
    [ 0., -1.,  2., -1.],
    [-1.,  0., -1.,  2.]
])
R = np.ones(4)

st.subheader("1. Masukan arus bersih pada setiap titik")
st.write("Nilai positif berarti arus bersih masuk ke jaringan; nilai negatif berarti arus bersih keluar dari jaringan.")
c1, c2, c3, c4 = st.columns(4)
with c1:
    b1 = st.number_input("Titik A (A)", value=8.0, step=1.0)
with c2:
    b2 = st.number_input("Titik B (A)", value=-5.0, step=1.0)
with c3:
    b3 = st.number_input("Titik C (A)", value=6.0, step=1.0)
with c4:
    b4 = st.number_input("Titik D (A)", value=-9.0, step=1.0)

b = np.array([b1, b2, b3, b4])
sum_b = float(np.sum(b))
rank_A = int(np.linalg.matrix_rank(A))
rank_aug = int(np.linalg.matrix_rank(np.column_stack((A, b))))
consistent = rank_A == rank_aug

st.subheader("2. Matriks sistem")
left, right = st.columns(2)
with left:
    st.write("Matriks koefisien A")
    st.dataframe(pd.DataFrame(A, index=["A","B","C","D"], columns=["A","B","C","D"]), use_container_width=True)
with right:
    st.write("Vektor arus bersih b")
    st.dataframe(pd.DataFrame({"Arus bersih (A)": b}, index=["A","B","C","D"]), use_container_width=True)

m1, m2, m3 = st.columns(3)
m1.metric("Jumlah komponen b", f"{sum_b:.4g} A")
m2.metric("Rank(A)", rank_A)
m3.metric("Rank([A|b])", rank_aug)

if consistent:
    st.success("Sistem konsisten: rank(A) = rank([A|b]).")
else:
    st.warning("Sistem tidak konsisten: rank(A) ≠ rank([A|b]). Solusi berikut adalah solusi kuadrat terkecil.")

# Pseudoinverse gives the minimum-norm solution for the consistent case
# and the minimum-norm least-squares solution for the inconsistent case.
x = np.linalg.pinv(A) @ b
residual = A @ x - b

st.subheader("3. Tegangan titik (solusi norma minimum)")
st.write("Karena matriks singular, tegangan absolut tidak tunggal. Pseudoinvers menghasilkan solusi norma minimum (rata-rata tegangan = 0).")
st.dataframe(pd.DataFrame({"Tegangan (V)": x}, index=["A","B","C","D"]), use_container_width=True)
st.metric("Norma residual ||Ax − b||₂", f"{np.linalg.norm(residual):.6g}")

st.subheader("4. Arus dan daya pada setiap lampu")
# Orientasi acuan: L1 A→B, L2 B→C, L3 C→D, L4 D→A
pairs = [(0,1,"L1","A → B"), (1,2,"L2","B → C"),
         (2,3,"L3","C → D"), (3,0,"L4","D → A")]
rows = []
for i, j, lamp, orientation in pairs:
    current = (x[i] - x[j]) / R[len(rows)]
    power = current**2 * R[len(rows)]
    if current >= 0:
        direction = orientation
    else:
        direction = orientation.split(" → ")[1] + " → " + orientation.split(" → ")[0]
    rows.append({
        "Lampu": lamp,
        "Arah acuan": orientation,
        "Arus bertanda (A)": current,
        "Arah arus aktual": direction,
        "Besar arus (A)": abs(current),
        "Daya (W)": power
    })

df = pd.DataFrame(rows)
st.dataframe(df.round(6), use_container_width=True)
st.metric("Total daya empat lampu", f"{df['Daya (W)'].sum():.6g} W")

st.subheader("5. Informasi matriks")
singular_values = np.linalg.svd(A, compute_uv=False)
s1, s2, s3 = st.columns(3)
s1.metric("Nilai singular", ", ".join(f"{v:.3g}" for v in singular_values))
s2.metric("Jumlah elemen nol", int(np.sum(A == 0)))
s3.metric("Sparsity", f"{100*np.mean(A == 0):.1f}%")

with st.expander("Lihat residual dan pemeriksaan"):
    st.write("Residual Ax − b")
    st.dataframe(pd.DataFrame({"Residual (A)": residual}, index=["A","B","C","D"]))
    st.write("Pemeriksaan: jumlah arus bersih pada semua titik harus nol agar sistem konsisten pada model rangkaian tertutup ini.")

st.caption("Catatan: Semua nilai arus masukan merupakan asumsi untuk pemodelan, bukan hasil pengukuran lapangan.")
