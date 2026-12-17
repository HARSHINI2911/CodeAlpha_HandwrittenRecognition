import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from streamlit_drawable_canvas import st_canvas
from numpy.lib.stride_tricks import sliding_window_view

st.set_page_config(page_title="InkSense", page_icon="✏️", layout="centered")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fredoka:wght@500;700&family=Poppins:wght@400;600;700&display=swap');
html, body, p, label, .stMarkdown { font-family: 'Poppins', sans-serif; }
.stApp { background: linear-gradient(135deg, #FFFFFF 0%, #FDF2F8 45%, #EEF2FF 100%); }
h1 { font-family: 'Fredoka', sans-serif !important; font-size: 3.2rem !important; font-weight: 700 !important;
     background: linear-gradient(90deg, #7C3AED, #EC4899, #F59E0B);
     -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
.sub { color: #6B7280; font-weight: 600; margin-top: -0.6rem; font-size: 1.05rem; }
.result { background: white; border-radius: 24px; padding: 1.2rem; text-align: center;
          box-shadow: 0 8px 30px rgba(124,58,237,0.18); }
.digit { font-family: 'Fredoka', sans-serif; font-size: 6.5rem; font-weight: 700; line-height: 1.1;
         background: linear-gradient(135deg, #7C3AED, #EC4899);
         -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
.conf { font-weight: 700; color: #10B981; font-size: 1.15rem; }
.hint { font-family: 'Fredoka', sans-serif; font-size: 1.4rem; color: #9CA3AF; text-align: center; padding: 2rem 0; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_weights():
    z = np.load("inksense_weights.npz")
    return [z["arr_%d" % i] for i in range(8)]


W = load_weights()


def conv(x, k, b):
    win = sliding_window_view(x, (3, 3), axis=(0, 1))
    return np.maximum(np.einsum("ijcxy,xycf->ijf", win, k) + b, 0)


def pool(x):
    h, w, c = x.shape
    h2, w2 = h // 2, w // 2
    return x[:h2 * 2, :w2 * 2].reshape(h2, 2, w2, 2, c).max(axis=(1, 3))


def predict(img28):
    x = img28.reshape(28, 28, 1)
    x = pool(conv(x, W[0], W[1]))
    x = pool(conv(x, W[2], W[3]))
    x = x.reshape(-1)
    x = np.maximum(x @ W[4] + W[5], 0)
    z = x @ W[6] + W[7]
    e = np.exp(z - z.max())
    return e / e.sum()


def preprocess(rgba):
    g = 255 - np.array(Image.fromarray(rgba.astype("uint8")).convert("L"))
    ys, xs = np.where(g > 40)
    if len(ys) < 20:
        return None
    g = g[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = g.shape
    s = 20.0 / max(h, w)
    g = np.array(Image.fromarray(g).resize((max(1, int(round(w * s))), max(1, int(round(h * s)))), Image.LANCZOS))
    out = np.zeros((28, 28), dtype="float32")
    h, w = g.shape
    t, l = (28 - h) // 2, (28 - w) // 2
    out[t:t + h, l:l + w] = g
    return out / 255.0


st.title("✏️ InkSense")
st.markdown('<p class="sub">Draw a digit from 0 to 9 and watch the CNN guess it live.</p>', unsafe_allow_html=True)

left, right = st.columns([1.1, 1])
with left:
    canvas = st_canvas(fill_color="#FFFFFF", stroke_width=18, stroke_color="#000000",
                       background_color="#FFFFFF", height=280, width=280,
                       drawing_mode="freedraw", key="canvas", update_streamlit=True)
    st.caption("Tip: draw big and centered. Use the bin icon under the box to clear.")

with right:
    img = preprocess(canvas.image_data) if canvas.image_data is not None else None
    if img is None:
        st.markdown('<div class="hint">Draw something on the canvas ✨</div>', unsafe_allow_html=True)
    else:
        probs = predict(img)
        d = int(probs.argmax())
        st.markdown(
            '<div class="result"><div class="digit">%d</div><div class="conf">%.1f%% sure</div></div>'
            % (d, probs[d] * 100), unsafe_allow_html=True)
        st.bar_chart(pd.DataFrame({"Probability": probs}, index=[str(i) for i in range(10)]), color="#EC4899")

st.caption("Built with a CNN (98.9% test accuracy on MNIST). Made for the CodeAlpha ML Internship.")
