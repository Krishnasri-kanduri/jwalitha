"""EEG Visual-Perception Decoder — live demo dashboard (v3, heavy 3D visuals).

Run with:  streamlit run dashboard.py
"""
import glob
import json
import os

import numpy as np
import plotly.graph_objects as go
import streamlit as st

import model as M
import nanograd as ng

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

WEIGHTS_PATH = os.path.join(BASE_DIR, 'model_weights.npz')
META_PATH = os.path.join(BASE_DIR, 'model_meta.json')
DEMO_DIR = os.path.join(BASE_DIR, 'demo_samples')
CLASS_ICONS = {
    'human_body': '\U0001F9CD', 'human_face': '\U0001F642',
    'animal_body': '\U0001F43E', 'animal_face': '\U0001F436',
    'fruit_vegetable': '\U0001F34E', 'inanimate_object': '\U0001FA91',
}
ACCENT = '#5B8DEF'
ACCENT2 = '#8B6FF0'
TOWER_COLORS = ['#5B8DEF', '#8B6FF0', '#F472B6', '#34D399', '#FBBF24', '#F87171']

st.set_page_config(page_title='EEG Visual Perception Decoder', layout='wide', page_icon='\U0001F9E0')

st.markdown(f"""
<style>
.stApp {{ background: radial-gradient(1200px 600px at 10% -10%, #eef3ff 0%, #ffffff 45%); }}
.hero {{
  background: linear-gradient(120deg, {ACCENT} 0%, {ACCENT2} 100%);
  padding: 28px 32px; border-radius: 18px; color: white; margin-bottom: 22px;
  box-shadow: 0 14px 34px rgba(91,141,239,0.32);
  transform-style: preserve-3d; perspective: 900px;
}}
.hero h1 {{ margin: 0; font-size: 2.1rem; }}
.hero h1 .spin {{ display: inline-block; animation: spin3d 5s linear infinite; }}
@keyframes spin3d {{
  0% {{ transform: rotateY(0deg); }} 100% {{ transform: rotateY(360deg); }}
}}
.hero p {{ margin: 8px 0 0 0; opacity: 0.92; font-size: 1.02rem; }}
.metric-card {{
  background: white; border-radius: 14px; padding: 16px 18px; margin-bottom: 12px;
  box-shadow: 0 4px 14px rgba(20,20,50,0.06); border: 1px solid #eef0f7;
  transition: transform 0.25s ease, box-shadow 0.25s ease;
}}
.metric-card:hover {{
  transform: perspective(700px) rotateX(4deg) rotateY(-4deg) translateY(-2px);
  box-shadow: 0 16px 30px rgba(91,141,239,0.22);
}}
.metric-card .label {{ font-size: 0.82rem; color: #6b7280; text-transform: uppercase; letter-spacing: 0.04em; }}
.metric-card .value {{ font-size: 1.9rem; font-weight: 700; color: #1f2937; }}
.pred-banner {{
  background: linear-gradient(120deg, #10b981 0%, #34d399 100%);
  color: white; border-radius: 16px; padding: 22px 26px; text-align: center;
  box-shadow: 0 14px 30px rgba(16,185,129,0.30);
  transition: transform 0.25s ease;
}}
.pred-banner:hover {{ transform: perspective(700px) rotateX(3deg) scale(1.015); }}
.pred-banner.wrong {{
  background: linear-gradient(120deg, #f59e0b 0%, #fbbf24 100%);
  box-shadow: 0 14px 30px rgba(245,158,11,0.30);
}}
.pred-banner .icon {{ font-size: 3.2rem; filter: drop-shadow(0 6px 10px rgba(0,0,0,0.15)); }}
.pred-banner .name {{ font-size: 1.6rem; font-weight: 700; margin-top: 4px; }}
.pred-banner .conf {{ font-size: 1rem; opacity: 0.95; margin-top: 2px; }}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    net = M.CNNTransformer.load_weights(WEIGHTS_PATH)
    net.training = False
    with open(META_PATH) as f:
        meta = json.load(f)
    return net, meta


@st.cache_data
def hemisphere_positions(n, seed=0):
    """Deterministic, evenly-spread points on an upper hemisphere (golden-angle
    spiral). Not real electrode coordinates (the dataset doesn't ship 3D montage
    positions) — used purely as a consistent, evenly-spaced layout so the scalp
    map looks like a head rather than real anatomical sensor placement."""
    golden = np.pi * (3 - np.sqrt(5))
    i = np.arange(n)
    z = np.linspace(0.05, 1.0, n)  # upper hemisphere only
    r = np.sqrt(1 - z**2)
    theta = golden * i
    x, y = r * np.cos(theta), r * np.sin(theta)
    return x, y, z


def predict(net, X):
    x = X[None, :, :].astype(np.float32)
    with ng.no_grad():
        logits = net.forward(x)
    z = logits.data[0]
    z = z - z.max()
    probs = np.exp(z) / np.exp(z).sum()
    return int(probs.argmax()), probs


def pretty(name):
    return name.replace('_', ' ').title()


def icon_for(name):
    return CLASS_ICONS.get(name, '\U00002753')


# ---------------- guard ----------------
if not (os.path.exists(WEIGHTS_PATH) and os.path.exists(META_PATH)):
    st.error(
        f"Couldn't find `{WEIGHTS_PATH}` / `{META_PATH}` in this folder. "
        f"Run `python train_final_model.py` first to train and save the deployable model."
    )
    st.stop()

net, meta = load_model()
class_names = meta['class_names']

st.markdown(f"""
<div class="hero">
  <h1><span class="spin">\U0001F9E0</span> EEG Visual Perception Decoder</h1>
  <p>Upload a preprocessed EEG epoch and watch the hybrid 1D-CNN + Transformer model
  read out what the subject was looking at — live, not pre-computed.</p>
</div>
""", unsafe_allow_html=True)

# ---------------- sidebar: model overview ----------------
with st.sidebar:
    st.markdown("### \U0001F4CA Model overview")
    st.markdown(f"""
    <div class="metric-card"><div class="label">Held-out accuracy</div>
    <div class="value">{meta['held_out_accuracy']*100:.1f}%</div></div>
    <div class="metric-card"><div class="label">Held-out F1 (macro)</div>
    <div class="value">{meta['held_out_f1']*100:.1f}%</div></div>
    """, unsafe_allow_html=True)
    st.caption(f"Trained on {meta['n_train']:,} epochs \u2022 evaluated on {meta['n_heldout']:,} held-out epochs")

    cm = np.array(meta['confusion_matrix'])
    cm_norm = cm / cm.sum(axis=1, keepdims=True)
    labels = [pretty(n) for n in class_names]
    heat = go.Figure(data=go.Heatmap(
        z=cm_norm, x=labels, y=labels, colorscale='Blues', zmin=0, zmax=cm_norm.max(),
        text=np.round(cm_norm, 2), texttemplate='%{text}',
        hovertemplate='True: %{y}<br>Pred: %{x}<br>%{z:.2f}<extra></extra>',
        showscale=False,
    ))
    heat.update_layout(
        title=dict(text='Held-out confusion matrix', font=dict(size=13)),
        height=380, margin=dict(l=10, r=10, t=40, b=10),
        xaxis=dict(tickangle=-40, tickfont=dict(size=9)), yaxis=dict(tickfont=dict(size=9), autorange='reversed'),
    )
    st.plotly_chart(heat, use_container_width=True, config={'displayModeBar': False})

# ---------------- upload controls ----------------
col1, col2 = st.columns(2)
with col1:
    st.subheader('Option A \u2014 upload a file')
    uploaded = st.file_uploader('EEG epoch (.npz, key "X" shaped 124x37)', type=['npz'])
with col2:
    st.subheader('Option B \u2014 try a real demo sample')
    demo_files = sorted(glob.glob(f'{DEMO_DIR}/*.npz'))
    if demo_files:
        choice = st.selectbox('Pick a held-out sample', ['(none)'] + [os.path.basename(f) for f in demo_files])
    else:
        choice = '(none)'
        st.caption(f'No demo samples found in `{DEMO_DIR}/` \u2014 run train_final_model.py to generate some.')

X_input, y_true, source = None, None, None
if uploaded is not None:
    d = np.load(uploaded)
    X_input, y_true, source = d['X'], (int(d['y']) if 'y' in d else None), uploaded.name
elif choice != '(none)':
    d = np.load(f'{DEMO_DIR}/{choice}')
    X_input, y_true, source = d['X'], (int(d['y']) if 'y' in d else None), choice

# ---------------- result ----------------
if X_input is not None:
    if X_input.shape != (net.n_channels, net.seq_len):
        st.error(f'Expected shape ({net.n_channels}, {net.seq_len}), got {X_input.shape}.')
    else:
        pred_idx, probs = predict(net, X_input)
        st.divider()
        st.subheader(f'Result for `{source}`')

        left, right = st.columns([1, 2])
        with left:
            wrong_cls = ' wrong' if (y_true is not None and y_true != pred_idx) else ''
            st.markdown(f"""
            <div class="pred-banner{wrong_cls}">
              <div class="icon">{icon_for(class_names[pred_idx])}</div>
              <div class="name">{pretty(class_names[pred_idx])}</div>
              <div class="conf">{probs[pred_idx]*100:.1f}% confidence</div>
            </div>
            """, unsafe_allow_html=True)
            if y_true is not None:
                st.write('')
                if y_true == pred_idx:
                    st.success(f'Correct \u2014 true label was {pretty(class_names[y_true])}')
                    st.balloons()
                else:
                    st.warning(f'Incorrect \u2014 true label was {pretty(class_names[y_true])}')

            st.write('')
            for i in np.argsort(probs)[::-1]:
                st.markdown(f"**{icon_for(class_names[i])} {pretty(class_names[i])}**")
                st.progress(float(probs[i]))

        with right:
            tab1, tab2, tab3 = st.tabs([
                '\U0001F9E0 3D Scalp Activity', '\U0001F30A 3D EEG Surface', '\U0001F4D0 3D Confidence Towers'
            ])

            with tab1:
                activity = np.abs(X_input).mean(axis=1)  # per-channel mean |amplitude| for this epoch
                act_norm = (activity - activity.min()) / (np.ptp(activity) + 1e-8)
                xs, ys, zs = hemisphere_positions(X_input.shape[0])

                u, v = np.mgrid[0:np.pi / 2:20j, 0:2 * np.pi:30j]
                head_x, head_y, head_z = np.cos(v) * np.sin(u), np.sin(v) * np.sin(u), np.cos(u)

                scalp = go.Figure()
                scalp.add_trace(go.Surface(
                    x=head_x, y=head_y, z=head_z, showscale=False, opacity=0.15,
                    colorscale=[[0, '#dbeafe'], [1, '#dbeafe']], hoverinfo='skip',
                ))
                scalp.add_trace(go.Scatter3d(
                    x=xs, y=ys, z=zs, mode='markers',
                    marker=dict(
                        size=5 + 10 * act_norm, color=activity, colorscale='Inferno',
                        opacity=0.9, colorbar=dict(title='|amp|', thickness=12),
                        line=dict(color='white', width=0.5),
                    ),
                    hovertemplate='channel activity: %{marker.color:.2f}<extra></extra>',
                ))
                scalp.update_layout(
                    title=dict(text='Per-channel activity for this epoch (illustrative layout)', font=dict(size=13)),
                    scene=dict(
                        xaxis=dict(visible=False), yaxis=dict(visible=False), zaxis=dict(visible=False),
                        camera=dict(eye=dict(x=1.4, y=1.4, z=1.1)),
                    ),
                    height=460, margin=dict(l=0, r=0, t=40, b=0),
                )
                st.plotly_chart(scalp, use_container_width=True, config={'displayModeBar': False})
                st.caption('Electrode positions are an illustrative even hemisphere layout, not the real montage \u2014 '
                           'brighter/larger points indicate channels with higher signal energy in this epoch.')

            with tab2:
                surf = go.Figure(data=[go.Surface(
                    z=X_input, colorscale='Viridis', showscale=True,
                    colorbar=dict(title='amplitude', thickness=12),
                    contours=dict(
                        z=dict(show=True, usecolormap=True, highlightcolor='white', project_z=True)
                    ),
                    lighting=dict(ambient=0.6, diffuse=0.8, specular=0.4, roughness=0.5),
                )])
                surf.update_layout(
                    title=dict(text='Live EEG epoch (124 channels x 37 samples)', font=dict(size=13)),
                    scene=dict(
                        xaxis_title='time', yaxis_title='channel', zaxis_title='amplitude (z-scored)',
                        camera=dict(eye=dict(x=1.6, y=-1.7, z=0.9)),
                    ),
                    height=460, margin=dict(l=0, r=0, t=40, b=0),
                )
                st.plotly_chart(surf, use_container_width=True, config={'displayModeBar': False})

            with tab3:
                order = np.argsort(probs)[::-1]
                angles = np.linspace(0, 2 * np.pi, len(order), endpoint=False)
                tx, ty = np.cos(angles), np.sin(angles)

                towers = go.Figure()
                for k, i in enumerate(order):
                    h = probs[i] * 100
                    color = ACCENT if i == pred_idx else TOWER_COLORS[k % len(TOWER_COLORS)]
                    towers.add_trace(go.Scatter3d(
                        x=[tx[k], tx[k]], y=[ty[k], ty[k]], z=[0, h],
                        mode='lines', line=dict(color=color, width=22), hoverinfo='skip', showlegend=False,
                    ))
                    towers.add_trace(go.Scatter3d(
                        x=[tx[k]], y=[ty[k]], z=[h], mode='markers+text',
                        marker=dict(size=7, color=color),
                        text=[f'{pretty(class_names[i])}<br>{h:.1f}%'], textposition='top center',
                        textfont=dict(size=10), showlegend=False,
                        hovertemplate=f'{pretty(class_names[i])}: {h:.1f}%<extra></extra>',
                    ))
                towers.update_layout(
                    title=dict(text='Confidence by class', font=dict(size=13)),
                    scene=dict(
                        xaxis=dict(visible=False), yaxis=dict(visible=False),
                        zaxis=dict(title='confidence (%)', range=[0, 100]),
                        camera=dict(eye=dict(x=1.6, y=1.6, z=0.9)),
                    ),
                    height=460, margin=dict(l=0, r=0, t=40, b=0),
                )
                st.plotly_chart(towers, use_container_width=True, config={'displayModeBar': False})
else:
    st.info('Upload a file or pick a demo sample above to see a live prediction.')

st.caption('Built with a from-scratch 1D-CNN + Transformer (no TensorFlow/PyTorch dependency) \u2014 see README for details.')