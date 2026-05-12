"""
ConStellaration Explorer — Interactive Streamlit Dashboard

Tabs:
  1. Overview      — Challenge overview, key physics concepts, sample boundary
  2. Dataset       — Explore the 150K dataset, distributions, correlations
  3. Visualize     — Interactive 3D plasma boundary viewer
  4. Surrogate     — Train & evaluate a neural surrogate model
  5. Optimize      — Run gradient-based optimization using the surrogate

Run with:
  uv run streamlit run dashboard/app.py
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ──────────────────────────────────────────────────────────────────────────────
# Page configuration
# ──────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ConStellaration Explorer",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Dark theme override
st.markdown("""
<style>
    .stApp { background-color: #0a0a14; color: #e8e8f0; }
    .metric-card {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        border: 1px solid #2a2a4a;
        border-radius: 10px;
        padding: 16px;
        text-align: center;
    }
    .metric-label { color: #8888aa; font-size: 12px; margin-bottom: 4px; }
    .metric-value { color: #a8d8ea; font-size: 22px; font-weight: bold; }
    .info-box {
        background: #111124;
        border-left: 3px solid #5c5cff;
        padding: 10px 16px;
        border-radius: 4px;
        margin: 8px 0;
    }
    h1, h2, h3 { color: #c8c8ff; }
    .stButton>button {
        background: linear-gradient(90deg, #5c5cff, #9c5cff);
        color: white;
        border: none;
        border-radius: 8px;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────────────────────
# Sidebar
# ──────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ✦ ConStellaration")
    st.markdown("*Fusion energy × Machine learning*")
    st.divider()

    tab_name = st.radio(
        "Navigate",
        ["Overview", "Dataset Explorer", "3D Visualizer", "Surrogate Model", "Optimization"],
        label_visibility="collapsed",
    )
    st.divider()
    st.markdown("**Quick links**")
    st.markdown("- [Challenge page](https://huggingface.co/spaces/proxima-fusion/constellaration-bench)")
    st.markdown("- [Dataset](https://huggingface.co/datasets/proxima-fusion/constellaration)")
    st.markdown("- [GitHub](https://github.com/proximafusion/constellaration)")
    st.markdown("- [Paper (arXiv)](https://arxiv.org/abs/2506.19583)")


# ──────────────────────────────────────────────────────────────────────────────
# Cached data loading
# ──────────────────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner="Loading dataset (first time downloads ~1GB)…")
def load_data(config: str = "default", max_samples: int = 5000):
    from fusion_exp.data import load_into_memory
    # Single batch read — no per-row deserialization loop
    data = load_into_memory(config=config, max_samples=max_samples)
    df = data.to_dataframe().reset_index()

    # Build boundary list from pre-loaded numpy arrays (instant)
    boundaries = [
        {"r_cos": data.r_cos[i], "z_sin": data.z_sin[i], "nfp": int(data.n_field_periods[i]), "idx": i}
        for i in range(data.n)
    ]
    return df, boundaries


METRIC_DESCRIPTIONS = {
    "aspect_ratio": "R_major / R_minor — how slender the torus is (higher = thinner)",
    "qi": "Quasi-isodynamic measure — particle confinement quality (higher = better)",
    "max_elongation": "How elliptical the cross-section is (1 = circle, higher = elongated)",
    "average_triangularity": "Cross-section triangularity (affects stability)",
    "vacuum_well": "Magnetic well depth — MHD stability indicator (positive = stable)",
    "axis_magnetic_mirror_ratio": "Magnetic mirror ratio on axis — affects particle trapping",
    "minimum_normalized_magnetic_gradient_scale_length": "QI proxy — key leaderboard metric",
}


# ══════════════════════════════════════════════════════════════════════════════
# Tab 1: Overview
# ══════════════════════════════════════════════════════════════════════════════
if tab_name == "Overview":
    st.title("✦ ConStellaration Challenge")
    st.markdown(
        "Help Proxima Fusion optimize stellarator designs using machine learning."
    )

    col1, col2 = st.columns([2, 1])
    with col1:
        st.markdown("""
        ### What is a stellarator?
        A **stellarator** is a donut-shaped device that confines plasma using twisted magnetic
        fields — the goal is to achieve nuclear fusion. Unlike tokamaks (which need plasma
        current for stability), stellarators use complex 3D coils to create the confinement.

        The challenge: finding the *perfect* 3D shape is computationally expensive. Each
        evaluation requires solving the VMEC++ physics simulator, which takes seconds to
        minutes per design. With ML surrogates, we can evaluate millions of designs per second.

        ### The three problems
        """)

        problems = {
            "1. Geometric Problem": "Minimize plasma elongation while keeping aspect ratio, triangularity, and magnetic field twist within bounds.",
            "2. Simple-to-Build QI": "Maximize quasi-isodynamic (QI) confinement quality while reducing coil engineering complexity.",
            "3. MHD-Stable QI (Multi-objective)": "Balance compactness ↔ coil simplicity while ensuring both QI confinement AND MHD stability.",
        }
        for name, desc in problems.items():
            st.markdown(f"""
            <div class="info-box">
                <strong>{name}</strong><br>
                <span style="color: #aaaacc">{desc}</span>
            </div>
            """, unsafe_allow_html=True)

    with col2:
        st.markdown("### Key metrics")
        for metric, desc in METRIC_DESCRIPTIONS.items():
            short_name = metric.replace("_", " ").title()
            if "minimum_normalized" in metric:
                short_name = "Gradient Scale Length"
            st.markdown(f"""
            <div class="metric-card" style="margin-bottom:8px">
                <div class="metric-label">{short_name}</div>
                <div style="color:#ccccee; font-size:11px; margin-top:4px">{desc}</div>
            </div>
            """, unsafe_allow_html=True)

    st.divider()
    st.markdown("### Quick start: load a sample boundary")

    if st.button("Load sample from dataset"):
        with st.spinner("Loading…"):
            try:
                df, boundaries = load_data(max_samples=50)
                b = boundaries[0]
                from fusion_exp.boundary import make_plotly_surface, make_cross_section_figure

                col_a, col_b = st.columns(2)
                with col_a:
                    st.markdown("**3D plasma surface** (sample #0)")
                    fig3d = make_plotly_surface(b["r_cos"], b["z_sin"], b["nfp"])
                    st.plotly_chart(fig3d, use_container_width=True)

                with col_b:
                    st.markdown("**R-Z cross-sections** at different toroidal angles")
                    fig_cs = make_cross_section_figure(b["r_cos"], b["z_sin"], b["nfp"])
                    st.plotly_chart(fig_cs, use_container_width=True)

                # Show metrics
                row = df.iloc[0]
                metric_cols = st.columns(4)
                shown = ["aspect_ratio", "qi", "max_elongation", "vacuum_well"]
                for i, m in enumerate(shown):
                    val = row.get(m, float("nan"))
                    label = m.replace("_", " ").title()
                    metric_cols[i].metric(label, f"{val:.3f}" if pd.notna(val) else "N/A")

            except Exception as e:
                st.error(f"Error loading sample: {e}\n\nMake sure you have network access to HuggingFace.")


# ══════════════════════════════════════════════════════════════════════════════
# Tab 2: Dataset Explorer
# ══════════════════════════════════════════════════════════════════════════════
elif tab_name == "Dataset Explorer":
    st.title("Dataset Explorer")
    st.markdown(
        "Browse ~182,000 stellarator designs from the ConStellaration dataset. "
        "Loading a subset for interactivity."
    )

    col1, col2 = st.columns([3, 1])
    with col2:
        n_samples = st.slider("Samples to load", 500, 10000, 3000, step=500)
        config = st.selectbox("Dataset config", ["default", "finite_beta_1pct", "finite_beta_2pct"])

    with col1:
        if st.button("Load Dataset"):
            st.session_state["df"], st.session_state["boundaries"] = load_data(
                config=config, max_samples=n_samples
            )
            st.success(f"Loaded {n_samples:,} samples")

    if "df" not in st.session_state:
        st.info("Click **Load Dataset** to start exploring.")
        st.stop()

    df = st.session_state["df"]
    numeric_cols = [c for c in df.columns if df[c].dtype in [np.float64, np.int64, float, int]
                    and c not in ("idx", "n_field_periods", "n_periodicity")]

    st.markdown(f"**Loaded {len(df):,} samples** | {len(numeric_cols)} metrics")
    st.dataframe(df[["n_field_periods"] + numeric_cols].describe().round(4), use_container_width=True)

    st.divider()
    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("### Metric distributions")
        metric_choice = st.selectbox("Select metric", numeric_cols, key="dist_metric")
        fig_hist = px.histogram(
            df, x=metric_choice, nbins=80,
            color_discrete_sequence=["#7c7cff"],
            template="plotly_dark",
            title=f"Distribution of {metric_choice}",
        )
        fig_hist.update_layout(
            paper_bgcolor="rgb(15, 15, 25)",
            plot_bgcolor="rgb(20, 20, 35)",
        )
        st.plotly_chart(fig_hist, use_container_width=True)

        if metric_choice in METRIC_DESCRIPTIONS:
            st.markdown(f"""
            <div class="info-box">
                <strong>{metric_choice}</strong>: {METRIC_DESCRIPTIONS[metric_choice]}
            </div>
            """, unsafe_allow_html=True)

    with col_b:
        st.markdown("### Correlation scatter")
        x_metric = st.selectbox("X axis", numeric_cols, index=0, key="scatter_x")
        y_metric = st.selectbox("Y axis", numeric_cols,
                                index=min(1, len(numeric_cols)-1), key="scatter_y")
        color_metric = st.selectbox("Color by", ["n_field_periods"] + numeric_cols, key="scatter_c")

        sample_df = df.sample(min(2000, len(df)), random_state=42)
        fig_scatter = px.scatter(
            sample_df, x=x_metric, y=y_metric,
            color=color_metric if color_metric in sample_df.columns else None,
            opacity=0.5, template="plotly_dark",
            color_continuous_scale="Plasma",
            title=f"{x_metric} vs {y_metric}",
        )
        fig_scatter.update_traces(marker_size=4)
        fig_scatter.update_layout(
            paper_bgcolor="rgb(15, 15, 25)",
            plot_bgcolor="rgb(20, 20, 35)",
        )
        st.plotly_chart(fig_scatter, use_container_width=True)

    st.divider()
    st.markdown("### Correlation heatmap")
    corr_df = df[numeric_cols].dropna().corr()
    fig_corr = px.imshow(
        corr_df, color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
        template="plotly_dark", title="Metric correlation matrix",
        aspect="auto",
    )
    fig_corr.update_layout(paper_bgcolor="rgb(15, 15, 25)", height=500)
    st.plotly_chart(fig_corr, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# Tab 3: 3D Visualizer
# ══════════════════════════════════════════════════════════════════════════════
elif tab_name == "3D Visualizer":
    st.title("3D Plasma Boundary Visualizer")
    st.markdown(
        "Interactive 3D view of plasma boundary shapes from the dataset. "
        "The surface is reconstructed from Fourier coefficients."
    )

    if "boundaries" not in st.session_state:
        n_viz = st.number_input("Load N samples for visualization", 50, 500, 100)
        if st.button("Load samples"):
            st.session_state["df"], st.session_state["boundaries"] = load_data(
                max_samples=n_viz
            )
        else:
            st.info("Load samples to start visualizing.")
            st.stop()

    boundaries = st.session_state["boundaries"]
    df = st.session_state.get("df", pd.DataFrame())

    col_ctrl, col_viz = st.columns([1, 3])

    with col_ctrl:
        idx = st.slider("Sample index", 0, len(boundaries) - 1, 0)
        b = boundaries[idx]

        st.markdown(f"**n_field_periods:** {b['nfp']}")
        st.markdown(f"**r_cos shape:** {np.array(b['r_cos']).shape}")
        st.markdown(f"**z_sin shape:** {np.array(b['z_sin']).shape}")

        n_theta = st.slider("Poloidal resolution (θ)", 32, 128, 60, step=16)
        n_phi = st.slider("Toroidal resolution (φ)", 64, 256, 120, step=32)
        full_torus = st.checkbox("Show full torus", value=True)
        colorscale = st.selectbox("Color scheme", ["Plasma", "Viridis", "Cividis", "Turbo"])

        if not df.empty and idx < len(df):
            row = df.iloc[idx]
            st.markdown("**Metrics:**")
            shown = ["aspect_ratio", "qi", "max_elongation", "vacuum_well"]
            for m in shown:
                val = row.get(m, float("nan"))
                label = m.replace("_", " ").title()
                color = "#7cfc7c" if not pd.isna(val) else "#888"
                st.markdown(
                    f"<span style='color:#888'>{label}:</span> "
                    f"<span style='color:{color}'>{val:.3f if pd.notna(val) else 'N/A'}</span>",
                    unsafe_allow_html=True,
                )

    with col_viz:
        from fusion_exp.boundary import make_plotly_surface, make_cross_section_figure

        tab_3d, tab_cs = st.tabs(["3D Surface", "Cross-sections"])

        with tab_3d:
            fig3d = make_plotly_surface(
                b["r_cos"], b["z_sin"], b["nfp"],
                n_theta=n_theta, n_phi=n_phi,
                colorscale=colorscale, full_torus=full_torus,
            )
            st.plotly_chart(fig3d, use_container_width=True)
            st.markdown(
                "_Drag to rotate · Scroll to zoom · The colors represent the toroidal angle φ_"
            )

        with tab_cs:
            n_sections = st.slider("Number of cross-sections", 3, 12, 6)
            fig_cs = make_cross_section_figure(
                b["r_cos"], b["z_sin"], b["nfp"], n_phi_sections=n_sections
            )
            st.plotly_chart(fig_cs, use_container_width=True)
            st.markdown(
                "_Each curve is the plasma cross-section at a different toroidal angle φ. "
                "The shape variation tells you about non-axisymmetry._"
            )

    # Browse multiple samples
    st.divider()
    st.markdown("### Browse multiple designs")
    n_cols = st.slider("Samples per row", 2, 5, 3)
    n_rows = st.slider("Rows", 1, 3, 1)
    start_idx = st.slider("Starting index", 0, max(0, len(boundaries) - n_cols * n_rows), 0)

    cols = st.columns(n_cols)
    for i in range(n_cols * n_rows):
        b_idx = start_idx + i
        if b_idx >= len(boundaries):
            break
        bnd = boundaries[b_idx]
        with cols[i % n_cols]:
            fig_mini = make_plotly_surface(
                bnd["r_cos"], bnd["z_sin"], bnd["nfp"],
                n_theta=32, n_phi=64, full_torus=False,
            )
            fig_mini.update_layout(height=280, margin=dict(l=0, r=0, t=20, b=0))
            fig_mini.update_layout(title=dict(text=f"Sample #{b_idx}", font=dict(size=12)))
            st.plotly_chart(fig_mini, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# Tab 4: Surrogate Model
# ══════════════════════════════════════════════════════════════════════════════
elif tab_name == "Surrogate Model":
    st.title("Neural Surrogate Model")
    st.markdown("""
    Train a neural network to **predict physics metrics from boundary coefficients**.
    Once trained, the surrogate replaces expensive VMEC++ calls in the optimization loop.

    **Architecture:** Residual MLP — input projection → N skip-connection blocks → output
    """)

    col_cfg, col_train = st.columns([1, 2])

    with col_cfg:
        st.markdown("### Data")
        n_samples = st.slider("Training samples", 1000, 20000, 5000, step=1000)
        targets_all = list(METRIC_DESCRIPTIONS.keys())
        targets = st.multiselect(
            "Metrics to predict",
            targets_all,
            default=["aspect_ratio", "qi", "max_elongation"],
        )

        st.markdown("### Architecture")
        hidden_dim = st.select_slider("Hidden dim", [128, 256, 512, 1024], value=512)
        n_blocks = st.slider("Residual blocks", 2, 12, 6)
        dropout = st.slider("Dropout", 0.0, 0.5, 0.1, step=0.05)

        st.markdown("### Training")
        epochs = st.slider("Epochs", 10, 300, 50)
        batch_size = st.select_slider("Batch size", [128, 256, 512, 1024], value=512)
        lr = st.select_slider("Learning rate", [1e-4, 3e-4, 1e-3, 3e-3], value=3e-4)

    with col_train:
        if not targets:
            st.warning("Select at least one metric to predict.")
        elif st.button("Train surrogate"):
            # Data loading
            progress = st.progress(0, "Loading dataset…")
            status = st.empty()

            try:
                from fusion_exp.data import load_dataset, build_surrogate_dataset
                from fusion_exp.surrogate import build_surrogate, SurrogateConfig
                from fusion_exp.training import train, TrainConfig

                status.text("Loading dataset…")
                ds = load_dataset(max_samples=n_samples)

                status.text("Building feature matrix…")
                progress.progress(10, "Building features…")
                X, y, target_names = build_surrogate_dataset(
                    ds, max_samples=n_samples, target_keys=targets
                )
                st.info(f"Feature dim: {X.shape[1]} | Targets: {target_names}")

                # Build model
                cfg = SurrogateConfig(
                    hidden_dim=hidden_dim,
                    n_blocks=n_blocks,
                    dropout=dropout,
                )
                model = build_surrogate(
                    input_dim=X.shape[1], output_dim=y.shape[1], config=cfg
                )
                n_params = sum(p.numel() for p in model.parameters())
                st.info(f"Model parameters: {n_params:,}")

                # Training with progress updates
                train_losses, val_losses = [], []
                loss_chart = st.line_chart({"train": [], "val": []})

                def update_progress(epoch, train_loss, val_loss):
                    pct = int(10 + 90 * epoch / epochs)
                    progress.progress(pct, f"Epoch {epoch}/{epochs}")
                    train_losses.append(train_loss)
                    val_losses.append(val_loss)
                    if epoch % 5 == 0:
                        loss_chart.add_rows({"train": [train_loss], "val": [val_loss]})

                tcfg = TrainConfig(
                    epochs=epochs,
                    batch_size=batch_size,
                    learning_rate=lr,
                    log_every=10,
                )
                trained_model, history, x_norm, y_norm = train(
                    model, X, y, config=tcfg, progress_callback=update_progress
                )

                # Store in session
                st.session_state["surrogate"] = {
                    "model": trained_model,
                    "x_norm": x_norm,
                    "y_norm": y_norm,
                    "targets": targets,
                    "input_dim": X.shape[1],
                    "history": history,
                }

                progress.progress(100, "Done!")
                st.success(
                    f"Training complete! Best val loss: {history.best_val_loss:.4f} "
                    f"at epoch {history.best_epoch}"
                )

                # Show loss curve
                fig_loss = go.Figure()
                fig_loss.add_trace(go.Scatter(
                    y=history.train_losses, name="Train", line=dict(color="#7c7cff")
                ))
                fig_loss.add_trace(go.Scatter(
                    y=history.val_losses, name="Val", line=dict(color="#ff7c7c")
                ))
                fig_loss.add_vline(
                    x=history.best_epoch - 1, line_dash="dash",
                    annotation_text=f"Best: epoch {history.best_epoch}",
                    line_color="yellow",
                )
                fig_loss.update_layout(
                    title="Training loss (normalized MSE)",
                    xaxis_title="Epoch", yaxis_title="Loss",
                    template="plotly_dark",
                    paper_bgcolor="rgb(15, 15, 25)",
                )
                st.plotly_chart(fig_loss, use_container_width=True)

            except Exception as e:
                st.error(f"Training error: {e}")
                import traceback
                st.code(traceback.format_exc())

        if "surrogate" in st.session_state:
            st.divider()
            st.markdown("### Predict on new samples")
            st.markdown(
                "Use the trained surrogate to instantly predict metrics "
                "for new boundary designs."
            )
            if st.button("Predict on 200 test samples"):
                import torch
                from fusion_exp.data import load_dataset, build_surrogate_dataset

                surr = st.session_state["surrogate"]
                ds_test = load_dataset(max_samples=500)
                X_test, y_test, _ = build_surrogate_dataset(
                    ds_test, max_samples=200,
                    target_keys=surr["targets"],
                )
                X_t = torch.tensor(X_test, dtype=torch.float32)
                model = surr["model"].eval()
                x_norm = surr["x_norm"].cpu()
                y_norm = surr["y_norm"].cpu()

                with torch.no_grad():
                    X_norm = x_norm.normalize(X_t.cpu())
                    pred_norm = model.cpu()(X_norm)
                    pred = y_norm.denormalize(pred_norm).numpy()

                for j, target in enumerate(surr["targets"]):
                    true_vals = y_test[:, j]
                    pred_vals = pred[:, j]
                    valid = ~np.isnan(true_vals)
                    if valid.sum() < 5:
                        continue
                    r2 = np.corrcoef(true_vals[valid], pred_vals[valid])[0, 1] ** 2
                    fig_pred = px.scatter(
                        x=true_vals[valid], y=pred_vals[valid],
                        labels={"x": "True (VMEC++)", "y": "Predicted (surrogate)"},
                        title=f"{target} — R² = {r2:.3f}",
                        template="plotly_dark",
                        opacity=0.6,
                    )
                    fig_pred.add_shape(
                        type="line",
                        x0=true_vals[valid].min(), y0=true_vals[valid].min(),
                        x1=true_vals[valid].max(), y1=true_vals[valid].max(),
                        line=dict(color="yellow", dash="dash"),
                    )
                    fig_pred.update_layout(paper_bgcolor="rgb(15, 15, 25)")
                    st.plotly_chart(fig_pred, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# Tab 5: Optimization
# ══════════════════════════════════════════════════════════════════════════════
elif tab_name == "Optimization":
    st.title("Optimization")
    st.markdown("""
    Use the **trained surrogate** to optimize plasma boundary shapes — much faster
    than running VMEC++ directly. The surrogate enables gradient-based optimization
    via backpropagation.

    **Strategy:**
    1. Start from a rotating ellipse initial guess
    2. Use gradient descent through the surrogate to minimize the objective
    3. Optionally verify the best design with VMEC++ (full forward model)
    """)

    col_opt, col_res = st.columns([1, 2])

    with col_opt:
        st.markdown("### Objective")
        objective = st.selectbox(
            "Optimize for",
            ["Maximize QI", "Minimize elongation", "Maximize gradient scale length"],
        )
        use_surrogate = st.checkbox("Use surrogate (fast)", value=True)
        if not use_surrogate:
            st.warning("Direct VMEC++ optimization requires libnetcdf-dev installed.")

        st.markdown("### Search settings")
        n_restarts = st.slider("Random restarts", 1, 20, 5)
        n_steps = st.slider("Gradient steps per restart", 50, 1000, 200)
        step_size = st.select_slider("Step size", [1e-4, 3e-4, 1e-3, 3e-3, 1e-2], value=1e-3)
        noise_scale = st.slider("Perturbation noise", 0.0, 0.1, 0.01, step=0.005)
        n_field_periods = st.selectbox("Field periods (nfp)", [1, 2, 3, 4, 5], index=2)

    with col_res:
        if "surrogate" not in st.session_state:
            st.info("Train a surrogate model first (in the Surrogate Model tab).")
        elif st.button("Run optimization"):
            import torch
            from fusion_exp.data import load_dataset, extract_boundary_coeffs
            from fusion_exp.boundary import make_plotly_surface, make_cross_section_figure

            surr = st.session_state["surrogate"]
            targets = surr["targets"]

            # Get objective function index
            obj_map = {
                "Maximize QI": ("qi", 1.0),
                "Minimize elongation": ("max_elongation", -1.0),
                "Maximize gradient scale length": ("minimum_normalized_magnetic_gradient_scale_length", 1.0),
            }
            obj_target, obj_sign = obj_map.get(objective, ("qi", 1.0))
            if obj_target not in targets:
                st.error(
                    f"Metric '{obj_target}' not in trained surrogate targets: {targets}. "
                    "Retrain with this metric included."
                )
                st.stop()
            target_idx = targets.index(obj_target)

            model = surr["model"].eval().cpu()
            x_norm = surr["x_norm"].cpu()
            y_norm = surr["y_norm"].cpu()
            input_dim = surr["input_dim"]

            progress = st.progress(0, "Optimizing…")
            all_results = []

            for restart in range(n_restarts):
                # Random initial boundary (perturb around a rotating ellipse)
                x0 = torch.randn(1, input_dim) * noise_scale
                x_var = torch.nn.Parameter(x0.clone())
                opt = torch.optim.Adam([x_var], lr=step_size)

                traj = []
                for step in range(n_steps):
                    opt.zero_grad()
                    x_normalized = x_norm.normalize(x_var)
                    y_pred_norm = model(x_normalized)
                    y_pred = y_norm.denormalize(y_pred_norm)
                    # obj_sign=+1 → maximize (negate for gradient descent)
                    loss = -obj_sign * y_pred[0, target_idx]
                    loss.backward()
                    opt.step()
                    traj.append(-loss.item())

                all_results.append({
                    "restart": restart,
                    "final_value": traj[-1],
                    "trajectory": traj,
                    "x": x_var.detach().numpy(),
                })
                pct = int(100 * (restart + 1) / n_restarts)
                progress.progress(pct, f"Restart {restart+1}/{n_restarts}")

            # Find best result
            all_results.sort(key=lambda r: r["final_value"], reverse=True)
            best = all_results[0]

            progress.progress(100, "Done!")
            st.success(f"Best predicted {obj_target}: {best['final_value']:.4f}")

            # Plot optimization trajectories
            fig_traj = go.Figure()
            for r in all_results:
                is_best = r["restart"] == best["restart"]
                fig_traj.add_trace(go.Scatter(
                    y=r["trajectory"],
                    name=f"Restart {r['restart']}",
                    line=dict(
                        color="#ffdd44" if is_best else "rgba(100,100,200,0.4)",
                        width=3 if is_best else 1,
                    ),
                ))
            fig_traj.update_layout(
                title=f"Optimization trajectories ({objective})",
                xaxis_title="Step", yaxis_title=obj_target,
                template="plotly_dark",
                paper_bgcolor="rgb(15, 15, 25)",
                showlegend=True,
            )
            st.plotly_chart(fig_traj, use_container_width=True)

            # Try to visualize the best found boundary
            st.markdown("### Best found boundary")
            x_best = best["x"].flatten()
            half = len(x_best) // 2
            r_cos = x_best[:half]
            z_sin = x_best[half:]

            from fusion_exp.boundary import infer_mode_shape
            shape = infer_mode_shape(len(r_cos))
            r_cos_2d = r_cos.reshape(shape)
            z_sin_2d = z_sin.reshape(shape)

            col_v1, col_v2 = st.columns(2)
            with col_v1:
                try:
                    fig3d = make_plotly_surface(r_cos_2d, z_sin_2d, n_field_periods)
                    st.plotly_chart(fig3d, use_container_width=True)
                except Exception as e:
                    st.warning(f"Could not render 3D surface: {e}")

            with col_v2:
                try:
                    fig_cs = make_cross_section_figure(r_cos_2d, z_sin_2d, n_field_periods)
                    st.plotly_chart(fig_cs, use_container_width=True)
                except Exception as e:
                    st.warning(f"Could not render cross-sections: {e}")

            st.markdown("""
            > **Note**: These are surrogate-predicted boundaries. For leaderboard submission,
            > evaluate the best design using the full VMEC++ forward model
            > (`constellaration.forward_model`) and submit via the HuggingFace Space.
            """)
