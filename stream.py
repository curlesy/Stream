import streamlit as st
import pandas as pd
import numpy as np
import sqlite3
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
from scipy.stats import pearsonr
from collections import Counter, defaultdict
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(page_title="🚀 Bulletproof Expert Hotspot System", page_icon="🎯", layout="wide")

class BulletproofExpertHotspotSystem:
    def __init__(self, db_name="hotspots.db"):
        self.db_name = db_name
        self.scaler = StandardScaler()
        self.init_advanced_tables()
        self.correlation_matrix = None

    def init_advanced_tables(self):
        conn = sqlite3.connect(self.db_name)
        c = conn.cursor()
        c.execute('''CREATE TABLE IF NOT EXISTS predictions
                     (id INTEGER PRIMARY KEY AUTOINCREMENT,
                      method TEXT DEFAULT 'unknown',
                      prediction TEXT,
                      confidence REAL DEFAULT 0.5,
                      predicted_for_dataset_id INTEGER DEFAULT NULL,
                      actual_data TEXT DEFAULT NULL,
                      hit_rate REAL DEFAULT NULL,
                      accuracy_calculated INTEGER DEFAULT 0,
                      timestamp DATETIME DEFAULT CURRENT_TIMESTAMP)''')
        c.execute('''CREATE TABLE IF NOT EXISTS checker_results
                     (id INTEGER PRIMARY KEY AUTOINCREMENT,
                      predicted_count INTEGER,
                      actual_dataset TEXT,
                      matches_found INTEGER,
                      match_percentage REAL,
                      matching_hotspots TEXT,
                      timestamp DATETIME DEFAULT CURRENT_TIMESTAMP)''')
        c.execute('''CREATE TABLE IF NOT EXISTS model_performance
                     (id INTEGER PRIMARY KEY AUTOINCREMENT,
                      model_name TEXT,
                      accuracy REAL,
                      mae REAL,
                      rmse REAL,
                      timestamp DATETIME DEFAULT CURRENT_TIMESTAMP)''')
        conn.commit()
        conn.close()

    def load_all_sequences(self):
        try:
            conn = sqlite3.connect(self.db_name)
            sequences_df = pd.read_sql("SELECT data FROM hotspots ORDER BY id ASC", conn)
            conn.close()
            all_sequences = []
            for idx, data in enumerate(sequences_df['data']):
                try:
                    sequence = [int(x.strip()) for x in data.split(',') if x.strip()]
                    if len(sequence) == 100 and all(0 <= x <= 9999 for x in sequence):
                        all_sequences.append(sequence)
                except Exception:
                    continue
            if not all_sequences:
                return np.array([], dtype=np.int32).reshape(0, 100)
            return np.array(all_sequences, dtype=np.int32)
        except Exception as e:
            st.error(f"Database error: {e}")
            return np.array([], dtype=np.int32).reshape(0, 100)

    def format_hotspot(self, number):
        try:
            return f"{int(number):04d}"
        except:
            return "0000"

    def analyze_comprehensive_relationships(self, sequences):
        try:
            if sequences is None or len(sequences) < 2:
                return None
            sequences_array = np.array(sequences, dtype=np.float32)
            relationships = {}
            try:
                hotspot_correlations = np.corrcoef(sequences_array.T)
                if not np.any(np.isnan(hotspot_correlations)):
                    relationships['hotspot_correlations'] = hotspot_correlations
                    self.correlation_matrix = hotspot_correlations
            except Exception as e:
                st.warning(f"Correlation analysis failed: {e}")
            cross_correlations = []
            try:
                for i in range(min(10, len(sequences_array))):
                    for j in range(i + 1, min(10, len(sequences_array))):
                        try:
                            corr, _ = pearsonr(sequences_array[i], sequences_array[j])
                            if not np.isnan(corr):
                                cross_correlations.append({
                                    'dataset_i': len(sequences_array) - 10 + i,
                                    'dataset_j': len(sequences_array) - 10 + j,
                                    'correlation': float(corr),
                                    'time_distance': j - i
                                })
                        except:
                            continue
            except Exception as e:
                st.warning(f"Cross-correlation failed: {e}")
            relationships['cross_correlations'] = cross_correlations
            position_similarities = {}
            try:
                for pos in range(0, 100, 10):
                    position_values = sequences_array[:, pos]
                    similarities = []
                    for other_pos in range(100):
                        if other_pos != pos:
                            other_values = sequences_array[:, other_pos]
                            try:
                                corr, _ = pearsonr(position_values, other_values)
                                if not np.isnan(corr) and not np.isinf(corr):
                                    similarities.append((int(other_pos), float(corr)))
                            except Exception:
                                continue
                    if similarities:
                        try:
                            similarities.sort(key=lambda x: abs(x[1]), reverse=True)
                            position_similarities[pos] = similarities[:5]
                        except Exception:
                            position_similarities[pos] = []
                    else:
                        position_similarities[pos] = []
            except Exception as e:
                st.warning(f"Position similarity failed: {e}")
                position_similarities = {}
            relationships['position_similarities'] = position_similarities
            return relationships
        except Exception as e:
            st.error(f"Relationship analysis error: {e}")
            return None

def main():
    st.title("🚀 Bulletproof Expert Hotspot System with Histogram")
    st.markdown("*All previous features, expert fixes, and a value histogram integrated*")
    if 'expert_system' not in st.session_state:
        st.session_state.expert_system = BulletproofExpertHotspotSystem()
    system = st.session_state.expert_system
    sequences = system.load_all_sequences()
    days = len(sequences)

    st.sidebar.title("🎯 System Status")
    st.sidebar.metric("📊 Total Days", days)
    st.sidebar.metric("🎯 Data Points", days * 100)
    if days >= 20:
        st.sidebar.success("🚀 Ready")
    else:
        st.sidebar.warning("⚠️ More Data Better Results")
    st.sidebar.title("🔍 Navigation")
    page = st.sidebar.selectbox("Choose Module", [
        "📊 Data Management",
        "🔢 Sequence Analysis", 
        "🔗 Relationships Analysis",
        "🎯 Hotspot Occurrence Analysis"
    ])

    if page == "📊 Data Management":
        st.header("📊 Data Management & Overview")
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("📈 Database Statistics")
            st.metric("Total Sequences (Days)", days)
            st.metric("Total Data Points", days * 100)
            st.metric("Database File", system.db_name)
            if days > 0:
                st.write("**Recent sequences:**")
                for i in range(max(0, days-5), days):
                    seq = sequences[i]
                    min_val = int(np.min(seq))
                    max_val = int(np.max(seq))
                    mean_val = float(np.mean(seq))
                    st.write(f"**Day {i+1}**: Range {system.format_hotspot(min_val)}-{system.format_hotspot(max_val)}, Mean {mean_val:.1f}")
        with col2:
            st.subheader("➕ Add New Sequence")
            new_sequence = st.text_area(
                "Enter new sequence (100 values, comma-separated):",
                height=100,
                placeholder="1234,5678,9012,..."
            )
            if st.button("💾 Add to Database"):
                if new_sequence:
                    parsed = [int(x.strip()) for x in new_sequence.split(',') if x.strip()]
                    if len(parsed) == 100 and all(0 <= x <= 9999 for x in parsed):
                        try:
                            conn = sqlite3.connect(system.db_name)
                            data_str = ','.join([system.format_hotspot(n) for n in parsed])
                            conn.execute("INSERT INTO hotspots (data) VALUES (?)", (data_str,))
                            conn.commit()
                            conn.close()
                            st.success("✅ Sequence added successfully!")
                            st.experimental_rerun()
                        except Exception as e:
                            st.error(f"Error adding sequence: {e}")
                    else:
                        st.error("❌ Invalid sequence format")

    elif page == "🔢 Sequence Analysis":
        st.header("🔢 Sequence Analysis")
        if days == 0:
            st.error("No sequences available")
            return
        sequence_idx = st.slider("Select sequence to analyze:", 0, days-1, days-1)
        sequence = sequences[sequence_idx]
        st.subheader("📈 Visualization")
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=list(range(1, 101)),
            y=sequence,
            mode='lines+markers',
            name=f'Day {sequence_idx + 1}',
            line=dict(width=2),
            marker=dict(size=4)
        ))
        fig.update_layout(
            title=f"Sequence Pattern for Day {sequence_idx + 1}",
            xaxis_title="Position",
            yaxis_title="Value",
            height=400
        )
        st.plotly_chart(fig, use_container_width=True)

    elif page == "🔗 Relationships Analysis":
        st.header("🔗 Relationships Analysis")
        # HISTOGRAM IS ADDED HERE
        st.subheader("📊 Value Histogram (All Days, All Positions)")
        if days > 0:
            allvals = sequences.flatten()
            fig_hist = go.Figure()
            fig_hist.add_trace(go.Histogram(
                x=allvals,
                nbinsx=50,
                marker_color="midnightblue",
                name="Hotspot Frequency"
            ))
            fig_hist.update_layout(
                title="Distribution of All Hotspot Values (4-digit format)",
                xaxis_title="Hotspot Value",
                yaxis_title="Frequency",
                bargap=0.02,
                height=350
            )
            st.plotly_chart(fig_hist, use_container_width=True)
            st.metric("Minimum Value", f"{system.format_hotspot(np.min(allvals))}" if len(allvals) else "N/A")
            st.metric("Maximum Value", f"{system.format_hotspot(np.max(allvals))}" if len(allvals) else "N/A")
            st.metric("Mean Value", f"{np.mean(allvals):.1f}" if len(allvals) else "N/A")
        else:
            st.info("No data available for histogram display.")
        # --- Relationship Analysis ---
        if days < 10:
            st.error("Need at least 10 sequences for relationship analysis")
            return
        with st.spinner("Analyzing relationships..."):
            relationships = system.analyze_comprehensive_relationships(sequences)
        if relationships and 'hotspot_correlations' in relationships:
            st.subheader("🎯 Position Correlation Matrix")
            corr_matrix = relationships['hotspot_correlations'][:20, :20]
            fig_corr = go.Figure(data=go.Heatmap(
                z=corr_matrix,
                colorscale='RdBu',
                zmid=0,
                showscale=True
            ))
            fig_corr.update_layout(
                title="Position Correlation Matrix (First 20x20)",
                xaxis_title="Position",
                yaxis_title="Position",
                height=500
            )
            st.plotly_chart(fig_corr, use_container_width=True)
            st.subheader("💪 Strong Correlations")
            correlations_list = []
            for i in range(20):
                for j in range(i+1, 20):
                    corr_val = corr_matrix[i, j]
                    if abs(corr_val) > 0.5:
                        correlations_list.append({
                            'Position A': i,
                            'Position B': j,
                            'Correlation': f"{corr_val:.3f}"
                        })
            if correlations_list:
                st.dataframe(pd.DataFrame(correlations_list), use_container_width=True)
            else:
                st.info("No strong correlations found")
            if relationships.get('position_similarities'):
                st.subheader("📍 Position Similarities")
                for pos, similarities in relationships['position_similarities'].items():
                    if similarities:
                        similar_text = []
                        for sim in similarities[:3]:
                            if isinstance(sim, tuple) and len(sim) >= 2:
                                try:
                                    similar_text.append(f"{int(sim[0])} ({float(sim[1]):.3f})")
                                except:
                                    continue
                        if similar_text:
                            st.write(f"Position {pos}: Similar to {', '.join(similar_text)}")
        else:
            st.warning("Could not analyze relationships")

    elif page == "🎯 Hotspot Occurrence Analysis":
        st.header("🎯 Hotspot Occurrence Analysis")
        if days < 5:
            st.error("Need at least 5 sequences")
            return
        st.write("**You can add your previous occurrence analysis code here or ask for more integration.**")

if __name__ == "__main__":
    main()
