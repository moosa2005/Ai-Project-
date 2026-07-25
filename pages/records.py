import streamlit as st
import json
import pandas as pd
import time
from pathlib import Path
from shared import inject_custom_css, get_config

# Apply CSS injection
inject_custom_css()

# Header
st.markdown('<div class="gradient-text">Session Records & Logs</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle-text">Browse, query, filter, and export the history of detected vehicle license plates.</div>', unsafe_allow_html=True)

# Load Records
cfg = get_config()
records_path = Path(cfg.get("output", {}).get("json_file", "output/records.json"))

if not records_path.exists() or records_path.stat().st_size == 0:
    st.info("No records are currently logged. Run Single Image or Video Batch processing to compile history.")
else:
    try:
        with open(records_path, "r", encoding="utf-8") as f:
            records = json.load(f)
    except Exception as e:
        st.error(f"Error loading records database: {e}")
        records = []
        
    if records:
        # Convert to flat table
        flat_records = []
        for i, rec in enumerate(records):
            timestamp = rec.get("last_updated", time.time())
            date_str = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(timestamp))
            
            flat_records.append({
                "Record ID": i + 1,
                "Timestamp": date_str,
                "License Plate": rec.get("best_plate_number") or rec.get("tier1_text") or "N/A",
                "Secondary (T2)": rec.get("best_tier2_text") or rec.get("tier2_text") or "N/A",
                "Fine Print (T3)": rec.get("best_tier3_text") or rec.get("tier3_text") or "N/A",
                "Confidence": f"{rec.get('confidence', 1.0):.2%}" if isinstance(rec.get('confidence'), (int, float)) else "N/A",
                "Source": rec.get("source") or "Realtime Stream",
                "Track ID": rec.get("track_id") if rec.get("track_id") is not None else "N/A",
                "Epoch": timestamp
            })
            
        df = pd.DataFrame(flat_records)
        
        # Filter controls
        st.markdown("### 🔍 Filter and Search Records")
        col_f1, col_f2 = st.columns(2)
        
        with col_f1:
            search_query = st.text_input("Search License Plate (Case insensitive):").strip().upper()
        with col_f2:
            sources_available = ["All"] + list(df["Source"].unique())
            selected_source = st.selectbox("Filter by Source File:", sources_available)
            
        # Apply filters
        filtered_df = df.copy()
        if search_query:
            filtered_df = filtered_df[filtered_df["License Plate"].str.upper().str.contains(search_query, na=False)]
        if selected_source != "All":
            filtered_df = filtered_df[filtered_df["Source"] == selected_source]
            
        # Display Table
        st.markdown(f"Found **{len(filtered_df)}** matching record(s):")
        st.dataframe(filtered_df.drop(columns=["Epoch"]), use_container_width=True)
        
        # Export Actions
        st.markdown("### 📤 Export Log Data")
        col_exp1, col_exp2 = st.columns(2)
        
        with col_exp1:
            # Export CSV
            csv_data = filtered_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Download Filtered Log (CSV)",
                data=csv_data,
                file_name="anpr_records_export.csv",
                mime="text/csv"
            )
        with col_exp2:
            # Export JSON
            json_data = json.dumps(records, indent=2, ensure_ascii=False).encode('utf-8')
            st.download_button(
                label="📄 Download Complete DB (JSON)",
                data=json_data,
                file_name="anpr_records_all.json",
                mime="application/json"
            )
            
        st.markdown('<hr class="custom-hr"/>', unsafe_allow_html=True)
        
        # Database Purge section
        st.markdown("### ⚠️ Database Management")
        with st.expander("Reset/Clear Session Records Database"):
            st.warning("This action cannot be undone. All stored license plate logs in records.json will be deleted permanently.")
            confirm_clear = st.checkbox("I confirm I want to clear all history records")
            if st.button("Delete All Logs", type="primary", disabled=not confirm_clear):
                try:
                    records_path.unlink()
                    st.success("Log database cleared successfully!")
                    time.sleep(1)
                    st.rerun()
                except Exception as e:
                    st.error(f"Failed to clear logs: {e}")
