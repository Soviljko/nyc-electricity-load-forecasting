import os
import sys
import io
import datetime
import pandas as pd

# Mora biti pre importa Keras!
os.environ["KERAS_BACKEND"] = "torch"

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

import streamlit as st

from services.data_import_service import (
    import_load_csvs, import_weather_csvs,
    get_load_date_range, get_weather_date_range
)
from services.training_service import train_model, get_all_models
from services.forecast_service import (
    forecast, get_latest_forecast
)
from utils.db_helper import init_db

init_db()

st.set_page_config(
    page_title="ISIS - Prognoza Potrošnje Električne Energije",
    page_icon="⚡",
    layout="wide"
)

st.sidebar.title("⚡ ISIS Prognoza")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigacija",
    ["📥 Uvoz Podataka", "🧠 Trening Modela", "📈 Prognoza", "📊 Rezultati"]
)

st.sidebar.markdown("---")
st.sidebar.caption("Prognoza potrošnje električne energije\nRegija: N.Y.C. (New York City)")


# --- STRANICA 1: UVOZ PODATAKA ---
if page == "📥 Uvoz Podataka":
    st.title("📥 Uvoz Podataka")
    st.markdown("Uvezite Load i Weather CSV fajlove u bazu podataka.")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("⚡ Load Podaci (NYS)")
        st.markdown(
            "Folder sa Load CSV fajlovima.\n"
            "Primer: `Training Data/NYS Load Data`"
        )

        load_folder = st.text_input(
            "Putanja do foldera sa Load CSV fajlovima",
            key="load_folder",
            placeholder="C:/Users/.../NYS Load Data"
        )

        if st.button("Uvezi Load podatke", key="btn_load", type="primary"):
            if not load_folder or not os.path.isdir(load_folder):
                st.error("Neispravan folder! Proverite putanju.")
            else:
                with st.spinner("Uvoz u toku..."):
                    result = import_load_csvs(load_folder)
                if "error" in result:
                    st.error(result["error"])
                else:
                    st.success("Uvoz uspešan!")
                    st.metric("Uvezeno redova", result["inserted"])
                    st.metric("Preskočeno (duplikati)", result["skipped"])
                    st.metric("Pronađenih CSV fajlova", result["files_found"])

    with col2:
        st.subheader("🌤️ Weather Podaci (NYC)")
        st.markdown(
            "Folder sa Weather CSV fajlovima.\n"
            "Primer: `Training Data/NYS Weather Data/New York City, NY`"
        )

        weather_folder = st.text_input(
            "Putanja do foldera sa Weather CSV fajlovima",
            key="weather_folder",
            placeholder="C:/Users/.../New York City, NY"
        )

        if st.button("Uvezi Weather podatke", key="btn_weather", type="primary"):
            if not weather_folder or not os.path.isdir(weather_folder):
                st.error("Neispravan folder! Proverite putanju.")
            else:
                with st.spinner("Uvoz u toku..."):
                    result = import_weather_csvs(weather_folder)
                if "error" in result:
                    st.error(result["error"])
                else:
                    st.success("Uvoz uspešan!")
                    st.metric("Uvezeno redova", result["inserted"])
                    st.metric("Preskočeno (duplikati)", result["skipped"])
                    st.metric("Pronađenih CSV fajlova", result["files_found"])

    st.markdown("---")
    st.subheader("📋 Status Baze Podataka")

    col3, col4 = st.columns(2)

    with col3:
        load_range = get_load_date_range()
        if load_range["count"]:
            st.success(f"✅ Load podaci u bazi: **{load_range['count']:,}** sati")
            st.caption(f"Period: {load_range['min']} → {load_range['max']}")
        else:
            st.warning("⚠️ Nema Load podataka u bazi.")

    with col4:
        weather_range = get_weather_date_range()
        if weather_range["count"]:
            st.success(f"✅ Weather podaci u bazi: **{weather_range['count']:,}** sati")
            st.caption(f"Period: {weather_range['min']} → {weather_range['max']}")
        else:
            st.warning("⚠️ Nema Weather podataka u bazi.")


# --- STRANICA 2: TRENING MODELA ---
elif page == "🧠 Trening Modela":
    st.title("🧠 Trening LSTM Modela")
    st.markdown("Podesite hiperparametre i pokrenite trening neuronske mreže.")

    load_range = get_load_date_range()
    if not load_range["count"]:
        st.error("❌ Nema podataka u bazi! Najpre uvezite Load i Weather podatke.")
        st.stop()

    col_params, col_date = st.columns([2, 1])

    with col_date:
        st.subheader("📅 Period Treninga")
        st.caption(f"Dostupni podaci: {load_range['min'][:10]} → {load_range['max'][:10]}")

        min_date = datetime.date(2018, 1, 1)
        max_date = datetime.date(2021, 12, 31)

        try:
            if load_range["min"]:
                min_date = datetime.date.fromisoformat(load_range["min"][:10])
            if load_range["max"]:
                max_date = datetime.date.fromisoformat(load_range["max"][:10])
        except Exception:
            pass

        start_date = st.date_input("Početak", value=min_date, min_value=min_date, max_value=max_date)
        end_date = st.date_input("Kraj", value=max_date, min_value=min_date, max_value=max_date)

        if start_date >= end_date:
            st.error("Kraj mora biti posle početka!")

        st.subheader("🔧 Tip Modela")
        use_gru = st.checkbox("Koristi GRU umesto LSTM", value=False)
        st.caption("GRU je brži, LSTM je preciznije.")

    with col_params:
        st.subheader("⚙️ Hiperparametri")

        col_a, col_b = st.columns(2)

        with col_a:
            epoch_number = st.slider(
                "Broj epoha", min_value=10, max_value=200, value=50, step=10,
                help="Maksimalan broj epoha (EarlyStopping može zaustaviti pre)"
            )
            batch_size = st.select_slider(
                "Batch size", options=[16, 32, 64, 128, 256], value=32,
                help="Broj uzoraka po batch-u tokom treninga"
            )
            lookback = st.select_slider(
                "Lookback (sati)", options=[12, 24, 48, 72, 168], value=24,
                help="Koliko prethodnih sati koristi model (24 = 1 dan)"
            )

        with col_b:
            number_of_neurons = st.select_slider(
                "Broj neurona", options=[32, 64, 128, 256], value=64,
                help="Broj LSTM/GRU jedinica u svakom sloju"
            )
            number_of_hidden_layers = st.slider(
                "Broj skrivenih slojeva", min_value=1, max_value=3, value=1,
                help="Dubina mreže (1-3 LSTM/GRU sloja)"
            )
            optimizer = st.selectbox(
                "Optimizer", options=["adam", "rmsprop", "sgd"], index=0,
                help="Algoritam optimizacije"
            )
            activation_function = st.selectbox(
                "Aktivaciona funkcija", options=["relu", "tanh", "sigmoid"], index=0,
                help="Aktivaciona funkcija Dense sloja"
            )

    st.markdown("---")

    if st.button("🚀 Pokreni Trening", type="primary", use_container_width=True):
        if start_date >= end_date:
            st.error("Ispravan period treninga je obavezan!")
        else:
            log_placeholder = st.empty()
            log_lines = []

            def progress_callback(msg: str):
                log_lines.append(msg)
                log_placeholder.code("\n".join(log_lines))

            with st.spinner("Trening u toku... (može potrajati nekoliko minuta)"):
                try:
                    result = train_model(
                        start_date=str(start_date),
                        end_date=str(end_date),
                        epoch_number=epoch_number,
                        batch_size=batch_size,
                        number_of_neurons=number_of_neurons,
                        number_of_hidden_layers=number_of_hidden_layers,
                        optimizer=optimizer,
                        activation_function=activation_function,
                        lookback=lookback,
                        use_gru=use_gru,
                        progress_callback=progress_callback
                    )
                    st.session_state["last_train_result"] = result
                except Exception as e:
                    st.error(f"Greška tokom treninga: {e}")
                    st.exception(e)
                    st.stop()

            st.success(f"✅ Trening završen! Model: **{result['model_name']}**")

            m = result["metrics"]
            col_m1, col_m2, col_m3, col_m4 = st.columns(4)
            col_m1.metric("MAPE", f"{m['mape']:.2f}%")
            col_m2.metric("MAE", f"{m['mae']:.2f} MW")
            col_m3.metric("RMSE", f"{m['rmse']:.2f} MW")
            col_m4.metric("Epoha", result["n_epochs_actual"])

    if "last_train_result" in st.session_state:
        result = st.session_state["last_train_result"]

        st.markdown("---")
        st.subheader("📉 Kriva Treninga (Loss)")

        loss_history = result.get("loss_history", {})
        train_loss = loss_history.get("train_loss", [])
        val_loss = loss_history.get("val_loss", [])
        if train_loss:
            loss_data = {"Trening loss": train_loss}
            if val_loss and len(val_loss) == len(train_loss):
                loss_data["Validacioni loss"] = val_loss
            st.line_chart(pd.DataFrame(loss_data))

        st.subheader("🔍 Stvarne vs Predviđene Vrednosti (Test Skup)")

        y_true = result.get("y_true", [])
        y_pred = result.get("y_pred", [])

        if y_true and y_pred:
            n_show = min(len(y_true), 168)
            compare_df = pd.DataFrame({
                "Stvarne (MW)": y_true[:n_show],
                "Predviđene (MW)": y_pred[:n_show]
            })
            st.line_chart(compare_df)
            st.caption(f"Prikazano prvih {n_show} sati test skupa")


# --- STRANICA 3: PROGNOZA ---
elif page == "📈 Prognoza":
    st.title("📈 Prognoza Potrošnje")
    st.markdown("Generišite prognozu koristeći istreniran model i weather podatke.")

    models = get_all_models()
    if not models:
        st.error("❌ Nema istreniranih modela! Najpre istrenirajtie model.")
        st.stop()

    col_left, col_right = st.columns([1, 1])

    with col_left:
        st.subheader("🤖 Izbor Modela")

        model_options = {
            f"{m['model_name']} (MAPE: {m['mape']:.2f}%, {m['train_start']} → {m['train_end']})": m["id"]
            for m in models
        }
        selected_label = st.selectbox("Odaberite model", options=list(model_options.keys()))
        selected_model_id = model_options[selected_label]

        selected_model = next(m for m in models if m["id"] == selected_model_id)
        with st.expander("Detalji modela"):
            st.write(f"**Ime:** {selected_model['model_name']}")
            st.write(f"**Trening period:** {selected_model['train_start']} → {selected_model['train_end']}")
            st.write(f"**Neuroni:** {selected_model['neurons']}, **Slojevi:** {selected_model['layers']}")
            st.write(f"**MAPE:** {selected_model['mape']:.2f}%")
            st.write(f"**MAE:** {selected_model['mae']:.2f} MW, **RMSE:** {selected_model['rmse']:.2f} MW")
            st.write(f"**Kreiran:** {selected_model['created_at']}")

        st.subheader("📅 Broj Dana Prognoze")
        forecast_days = st.slider(
            "Dani prognoze", min_value=1, max_value=7, value=7,
            help="Za koliko dana unapred da se generiše prognoza"
        )

    with col_right:
        st.subheader("🌤️ Weather Podaci za Prognozu")
        st.markdown(
            "Uploadujte Weather CSV fajl za period prognoze.\n\n"
            "**Na odbrani:** dobijate ovaj fajl i uploadujete ga ovde."
        )

        uploaded_weather = st.file_uploader(
            "Izaberi Weather CSV fajl",
            type=["csv"],
            help="CSV fajl sa weather podacima za period prognoze"
        )

        if uploaded_weather:
            weather_df = pd.read_csv(uploaded_weather)
            st.session_state["uploaded_weather_df"] = weather_df
            st.success(f"✅ Učitan fajl: {len(weather_df)} redova")
            st.dataframe(weather_df.head(5), use_container_width=True)

    st.markdown("---")

    if st.button("⚡ Generiši Prognozu", type="primary", use_container_width=True):
        if "uploaded_weather_df" not in st.session_state:
            st.error("Morate uploadovati Weather CSV fajl!")
        else:
            with st.spinner("Generisanje prognoze..."):
                try:
                    weather_df = st.session_state["uploaded_weather_df"]
                    result_df = forecast(
                        model_id=selected_model_id,
                        weather_df=weather_df,
                        forecast_days=forecast_days
                    )
                    st.session_state["forecast_result"] = result_df
                    st.session_state["forecast_model_name"] = selected_model["model_name"]
                except Exception as e:
                    st.error(f"Greška pri prognozi: {e}")
                    st.exception(e)
                    st.stop()

            st.success(f"✅ Prognoza generisana: **{len(result_df)}** sati")

    if "forecast_result" in st.session_state:
        result_df = st.session_state["forecast_result"]
        model_name = st.session_state.get("forecast_model_name", "")

        st.markdown("---")
        st.subheader(f"📊 Prognoza - {model_name}")

        chart_df = result_df.set_index("datetime")[["predicted_load"]].rename(
            columns={"predicted_load": "Prognozirana potrošnja (MW)"}
        )
        st.line_chart(chart_df)

        col_s1, col_s2, col_s3, col_s4 = st.columns(4)
        col_s1.metric("Min potrošnja", f"{result_df['predicted_load'].min():,.0f} MW")
        col_s2.metric("Max potrošnja", f"{result_df['predicted_load'].max():,.0f} MW")
        col_s3.metric("Prosek", f"{result_df['predicted_load'].mean():,.0f} MW")
        col_s4.metric("Broj sati", len(result_df))

        st.subheader("📋 Tabela Prognoze")
        display_df = result_df.copy()
        display_df["predicted_load"] = display_df["predicted_load"].astype(int)
        st.dataframe(display_df, use_container_width=True, height=300)

        st.subheader("💾 Export")
        csv_buffer = io.StringIO()
        result_df.to_csv(csv_buffer, index=False, float_format="%.0f")
        csv_str = csv_buffer.getvalue()

        st.download_button(
            label="⬇️ Preuzmi Prognozu kao CSV",
            data=csv_str,
            file_name=f"prognoza_{model_name}.csv",
            mime="text/csv",
            use_container_width=True
        )


# --- STRANICA 4: REZULTATI ---
elif page == "📊 Rezultati":
    st.title("📊 Rezultati i Modeli")

    st.subheader("🤖 Trenirani Modeli")

    models = get_all_models()
    if not models:
        st.info("Nema istreniranih modela. Idite na 'Trening Modela' da istrenirajtie model.")
    else:
        models_df = pd.DataFrame(models)

        display_cols = {
            "model_name": "Ime Modela",
            "train_start": "Trening Od",
            "train_end": "Trening Do",
            "epochs": "Epohe",
            "neurons": "Neuroni",
            "layers": "Slojevi",
            "mape": "MAPE (%)",
            "mae": "MAE (MW)",
            "rmse": "RMSE (MW)",
            "created_at": "Kreiran"
        }
        available_cols = [c for c in display_cols.keys() if c in models_df.columns]
        models_display = models_df[available_cols].rename(columns=display_cols)

        for col in ["MAPE (%)", "MAE (MW)", "RMSE (MW)"]:
            if col in models_display.columns:
                models_display[col] = models_display[col].round(2)

        st.dataframe(models_display, use_container_width=True, hide_index=True)

        if len(models) > 1:
            best = min(models, key=lambda x: x.get("mape", 9999))
            st.success(f"🏆 Najbolji model: **{best['model_name']}** sa MAPE = **{best['mape']:.2f}%**")

    st.markdown("---")

    st.subheader("📈 Poslednja Prognoza")

    latest = get_latest_forecast()
    if latest.empty:
        st.info("Nema prognoza. Idite na 'Prognoza' da generišete prognozu.")
    else:
        st.caption(f"Model: {latest['model_name'].iloc[0] if 'model_name' in latest.columns else 'N/A'}")

        chart_df = latest.set_index("datetime")[["predicted_load"]].rename(
            columns={"predicted_load": "Potrošnja (MW)"}
        )
        st.line_chart(chart_df)

        col_s1, col_s2, col_s3 = st.columns(3)
        col_s1.metric("Min", f"{latest['predicted_load'].min():,.0f} MW")
        col_s2.metric("Max", f"{latest['predicted_load'].max():,.0f} MW")
        col_s3.metric("Prosek", f"{latest['predicted_load'].mean():,.0f} MW")

        csv_buffer = io.StringIO()
        latest[["datetime", "predicted_load"]].to_csv(csv_buffer, index=False, float_format="%.0f")

        st.download_button(
            label="⬇️ Preuzmi Poslednju Prognozu kao CSV",
            data=csv_buffer.getvalue(),
            file_name="poslednja_prognoza.csv",
            mime="text/csv"
        )

    st.markdown("---")

    with st.expander("📖 Uputstvo za Upotrebu na Odbrani"):
        st.markdown("""
        ### Scenario na Odbrani

        1. **Provjeri podatke:** Stranica "Uvoz Podataka" → Status baze
        2. **Odaberi model:** Stranica "Prognoza" → Odaberi istreniran model
        3. **Upload weather CSV:** Stranica "Prognoza" → Upload fajl koji dobijate na odbrani
        4. **Generiši prognozu:** Kliknite "Generiši Prognozu"
        5. **Export rezultata:** Kliknite "Preuzmi Prognozu kao CSV"

        ### Napomene
        - Sve prognozirane vrednosti su zaokružene na **cele brojeve**
        - Model koristi weather podatke + lag features za predikciju
        - MAPE (%) = srednja apsolutna procentualna greška (manji = bolji)
        """)
