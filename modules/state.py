""" Session state helpers keeps data live across Streamlit reruns"""

import streamlit as st

def init_state():
    """ Call once on app start up"""
    defaults = {
        "df": None, #the loaded dataframe
        "df_source": None, #csv
        "df_meta": {}, #extra info -file name, generator params 
        "schema": None
    }

    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val

def set_dataframe(df, source, meta=None):
    st.session_state.df = df
    st.session_state.df_sorce = source
    st.session_state.df_meta = meta or {}
    st.session_state.schema = { col: str(dtype)
            for col, dtype in df.dtypes.items()
        }

def has_data() -> bool:
    return st.session_state.df is not None

def clear_data():
    st.session_state.df = None
    st.session_state.df_sorce = None
    st.session_state.df_meta = {}
    st.session_state.schema = None

